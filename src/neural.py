"""
Neural Network Volatility Models
================================
Recurrent sequence models (vanilla RNN, GRU, LSTM) that read a rolling window of past
features instead of a single-day snapshot. All three share one architecture, training
loop and walk-forward runner; only the recurrent cell differs:
- RNN:  single tanh state, no gates (prone to vanishing gradients over long windows)
- GRU:  update + reset gates, one state vector
- LSTM: input/forget/output gates plus a separate cell state

WHY A SEPARATE RUNNER?
The standard `walk_forward_predict` hands models only X_train and X_test. A sequence
model predicting day t needs the features of days [t-L+1 ... t]. For the first test
days those rows fall inside the 21-day purging gap, which the standard runner never
passes on. Gap-day *features* are fully observable at prediction time (only their
*targets* are not), so this runner gives the model the full feature history up to t
while still training only on rows whose targets are complete before the gap.

LEAKAGE CONTROLS:
- Feature and target scalers are fit on the fitting rows of each fold only.
- Early stopping uses the last VAL_SIZE training rows, separated from the fitting
  rows by its own HORIZON-day purge gap.
- Every input window for day t ends at day t (asserted).

STABILITY / COST:
- Forecasts average N_SEEDS independently initialised networks.
- Networks are retrained from scratch every fold (warm-starting was tested and hurt).

ARCHITECTURE: output = RNN cell(63-day window) + linear(today's features). The linear
path lets the model extrapolate to volatility levels never seen in training.
"""

from dataclasses import dataclass
from typing import List, Optional
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.config import HORIZON, MIN_TRAIN, STEP, GAP, SEED
from src.models import to_inputs
from src.walk_forward import walk_forward_splits


@dataclass
class RNNConfig:
    lookback: int = 63          # days of history per input window (~1 quarter)
    hidden: int = 32            # recurrent hidden units
    dropout: float = 0.2        # dropout before the output layer
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 64
    max_epochs: int = 60        # first (cold-start) fold
    warm_epochs: int = 15       # later folds, warm-started
    patience: int = 6
    val_size: int = 126         # ~6 months of validation rows at the end of each fold
    n_seeds: int = 5
    # Warm-starting from previous-fold weights was tested and made forecasts far worse
    # (QLIKE 0.47 vs 0.30 cold, 1 seed): the nets stopped tracking current volatility.
    warm_start: bool = False
    # Linear path from the last day's features straight to the output. A pure LSTM saturates
    # (tanh) on inputs outside its training range, e.g. COVID-level volatility after training
    # on calm 2017-19 data; the linear path lets it extrapolate the way HAR does.
    skip: bool = True


LSTMConfig = RNNConfig  # backwards-compatible alias

CELLS = {"rnn": nn.RNN, "gru": nn.GRU, "lstm": nn.LSTM}
DISPLAY_NAMES = {"rnn": "RNN", "gru": "GRU", "lstm": "LSTM"}


class RecurrentNet(nn.Module):
    def __init__(self, n_features: int, hidden: int, dropout: float, skip: bool = True, cell: str = "lstm"):
        super().__init__()
        self.rnn = CELLS[cell](n_features, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, 1))
        self.linear = nn.Linear(n_features, 1) if skip else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.rnn(x)              # (batch, seq, hidden)
        y = self.head(out[:, -1])
        if self.linear is not None:
            y = y + self.linear(x[:, -1])  # linear term on today's features
        return y.squeeze(-1)


def _make_windows(Z: np.ndarray, end_idx: np.ndarray, lookback: int) -> np.ndarray:
    """Stack windows Z[t-lookback+1 : t+1] for each t in end_idx -> (n, lookback, n_feat)."""
    offsets = np.arange(-lookback + 1, 1)
    idx = end_idx[:, None] + offsets[None, :]
    assert idx.min() >= 0 and (idx[:, -1] == end_idx).all(), "Window must end at its forecast day."
    return Z[idx]


def _train(net: RecurrentNet, Xf, yf, Xv, yv, cfg: RNNConfig, epochs: int, gen: torch.Generator) -> RecurrentNet:
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    loss_fn = nn.MSELoss()
    best_loss, best_state, bad = np.inf, None, 0
    n = len(Xf)
    for _ in range(epochs):
        net.train()
        perm = torch.randperm(n, generator=gen)
        for i in range(0, n, cfg.batch_size):
            b = perm[i:i + cfg.batch_size]
            opt.zero_grad()
            loss_fn(net(Xf[b]), yf[b]).backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        net.eval()
        with torch.no_grad():
            v = loss_fn(net(Xv), yv).item()
        if v < best_loss - 1e-5:
            best_loss, bad = v, 0
            best_state = {k: t.clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    net.load_state_dict(best_state)
    return net


def walk_forward_predict_rnn(
    X: pd.DataFrame,
    y: pd.Series,
    cell: str = "lstm",
    cfg: Optional[RNNConfig] = None,
    min_train: int = MIN_TRAIN,
    step: int = STEP,
    gap: int = GAP,
    verbose: bool = True,
) -> pd.Series:
    """Walk-forward forecasts of 21-day realized volatility (annualized, decimal).

    cell : "rnn", "gru" or "lstm".
    """
    cfg = cfg or RNNConfig()
    name = DISPLAY_NAMES[cell]

    Xlog = to_inputs(X).values.astype(np.float32)
    ylog = np.log(y.values).astype(np.float32)
    nets: List[Optional[RecurrentNet]] = [None] * cfg.n_seeds
    gens = [torch.Generator().manual_seed(SEED + s) for s in range(cfg.n_seeds)]

    preds = []
    splits = list(walk_forward_splits(len(X), min_train=min_train, step=step, gap=gap))
    t0 = time.time()
    for k, (train_idx, test_idx) in enumerate(splits):
        # Fitting rows / purge gap / validation rows, all inside the training fold
        n_tr = len(train_idx)
        fit_end = n_tr - cfg.val_size - HORIZON
        fit_idx = train_idx[cfg.lookback - 1:fit_end]
        val_idx = train_idx[n_tr - cfg.val_size:]

        # Scalers fit on fitting rows only
        mu, sd = Xlog[train_idx[:fit_end]].mean(0), Xlog[train_idx[:fit_end]].std(0) + 1e-8
        y_mu, y_sd = ylog[fit_idx].mean(), ylog[fit_idx].std() + 1e-8
        Z = (Xlog - mu) / sd

        to_t = lambda a: torch.from_numpy(np.ascontiguousarray(a))
        Xf, yf = to_t(_make_windows(Z, fit_idx, cfg.lookback)), to_t((ylog[fit_idx] - y_mu) / y_sd)
        Xv, yv = to_t(_make_windows(Z, val_idx, cfg.lookback)), to_t((ylog[val_idx] - y_mu) / y_sd)
        Xt = to_t(_make_windows(Z, test_idx, cfg.lookback))

        fold_preds = []
        for s in range(cfg.n_seeds):
            if nets[s] is None or not cfg.warm_start:
                torch.manual_seed(SEED + s)
                nets[s] = RecurrentNet(X.shape[1], cfg.hidden, cfg.dropout, cfg.skip, cell)
                epochs = cfg.max_epochs
            else:
                epochs = cfg.warm_epochs
            nets[s] = _train(nets[s], Xf, yf, Xv, yv, cfg, epochs, gens[s])
            nets[s].eval()
            with torch.no_grad():
                fold_preds.append(nets[s](Xt).numpy() * y_sd + y_mu)

        # Average in log space across seeds, then convert back to volatility
        preds.append(pd.Series(np.exp(np.mean(fold_preds, axis=0)), index=X.index[test_idx]))
        if verbose and (k % 10 == 0 or k == len(splits) - 1):
            print(f"    {name} fold {k + 1:3d}/{len(splits)}  ({time.time() - t0:6.1f}s)", flush=True)

    out = pd.concat(preds)
    out.name = name
    return out


def walk_forward_predict_lstm(X: pd.DataFrame, y: pd.Series, cfg: Optional[RNNConfig] = None, **kw) -> pd.Series:
    return walk_forward_predict_rnn(X, y, "lstm", cfg, **kw)


if __name__ == "__main__":
    # Standalone check with cached features: python -m src.neural [rnn gru lstm]
    import sys
    from src.config import DATA_DIR
    from src.walk_forward import generate_results_table
    from src.bias_correction import bias_correct

    cells = sys.argv[1:] or ["lstm"]
    data = pd.read_csv(DATA_DIR / "features.csv", index_col=0, parse_dates=True)
    X, y = data.drop(columns="target"), data["target"]
    fc = pd.read_csv(DATA_DIR / "forecasts_all.csv", index_col=0, parse_dates=True)

    for cell in cells:
        t0 = time.time()
        name = DISPLAY_NAMES[cell]
        fc[name] = walk_forward_predict_rnn(X, y, cell).reindex(fc.index)
        print(f"{name} finished in {time.time() - t0:.0f}s", flush=True)
        fc[[name]].to_csv(DATA_DIR / f"forecasts_{cell}.csv")

    actual = y.loc[fc.index]
    print("\nRaw:")
    print(generate_results_table({c: fc[c] for c in fc.columns}, actual).round(4).to_string())
    corr = bias_correct(fc, actual, horizon=HORIZON, min_history=63)
    print("\nBias-corrected:")
    print(generate_results_table({c: corr[c].dropna() for c in corr.columns}, actual).round(4).to_string())

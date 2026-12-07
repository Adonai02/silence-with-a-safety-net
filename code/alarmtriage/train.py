"""Training loop for FCN / FCN+SQI with augmentation, early stopping on validation Challenge Score,
and temperature scaling."""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from torch import nn

from . import config as C
from .evaluate import best_threshold, challenge_score
from .models import FCN, FCNSQI
from .preprocess import zscore
from .sqi import FEATURES

PULSE_CH = (2, 3)  # abp, ppg


# ---------------------------------------------------------------- SQI vector for the network
@dataclass
class SQIScaler:
    mu: np.ndarray
    sd: np.ndarray
    cols: list[str]

    @classmethod
    def fit(cls, df: pd.DataFrame) -> "SQIScaler":
        X = df[FEATURES].to_numpy(np.float64)
        mu = np.nanmean(X, axis=0)
        sd = np.nanstd(X, axis=0)
        mu = np.nan_to_num(mu)
        sd = np.where(~np.isfinite(sd) | (sd < 1e-9), 1.0, sd)
        return cls(mu, sd, list(FEATURES))

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        X = df[self.cols].to_numpy(np.float64)
        nan = ~np.isfinite(X)
        Z = np.clip((X - self.mu) / self.sd, -6, 6)
        Z[nan] = 0.0
        return np.concatenate([Z, nan.astype(np.float64)], axis=1).astype(np.float32)

    def state(self) -> dict:
        return {"mu": self.mu.tolist(), "sd": self.sd.tolist(), "cols": self.cols}

    @classmethod
    def from_state(cls, s: dict) -> "SQIScaler":
        return cls(np.array(s["mu"]), np.array(s["sd"]), list(s["cols"]))


def sqi_channel_columns(n_feat: int = len(FEATURES)) -> dict[int, np.ndarray]:
    """Indices in the SQI vector (values + NaN indicators) belonging to the abp / ppg channels."""
    out = {}
    for c, name in ((2, "abp"), (3, "ppg")):
        idx = [i for i, f in enumerate(FEATURES) if f.startswith(name + "_")]
        out[c] = np.array(idx + [i + n_feat for i in idx])
    return out


# ---------------------------------------------------------------- batches
def make_batch(X11, mask, sqi, idx, rng, train: bool):
    """Return (x (B,8,2500), sqi (B,F)) as numpy float32."""
    xb = X11[idx]
    mb = mask[idx].copy()
    sb = sqi[idx].copy() if sqi is not None else None
    if train:
        starts = rng.integers(0, C.WIN_AUG - C.WIN + 1, len(idx))
        xw = np.stack([xb[i, :, s:s + C.WIN] for i, s in enumerate(starts)])
        # ABP/PPG channel dropout
        chan_cols = sqi_channel_columns()
        for c in PULSE_CH:
            drop = (rng.random(len(idx)) < 0.2) & (mb[:, c] > 0)
            mb[drop, c] = 0.0
            if sb is not None and drop.any():
                cols = chan_cols[c]
                nf = len(FEATURES)
                vals, inds = cols[cols < nf], cols[cols >= nf]
                sb[np.ix_(drop, vals)] = 0.0
                sb[np.ix_(drop, inds)] = 1.0
    else:
        xw = xb[..., C.WIN_AUG - C.WIN:]
    z = zscore(xw.astype(np.float32), mb)
    if train:
        z = z * rng.uniform(0.8, 1.2, (len(idx), 4, 1)).astype(np.float32)
        z = z + rng.normal(0, 0.05, z.shape).astype(np.float32) * mb[..., None]
    m = np.broadcast_to(mb[..., None], z.shape).astype(np.float32)
    return np.concatenate([z, m], axis=1).astype(np.float32), sb


@torch.no_grad()
def predict_logits(model, X11, mask, sqi, idx, dev, bs: int = 256) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(idx), bs):
        j = idx[i:i + bs]
        x, s = make_batch(X11, mask, sqi, j, None, train=False)
        xt = torch.from_numpy(x).to(dev)
        st = torch.from_numpy(s).to(dev) if s is not None else None
        out.append(model(xt, st).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Temperature T and bias b minimizing NLL of sigmoid(logit / T + b) on validation.

    Why the bias: training uses BCE with pos_weight w, whose minimizer is logit = log-odds + log(w), a
    constant shift that a temperature alone cannot undo. Both parameters keep the map monotone, so
    rankings, t*, the three tiers and the certification are unchanged; only the displayed p(true) moves.
    """
    lt = torch.tensor(logits, dtype=torch.float64)
    yt = torch.tensor(y, dtype=torch.float64)
    logT = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    b = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([logT, b], lr=0.1, max_iter=500)
    lossf = nn.BCEWithLogitsLoss()

    def closure():
        opt.zero_grad()
        # T bounded to [0.05, 20]: on (near-)separable validation data the NLL optimum runs off to T -> 0
        loss = lossf(lt / logT.clamp(-3.0, 3.0).exp() + b, yt)
        loss.backward()
        return loss

    opt.step(closure)
    T = float(logT.detach().clamp(-3.0, 3.0).exp().item())
    bias = float(b.detach().item())
    if not (np.isfinite(T) and np.isfinite(bias)):
        T, bias = 1.0, 0.0
    return T, bias


def calibrate(logits: np.ndarray, T: float, bias: float = 0.0) -> np.ndarray:
    """Calibrated P(true alarm) from raw logits."""
    return sigmoid(np.asarray(logits) / T + bias)


def sigmoid(z):
    return expit(z)   # numerically stable (no overflow for large |z|)


def train_model(kind: str, X11, mask, y, sqi, tr_idx, va_idx, seed: int, dev,
                max_epochs: int = 100, patience: int = 15, bs: int = 64, lr: float = 1e-3,
                log=print) -> dict:
    """Train one model; returns dict(model, T, t_star, history, best_epoch, wall_s)."""
    C.seed_everything(seed)
    rng = np.random.default_rng(seed)
    if kind == "fcn":
        model = FCN()
        sqi_used = None
    elif kind == "fcn_sqi":
        model = FCNSQI(n_sqi=sqi.shape[1])
        sqi_used = sqi
    else:
        raise ValueError(kind)
    model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(C.POS_WEIGHT, device=dev))
    best, best_state, best_ep, bad = -1.0, None, -1, 0
    hist = []
    t0 = time.time()
    for ep in range(max_epochs):
        model.train()
        perm = rng.permutation(tr_idx)
        tot = 0.0
        for i in range(0, len(perm) - bs + 1, bs):   # drop last partial batch (BatchNorm)
            j = perm[i:i + bs]
            x, s = make_batch(X11, mask, sqi_used, j, rng, train=True)
            xt = torch.from_numpy(x).to(dev)
            st = torch.from_numpy(s).to(dev) if s is not None else None
            yt = torch.from_numpy(y[j].astype(np.float32)).to(dev)
            opt.zero_grad()
            loss = lossf(model(xt, st), yt)
            loss.backward()
            opt.step()
            tot += loss.item() * len(j)
        sched.step()
        lv = predict_logits(model, X11, mask, sqi_used, va_idx, dev)
        t = best_threshold(y[va_idx], lv)
        sc = challenge_score(y[va_idx], lv >= t)
        hist.append({"epoch": ep, "train_loss": tot / len(perm), "val_score": sc})
        if sc > best:
            best, best_ep, bad = sc, ep, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if ep % 5 == 0 or bad == 0:
            log(f"  [{kind} s{seed}] ep {ep:3d} loss {tot / len(perm):.4f} val score {sc:.2f} (best {best:.2f} @ {best_ep})")
        if bad >= patience:
            break
    model.load_state_dict(best_state)
    lv = predict_logits(model, X11, mask, sqi_used, va_idx, dev)
    T, bias = fit_temperature(lv, y[va_idx])
    pv = calibrate(lv, T, bias)
    t_star = best_threshold(y[va_idx], pv)
    return {"model": model, "T": T, "bias": bias, "t_star": t_star, "history": hist, "best_epoch": best_ep,
            "best_val_score": best, "wall_s": time.time() - t0, "sqi_used": sqi_used is not None}

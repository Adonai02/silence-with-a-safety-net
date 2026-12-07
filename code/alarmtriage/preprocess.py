"""Channel mapping, filtering and windowing for VTaC and Challenge 2015 records.

Leakage guard: `filtfilt` is non-causal, so filtering across the alarm onset would let post-alarm
signal bleed into the pre-alarm window. Model inputs are therefore filtered on PRE-ALARM data only
([onset-20 s, onset)); the story strip (-20 s..+10 s, plots only) is filtered separately.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import wfdb
from scipy.signal import butter, filtfilt, iirnotch

from . import config as C

_B_ECG, _A_ECG = butter(4, [1.0, 30.0], btype="bandpass", fs=C.FS)
_B_N, _A_N = iirnotch(60.0, 30.0, fs=C.FS)
_B_LP, _A_LP = butter(4, 15.0, btype="lowpass", fs=C.FS)
MAX_GAP = int(0.2 * C.FS)  # interpolate NaN runs up to 0.2 s


def map_channels(sig_names: list[str]) -> dict[str, int | None]:
    """Map WFDB signal names to (ecg1, ecg2, abp, ppg) column indices (None = missing)."""
    up = [s.strip().upper() for s in sig_names]
    ecg = [up.index(n) for n in C.ECG_PREF if n in up]
    # any remaining ECG-like lead not in the preference list (e.g. 'V1', 'V5')
    ecg += [i for i, n in enumerate(up) if i not in ecg and (n.startswith("V") and n[1:].isdigit())]
    abp = next((up.index(n) for n in C.ABP_NAMES if n in up), None)
    ppg = next((up.index(n) for n in C.PPG_NAMES if n in up), None)
    return {
        "ecg1": ecg[0] if len(ecg) > 0 else None,
        "ecg2": ecg[1] if len(ecg) > 1 else None,
        "abp": abp,
        "ppg": ppg,
    }


def _fill_nans(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate NaN runs <= MAX_GAP; fill longer runs with the valid mean. Returns (filled, long_gap_mask)."""
    x = x.astype(np.float64).copy()
    nan = ~np.isfinite(x)
    long_gap = np.zeros_like(nan)
    if not nan.any():
        return x, long_gap
    if nan.all():
        return np.zeros_like(x), np.ones_like(nan)
    idx = np.arange(len(x))
    # find runs
    d = np.diff(np.r_[0, nan.astype(int), 0])
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    x[nan] = np.interp(idx[nan], idx[~nan], x[~nan])
    for s, e in zip(starts, ends):
        if e - s > MAX_GAP:
            long_gap[s:e] = True
    if long_gap.any():
        x[long_gap] = np.mean(x[~nan])
    return x, long_gap


def filter_channel(x: np.ndarray, kind: str) -> np.ndarray:
    if kind.startswith("ecg"):
        y = filtfilt(_B_ECG, _A_ECG, x)
        return filtfilt(_B_N, _A_N, y)
    return filtfilt(_B_LP, _A_LP, x)


def zscore(x: np.ndarray, mask: np.ndarray | None = None, eps: float = 1e-6) -> np.ndarray:
    """Per-channel z-score over the last axis. x: (..., C, T). Missing channels stay 0."""
    mu = x.mean(axis=-1, keepdims=True)
    sd = x.std(axis=-1, keepdims=True)
    z = (x - mu) / (sd + eps)
    z[sd[..., 0] < eps] = 0.0
    if mask is not None:
        z = z * mask[..., None]
    return z.astype(np.float32)


def read_segment(path: Path | str, sampfrom: int, sampto: int):
    rec = wfdb.rdrecord(str(path), sampfrom=sampfrom, sampto=sampto, physical=True)
    return rec.p_signal, list(rec.sig_name), list(rec.units)


def process_record(path: Path | str, onset: int = C.ONSET, story: bool = False) -> dict:
    """Return model windows (+ optional story strip) for one alarm record.

    Keys: X11 (4, 2750) filtered physical units; X10raw (4, 2500) raw physical with NaN;
    mask (4,); names (4,); units (4,); long_gap (4, 2500); story (4, 7500) filtered (optional).
    """
    hdr = wfdb.rdheader(str(path))
    sig_len = hdr.sig_len
    pre_from = onset - 20 * C.FS
    post_to = min(onset + C.STORY_POST, sig_len) if story else onset
    sig, names, units = read_segment(path, pre_from, post_to)
    cmap = map_channels(names)
    n_pre = onset - pre_from
    X11 = np.zeros((4, C.WIN_AUG), np.float32)
    X10raw = np.full((4, C.WIN), np.nan, np.float32)
    long_gap = np.ones((4, C.WIN), bool)
    mask = np.zeros(4, np.float32)
    out_names, out_units = [""] * 4, [""] * 4
    st = np.full((4, C.STORY_PRE + C.STORY_POST), np.nan, np.float32) if story else None
    for c, key in enumerate(C.CHANNELS):
        j = cmap[key]
        if j is None:
            continue
        raw = sig[:, j]
        pre = raw[:n_pre]
        if np.isfinite(pre[-C.WIN:]).mean() < 0.05:   # essentially absent in the model window
            continue
        mask[c] = 1.0
        out_names[c], out_units[c] = names[j], units[j]
        X10raw[c] = pre[-C.WIN:]
        filled, lg = _fill_nans(pre)
        f = filter_channel(filled, key)
        f[lg] = np.nan
        seg = f[-C.WIN_AUG:]
        lg_seg = lg[-C.WIN_AUG:]
        seg = np.where(lg_seg, 0.0, seg - np.nanmean(seg) if key.startswith("ecg") else seg)
        X11[c] = seg
        long_gap[c] = lg_seg[-C.WIN:]
        if story:
            fs_, lg2 = _fill_nans(raw)
            f2 = filter_channel(fs_, key)
            f2[lg2] = np.nan
            st[c, : len(f2)] = f2
    out = {"X11": X11, "X10raw": X10raw, "mask": mask, "names": out_names, "units": out_units,
           "long_gap": long_gap, "sig_len": sig_len}
    if story:
        out["story"] = st
    return out


def model_input(X11: np.ndarray, mask: np.ndarray, crop_start: int | None = None) -> np.ndarray:
    """Make the 8-channel network input (4 z-scored signals + 4 constant mask channels).

    X11: (N, 4, 2750) or (4, 2750). crop_start=None -> evaluation window (last 10 s).
    Returns float32 (N, 8, 2500).
    """
    single = X11.ndim == 2
    if single:
        X11, mask = X11[None], mask[None]
    s = C.WIN_AUG - C.WIN if crop_start is None else crop_start
    x = zscore(X11[..., s:s + C.WIN], mask)
    m = np.broadcast_to(mask[..., None], x.shape).astype(np.float32)
    out = np.concatenate([x, m], axis=1)
    return out[0] if single else out

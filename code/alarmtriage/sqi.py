"""Signal-quality (SQI) and physiology features on the raw 10 s pre-alarm window.

Every feature has a human-readable descriptor (DESCRIPTORS) used by the nurse-readable reasons.
Features that cannot be computed are NaN (LightGBM handles NaN natively).
"""
from __future__ import annotations

import warnings

import numpy as np
from scipy.signal import butter, filtfilt, find_peaks, welch
from scipy.stats import kurtosis, skew

from . import config as C

CH = C.CHANNELS
BANDS = {"ecg1": (1, 30), "ecg2": (1, 30), "abp": (0.5, 10), "ppg": (0.5, 10)}
_B_PULSE, _A_PULSE = butter(3, [0.5, 8.0], btype="bandpass", fs=C.FS)
_B_ECG, _A_ECG = butter(4, [1.0, 30.0], btype="bandpass", fs=C.FS)
# kSQI convention (Li, Mark & Clifford 2008; Behar et al. 2013): PEARSON kurtosis on band-passed ECG.
# Gaussian noise ~ 3, clean QRS complexes > 5. scipy's default is Fisher (excess) kurtosis = Pearson - 3.
KSQI_NOISY = 5.0

DESCRIPTORS: dict[str, str] = {}
for _c in CH:
    DESCRIPTORS.update({
        f"{_c}_present": f"{_c} recorded",
        f"{_c}_nan_frac": f"{_c} missing samples",
        f"{_c}_flat_frac": f"{_c} flat / disconnected",
        f"{_c}_kurtosis": f"{_c} spiky (kurtosis)",
        f"{_c}_skew": f"{_c} asymmetry",
        f"{_c}_std": f"{_c} amplitude",
        f"{_c}_inband_ratio": f"{_c} power in physiological band",
        f"{_c}_spec_entropy": f"{_c} spectral disorder",
    })
for _c in ("ecg1", "ecg2"):
    DESCRIPTORS.update({
        f"{_c}_hr": f"{_c} heart rate",
        f"{_c}_rr_cv": f"{_c} beat-to-beat irregularity",
        f"{_c}_max_hr_5beat": f"{_c} fastest 5-beat run",
        f"{_c}_n_beats": f"{_c} beats detected",
    })
for _c in ("abp", "ppg"):
    DESCRIPTORS.update({
        f"{_c}_pulse_rate": f"{_c} pulse rate",
        f"{_c}_pulse_amp_cv": f"{_c} pulse strength variability",
        f"{_c}_pulse_rate_cv": f"{_c} pulse rhythm variability",
        f"{_c}_pulse_amp_last3s_vs_first7s": f"{_c} pulse strength trend",
        f"{_c}_hr_gap": f"ECG rate vs {_c} pulse rate gap",
    })
DESCRIPTORS.update({
    "bsqi": "agreement of the two ECG leads",
    "steady_pulse_chaotic_ecg": "steady pulse while ECG is chaotic",
    "min_pulse_rate_cv": "steadiest pulse rhythm",
})
FEATURES = list(DESCRIPTORS)


def _fill(x):
    x = np.asarray(x, dtype=np.float64)
    ok = np.isfinite(x)
    if ok.all():
        return x
    if not ok.any():
        return np.zeros_like(x)
    idx = np.arange(len(x))
    x = x.copy()
    x[~ok] = np.interp(idx[~ok], idx[ok], x[ok])
    return x


def _flat_frac(x, block=C.FS // 2):
    rng = np.nanpercentile(x, 99) - np.nanpercentile(x, 1)
    if not np.isfinite(rng) or rng < 1e-6:
        return 1.0
    nb = len(x) // block
    sds = np.array([np.nanstd(x[i * block:(i + 1) * block]) for i in range(nb)])
    sds = np.nan_to_num(sds, nan=0.0)
    return float(np.mean(sds < 0.02 * rng))


def _spectral(x, band):
    f, p = welch(x, fs=C.FS, nperseg=min(len(x), 512))
    tot = p.sum()
    if tot <= 0:
        return np.nan, np.nan
    inb = p[(f >= band[0]) & (f <= band[1])].sum() / tot
    pn = p / tot
    ent = -np.sum(pn * np.log(pn + 1e-12)) / np.log(len(pn))
    return float(inb), float(ent)


def detect_beats(ecg_filled: np.ndarray) -> np.ndarray:
    """QRS sample indices via wfdb XQRS (quiet)."""
    from wfdb import processing

    if np.nanstd(ecg_filled) < 1e-6:
        return np.array([], dtype=int)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            xq = processing.XQRS(sig=ecg_filled, fs=C.FS)
            xq.detect(verbose=False)
            return np.asarray(xq.qrs_inds, dtype=int)
        except Exception:  # noqa: BLE001
            return np.array([], dtype=int)


def _rr_feats(beats):
    if len(beats) < 3:
        return np.nan, np.nan, np.nan
    rr = np.diff(beats) / C.FS
    hr = 60.0 / np.median(rr)
    cv = float(np.std(rr) / np.mean(rr))
    if len(rr) >= 4:
        run = np.convolve(rr, np.ones(4) / 4, mode="valid")
        mx = float(60.0 / run.min())
    else:
        mx = float(60.0 / rr.mean())
    return float(hr), cv, mx


def bsqi(b1, b2, tol=int(0.15 * C.FS)):
    if len(b1) == 0 and len(b2) == 0:
        return np.nan
    if len(b1) == 0 or len(b2) == 0:
        return 0.0
    matched = sum(np.min(np.abs(b2 - b)) <= tol for b in b1)
    return float(matched / (len(b1) + len(b2) - matched))


def pulse_feats(x_filled):
    x = filtfilt(_B_PULSE, _A_PULSE, x_filled)
    rng = np.percentile(x, 95) - np.percentile(x, 5)
    if rng < 1e-6:
        return dict(pulse_rate=np.nan, pulse_amp_cv=np.nan, pulse_rate_cv=np.nan, pulse_amp_last3s_vs_first7s=np.nan)
    pk, prop = find_peaks(x, distance=int(0.3 * C.FS), prominence=0.3 * rng)
    if len(pk) < 3:
        return dict(pulse_rate=np.nan, pulse_amp_cv=np.nan, pulse_rate_cv=np.nan, pulse_amp_last3s_vs_first7s=np.nan)
    ii = np.diff(pk) / C.FS
    amp = prop["prominences"]
    late = amp[pk >= len(x) - 3 * C.FS]
    early = amp[pk < len(x) - 3 * C.FS]
    trend = float(late.mean() / early.mean()) if len(late) and len(early) and early.mean() > 0 else np.nan
    return dict(
        pulse_rate=float(60.0 / np.median(ii)),
        pulse_amp_cv=float(np.std(amp) / np.mean(amp)),
        pulse_rate_cv=float(np.std(ii) / np.mean(ii)),
        pulse_amp_last3s_vs_first7s=trend,
    )


def features(x10raw: np.ndarray, mask: np.ndarray) -> dict:
    """x10raw: (4, 2500) physical units with NaN; mask: (4,). Returns {feature: value}."""
    f = {k: np.nan for k in FEATURES}
    beats = {}
    for c, name in enumerate(CH):
        present = bool(mask[c])
        f[f"{name}_present"] = float(present)
        if not present:
            continue
        x = x10raw[c].astype(np.float64)
        f[f"{name}_nan_frac"] = float(np.mean(~np.isfinite(x)))
        xf = _fill(x)
        f[f"{name}_flat_frac"] = _flat_frac(x)
        sd = float(np.std(xf))
        f[f"{name}_std"] = sd
        if sd > 1e-9:
            # ECG: shape statistics on the 1-30 Hz band so baseline wander doesn't deflate kSQI
            xs = filtfilt(_B_ECG, _A_ECG, xf) if name.startswith("ecg") else xf
            f[f"{name}_kurtosis"] = float(kurtosis(xs, fisher=False))   # Pearson (normal = 3)
            f[f"{name}_skew"] = float(skew(xs))
        f[f"{name}_inband_ratio"], f[f"{name}_spec_entropy"] = _spectral(xf - xf.mean(), BANDS[name])
        if name.startswith("ecg"):
            b = detect_beats(xf)
            beats[name] = b
            f[f"{name}_n_beats"] = float(len(b))
            f[f"{name}_hr"], f[f"{name}_rr_cv"], f[f"{name}_max_hr_5beat"] = _rr_feats(b)
        else:
            for k, v in pulse_feats(xf).items():
                f[f"{name}_{k}"] = v
    if "ecg1" in beats and "ecg2" in beats:
        f["bsqi"] = bsqi(beats["ecg1"], beats["ecg2"])
    hr = f["ecg1_hr"] if np.isfinite(f["ecg1_hr"]) else f["ecg2_hr"]
    for p in ("abp", "ppg"):
        if np.isfinite(hr) and np.isfinite(f[f"{p}_pulse_rate"]):
            f[f"{p}_hr_gap"] = float(abs(hr - f[f"{p}_pulse_rate"]))
    cvs = [f[f"{p}_pulse_rate_cv"] for p in ("abp", "ppg") if np.isfinite(f[f"{p}_pulse_rate_cv"])]
    f["min_pulse_rate_cv"] = float(min(cvs)) if cvs else np.nan
    if cvs:
        # "chaotic ECG": the two leads disagree (bSQI < 0.5) or a lead is noise-like (kSQI: Pearson kurtosis
        # < 5; clean QRS complexes give > 5). bSQI alone is weak at high detected rates (random matches).
        kurts = [f[f"{e}_kurtosis"] for e in ("ecg1", "ecg2") if np.isfinite(f[f"{e}_kurtosis"])]
        chaotic = (np.isfinite(f["bsqi"]) and f["bsqi"] < 0.5) or (len(kurts) > 0 and min(kurts) < KSQI_NOISY)
        f["steady_pulse_chaotic_ecg"] = float((min(cvs) < 0.1) and bool(chaotic))
    else:
        f["steady_pulse_chaotic_ecg"] = 0.0
    return f

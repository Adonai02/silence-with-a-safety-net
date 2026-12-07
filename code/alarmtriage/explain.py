"""Explanations: Integrated Gradients on the waveform input, deletion (faithfulness) test,
and nurse-readable one-line reasons (templates filled from B1 SHAP ranks; NOT an LLM).

Honesty note (for the report): the one-line reasons are checkable signal facts ranked by a surrogate
model (LightGBM on SQI features), not the CNN's internal reasoning; IG saliency shows the CNN's focus.
"""
from __future__ import annotations

import numpy as np
import torch
from captum.attr import IntegratedGradients

from . import config as C
from .models import FCN, FCNSQI
from .sqi import KSQI_NOISY


def load_net(path, dev):
    ck = torch.load(path, weights_only=False, map_location="cpu")
    n_sqi = 2 * len(ck["scaler"]["cols"])
    model = FCNSQI(n_sqi) if ck["kind"] == "fcn_sqi" else FCN()
    model.load_state_dict(ck["state_dict"])
    model.to(dev).eval()
    return model, ck


class _SigOnly(torch.nn.Module):
    """forward(signals (B,4,T), masks (B,4,T), sqi) -> logit; lets IG attribute only the 4 signal channels."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, sig, masks, sqi=None):
        return self.net(torch.cat([sig, masks], dim=1), sqi)


def integrated_gradients(net, x8: np.ndarray, sqi: np.ndarray | None, dev, n_steps: int = 50, bs: int = 16) -> np.ndarray:
    """x8: (N,8,T) network inputs. Returns attributions (N,4,T) for the signal channels (baseline = 0)."""
    wrapper = _SigOnly(net).to(dev).eval()
    ig = IntegratedGradients(wrapper)
    out = []
    for i in range(0, len(x8), bs):
        xb = torch.from_numpy(x8[i:i + bs]).to(dev)
        sig, msk = xb[:, :4].contiguous(), xb[:, 4:].contiguous()
        extra = (msk,) if sqi is None else (msk, torch.from_numpy(sqi[i:i + bs]).to(dev))
        a = ig.attribute(sig, baselines=torch.zeros_like(sig), additional_forward_args=extra,
                         n_steps=n_steps, internal_batch_size=bs * 10)
        out.append(a.detach().float().cpu().numpy())
    return np.concatenate(out)


@torch.no_grad()
def logits(net, x8, sqi, dev, bs=256):
    out = []
    for i in range(0, len(x8), bs):
        xb = torch.from_numpy(x8[i:i + bs]).to(dev)
        sb = None if sqi is None else torch.from_numpy(sqi[i:i + bs]).to(dev)
        out.append(net(xb, sb).float().cpu().numpy())
    return np.concatenate(out)


def deletion_test(net, x8, sqi, attr, dev, frac=0.10, n_random=5, seed=0):
    """Zero the top-`frac` time samples by sum_c |A| vs. random samples. Returns |delta logit| arrays."""
    rng = np.random.default_rng(seed)
    base = logits(net, x8, sqi, dev)
    T = x8.shape[-1]
    k = int(frac * T)
    imp = np.abs(attr).sum(axis=1)                      # (N,T)
    top = np.argsort(-imp, axis=1)[:, :k]
    xt = x8.copy()
    for i in range(len(xt)):
        xt[i, :4, top[i]] = 0.0
    d_top = np.abs(logits(net, xt, sqi, dev) - base)
    d_rand = np.zeros((n_random, len(x8)))
    for r in range(n_random):
        xr = x8.copy()
        for i in range(len(xr)):
            idx = rng.choice(T, k, replace=False)
            xr[i, :4, idx] = 0.0
        d_rand[r] = np.abs(logits(net, xr, sqi, dev) - base)
    return d_top, d_rand.mean(0)


def channel_share(attr: np.ndarray) -> np.ndarray:
    """(N,4,T) -> (N,4) share of total |attribution| per channel."""
    s = np.abs(attr).sum(axis=-1)
    return s / np.maximum(s.sum(axis=1, keepdims=True), 1e-12)


def smooth(a: np.ndarray, win: int = int(0.2 * C.FS)) -> np.ndarray:
    k = np.ones(win) / win
    return np.apply_along_axis(lambda r: np.convolve(r, k, mode="same"), -1, a)


# ---------------------------------------------------------------- one-line reasons
PULSE_LABEL = {"abp": "arterial pulse", "ppg": "pleth pulse"}


def _fmt(v):
    return f"{v:.0f}"


def reason_candidates(f: dict, names: list[str], decision: str) -> dict[str, str]:
    """Map feature -> sentence when the feature's value matches a template pattern."""
    lead = {"ecg1": names[0] or "1", "ecg2": names[1] or "2"}
    out: dict[str, str] = {}
    fin = lambda k: k in f and f[k] is not None and np.isfinite(f[k])  # noqa: E731
    hr = f["ecg1_hr"] if fin("ecg1_hr") else f.get("ecg2_hr", np.nan)
    for e in ("ecg1", "ecg2"):
        # kurtosis is Pearson (sqi.KSQI_NOISY = 5). Low kurtosis also fits a wide-complex VT, so "noise" is
        # only offered as a reason for QUIET / DEFER, never as a reason to SOUND.
        noisy = (fin(f"{e}_kurtosis") and f[f"{e}_kurtosis"] < KSQI_NOISY) or (fin(f"{e}_inband_ratio") and f[f"{e}_inband_ratio"] < 0.5)
        # low kurtosis alone also fits wide, rounded complexes on a clean lead: when the two QRS detectors agree
        # (bSQI >= 0.9) the lead is not called noise (on VTaC, kSQI<5 & bSQI>=0.9 is equally common in true/false).
        noisy = noisy and not (fin("bsqi") and f["bsqi"] >= 0.9)
        if noisy and decision != "SOUND":
            for suf in ("kurtosis", "inband_ratio", "spec_entropy", "std", "skew"):
                out[f"{e}_{suf}"] = f"ECG lead {lead[e]} looks like noise"
        if fin(f"{e}_flat_frac") and f[f"{e}_flat_frac"] > 0.3:
            out[f"{e}_flat_frac"] = f"lead {lead[e]} flat or disconnected"
        if fin(f"{e}_nan_frac") and f[f"{e}_nan_frac"] > 0.2:
            out[f"{e}_nan_frac"] = f"lead {lead[e]} signal dropping out"
        if decision == "SOUND" and fin(f"{e}_kurtosis") and f[f"{e}_kurtosis"] >= KSQI_NOISY and fin(f"{e}_max_hr_5beat") and f[f"{e}_max_hr_5beat"] > 130:
            out[f"{e}_max_hr_5beat"] = f"lead {lead[e]} shows a clear fast run ({_fmt(f[f'{e}_max_hr_5beat'])}/min)"
    if fin("bsqi"):
        if f["bsqi"] < 0.5:
            out["bsqi"] = "the two ECG leads disagree"
        elif f["bsqi"] > 0.8 and decision == "SOUND":
            mx = max([f[k] for k in ("ecg1_max_hr_5beat", "ecg2_max_hr_5beat") if fin(k)] or [0])
            if mx > 150:
                out["bsqi"] = "both leads show a fast run of beats"
    for p in ("abp", "ppg"):
        if not (fin(f"{p}_present") and f[f"{p}_present"] > 0):
            continue
        lab = PULSE_LABEL[p]
        if fin(f"{p}_pulse_rate_cv") and fin(f"{p}_pulse_rate"):
            if f[f"{p}_pulse_rate_cv"] < 0.1:
                out[f"{p}_pulse_rate_cv"] = f"{lab} steady at {_fmt(f[f'{p}_pulse_rate'])}/min"
                out[f"{p}_pulse_rate"] = out[f"{p}_pulse_rate_cv"]
            elif f[f"{p}_pulse_rate_cv"] > 0.25 and decision == "SOUND":
                out[f"{p}_pulse_rate_cv"] = f"{lab} irregular"
        if fin(f"{p}_hr_gap") and f[f"{p}_hr_gap"] > 20 and np.isfinite(hr):
            out[f"{p}_hr_gap"] = f"ECG rate {_fmt(hr)}/min but {lab} {_fmt(f[f'{p}_pulse_rate'])}/min"
        if fin(f"{p}_pulse_amp_last3s_vs_first7s") and f[f"{p}_pulse_amp_last3s_vs_first7s"] < 0.7:
            out[f"{p}_pulse_amp_last3s_vs_first7s"] = f"{lab} strength falling"
        if fin(f"{p}_flat_frac") and f[f"{p}_flat_frac"] > 0.3 and decision == "SOUND":
            out[f"{p}_flat_frac"] = f"{lab} lost"
    if fin("steady_pulse_chaotic_ecg") and f["steady_pulse_chaotic_ecg"] == 1:
        out["steady_pulse_chaotic_ecg"] = "pulse steady while ECG looks chaotic"
    if fin("min_pulse_rate_cv") and f["min_pulse_rate_cv"] < 0.1:
        for p in ("abp", "ppg"):
            if fin(f"{p}_pulse_rate_cv") and f[f"{p}_pulse_rate_cv"] == f["min_pulse_rate_cv"] and f"{p}_pulse_rate_cv" in out:
                out["min_pulse_rate_cv"] = out[f"{p}_pulse_rate_cv"]
    return out


def one_line_reason(f: dict, shap_row: dict, names: list[str], decision: str, k: int = 3) -> str:
    """Top-k template sentences whose SHAP direction supports the decision."""
    cand = reason_candidates(f, names, decision)
    sign = 1.0 if decision == "SOUND" else -1.0      # SHAP > 0 pushes toward 'true alarm'
    ranked = sorted(((sign * v, feat) for feat, v in shap_row.items() if np.isfinite(v) and sign * v > 0), reverse=True)
    texts: list[str] = []
    for _, feat in ranked:
        t = cand.get(feat)
        if t and t not in texts:
            texts.append(t)
        if len(texts) >= k:
            break
    if not texts:
        texts = list(dict.fromkeys(cand.values()))[:2]
    if not texts:
        return "no single clear signal cue" if decision != "SOUND" else "rhythm consistent with VT"
    # a chosen 'steady'/'irregular' pulse phrase pulls in the other pulse channel's matching phrase (merged below)
    for t in list(texts):
        for lab, other in (("abp", "ppg"), ("ppg", "abp")):
            if t.startswith(PULSE_LABEL[lab]):
                twin = cand.get(f"{other}_pulse_rate_cv")
                kind = t[len(PULSE_LABEL[lab]):].split(" at")[0]
                if twin and twin not in texts and twin.startswith(PULSE_LABEL[other] + kind):
                    texts.append(twin)
    texts = _merge_pulse(texts)
    s = " · ".join(texts)
    return s[0].upper() + s[1:]


def _merge_pulse(texts: list[str]) -> list[str]:
    """'arterial pulse steady at 89/min' + 'pleth pulse steady at 89/min' -> one phrase (same for 'irregular')."""
    import re

    out = list(texts)
    st = {lab: next((t for t in out if t.startswith(f"{PULSE_LABEL[lab]} steady at")), None) for lab in ("abp", "ppg")}
    if st["abp"] and st["ppg"]:
        ra, rp = (int(re.search(r"(\d+)/min", st[k]).group(1)) for k in ("abp", "ppg"))
        merged = (f"pulse steady at {ra}/min on both arterial and pleth waves" if abs(ra - rp) <= 5
                  else f"pulse steady (arterial {ra}/min, pleth {rp}/min)")
        out[out.index(st["abp"])] = merged
        out.remove(st["ppg"])
    irr = [t for t in out if t in (f"{PULSE_LABEL['abp']} irregular", f"{PULSE_LABEL['ppg']} irregular")]
    if len(irr) == 2:
        out[out.index(irr[0])] = "pulse irregular on both arterial and pleth waves"
        out.remove(irr[1])
    noise = [t for t in out if re.fullmatch(r"ECG lead \S+ looks like noise", t)]
    if len(noise) == 2:
        pref = [x.upper() for x in C.ECG_PREF]
        a_, b_ = sorted((t.split()[2] for t in noise), key=lambda n: pref.index(n.upper()) if n.upper() in pref else 99)
        out[out.index(noise[0])] = f"ECG leads {a_} and {b_} look like noise"
        out.remove(noise[1])
    # 'ECG rate 161/min but pleth pulse 65/min' + '... but arterial pulse 66/min' -> one phrase
    gap = {lab: next((t for t in out if re.fullmatch(rf"ECG rate \d+/min but {PULSE_LABEL[lab]} \d+/min", t)), None)
           for lab in ("abp", "ppg")}
    if gap["abp"] and gap["ppg"]:
        hr = re.match(r"ECG rate (\d+)/min", gap["abp"]).group(1)
        ra, rp = (int(re.search(r"(\d+)/min$", gap[k]).group(1)) for k in ("abp", "ppg"))
        lo, hi = min(ra, rp), max(ra, rp)
        first = min(out.index(gap["abp"]), out.index(gap["ppg"]))
        out[first] = (f"ECG rate {hr}/min but pulse {lo if hi - lo <= 2 else f'{lo}–{hi}'}/min on both arterial and pleth waves"
                      if hi - lo <= 5 else f"ECG rate {hr}/min but pulse only {ra}/min (arterial) and {rp}/min (pleth)")
        out = [t for i, t in enumerate(out) if i == first or t not in (gap["abp"], gap["ppg"])]
    return out

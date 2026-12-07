"""Live demo helpers for notebooks/demo.ipynb: run the frozen model on one alarm and show its card."""
from __future__ import annotations

import logging
import warnings
from functools import lru_cache

import numpy as np
import pandas as pd

from . import config as C
from . import pipeline as PL
from .certify import tiers
from .examples import render_card
from .explain import integrated_gradients, load_net, one_line_reason, smooth
from .preprocess import model_input
from .sqi import FEATURES
from .train import SQIScaler, calibrate

# keep the live demo output clean (these are harmless library notices)
warnings.filterwarnings("ignore", message="Using padding='same'")
logging.getLogger("fontTools").setLevel(logging.ERROR)


@lru_cache(maxsize=1)
def _setup():
    s = PL.load_json(C.RESULTS / "summary.json")
    ex = PL.load_json(C.METRICS / "examples.json")
    model, seed = ex["model"], ex["seed"]
    net_model = model if model != "gbm_sqi" else "fcn_sqi"
    dev = C.device()
    net, ck = load_net(C.MODELS / f"{net_model}_s{seed}.pt", dev)
    data = {
        "vtac": np.load(C.PROC / "vtac.npz"),
        "story": np.load(C.PROC / "vtac_story.npz"),
        "cinc": np.load(C.PROC / "cinc15_vt.npz"),
        "fv": pd.read_parquet(C.PROC / "features_vtac.parquet"),
        "fe": pd.read_parquet(C.PROC / "features_cinc15.parquet"),
        "shap": pd.read_parquet(C.MODELS / "shap_gbm_seed0.parquet").set_index("event"),
    }
    return {"summary": s, "lam": ex["lambda"], "t_star": ex["t_star"], "alpha": ex["alpha"], "net": net,
            "T": ck["T"], "bias": ck.get("bias", 0.0), "scaler": SQIScaler.from_state(ck["scaler"]), "kind": ck["kind"], "dev": dev, **data}


def show_alarm(event_id: str, saliency: bool = True):
    """Run the model on one alarm (VTaC test or Challenge 2015 VT), print the decision and show its card."""
    from IPython.display import Image, display

    S = _setup()
    v, cinc = S["vtac"], S["cinc"]
    if event_id in set(S["story"]["event"]):
        i = int(np.flatnonzero(v["event"] == event_id)[0])
        arr, feats, ds = v, S["fv"], "VTaC"
        st = S["story"]["story"][int(np.flatnonzero(S["story"]["event"] == event_id)[0])]
    else:
        i = int(np.flatnonzero(cinc["event"] == event_id)[0])
        arr, feats, ds = cinc, S["fe"], "PhysioNet/CinC 2015"
        st = cinc["story"][i]
    x8 = model_input(arr["X11"][i:i + 1], arr["mask"][i:i + 1])
    sq = S["scaler"].transform(feats.iloc[i:i + 1]) if S["kind"] == "fcn_sqi" else None
    import torch
    with torch.no_grad():
        logit = S["net"](torch.from_numpy(x8).to(S["dev"]), None if sq is None else torch.from_numpy(sq).to(S["dev"]))
    p = float(calibrate(float(logit.cpu()), S["T"], S["bias"]))
    dec = str(tiers(np.array([p]), S["lam"], S["t_star"])[0])
    reason = one_line_reason(feats.iloc[i][FEATURES].to_dict(), S["shap"].loc[event_id, FEATURES].to_dict(),
                             list(arr["names"][i]), dec)
    sal = None
    if saliency:
        a = np.abs(integrated_gradients(S["net"], x8, sq, S["dev"])[0])
        s_ = smooth(a)
        sal = np.clip(s_ / (np.percentile(s_, 99.5) + 1e-12), 0, 1)
    stem = "demo_live"
    render_card("Live demo", st, arr["mask"][i], list(arr["names"][i]), list(arr["units"][i]), dec, p, int(arr["y"][i]),
                reason, event_id, ds, sal, stem)
    p_txt = "< 0.01" if p < 0.005 else ("> 0.99" if p > 0.995 else f"= {p:.2f}")
    print(f"Decision: {dec} · p(real VT) {p_txt} · Reason: {reason}")
    print(f"(expert label: {'TRUE VT' if arr['y'][i] else 'FALSE alarm'}; certified at alpha={S['alpha']}, "
          f"lambda={S['lam']:.3f}, t*={S['t_star']:.3f})")
    display(Image(filename=str(C.FIG_PNG / f"{stem}.png"), width=900))

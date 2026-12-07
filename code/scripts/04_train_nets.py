"""M1 (FCN) and M2 (FCN+SQI) x 5 seeds; predictions on val/test/external; main table.

Usage:
  uv run python scripts/04_train_nets.py                    # both models, seeds 0-4
  uv run python scripts/04_train_nets.py --models fcn --seeds 0 --max-epochs 20   # quick
  uv run python scripts/04_train_nets.py --crossfit         # 5-fold OOF scores over train+val (sample-size exp.)

Outputs: results/models/{model}_s{seed}.pt, preds_{model}.parquet, results/metrics/main_table.csv
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch

from alarmtriage import config as C
from alarmtriage import pipeline as PL
from alarmtriage.evaluate import best_threshold, metrics_at, challenge_score
from alarmtriage.models import n_params
from alarmtriage.train import SQIScaler, calibrate, predict_logits, train_model

LOG = C.METRICS / "train_log.txt"


def log(s):
    print(s, flush=True)
    with open(LOG, "a") as f:
        f.write(s + "\n")


def load():
    v = np.load(C.PROC / "vtac.npz")
    e = np.load(C.PROC / "cinc15_vt.npz")
    fv = pd.read_parquet(C.PROC / "features_vtac.parquet")
    fe = pd.read_parquet(C.PROC / "features_cinc15.parquet")
    assert (fv.event.values == v["event"]).all() and (fe.event.values == e["event"]).all()
    return v, e, fv, fe


def run_seeds(models, seeds, max_epochs):
    v, e, fv, fe = load()
    dev = C.device()
    split = v["split"]
    tr, va = np.flatnonzero(split == "train"), np.flatnonzero(split == "val")
    scaler = SQIScaler.fit(fv[split == "train"])
    sqi_v, sqi_e = scaler.transform(fv), scaler.transform(fe)
    X, M, Y = v["X11"], v["mask"], v["y"].astype(int)
    for kind in models:
        rows = []
        for seed in seeds:
            log(f"== {kind} seed {seed} (device {dev})")
            out = train_model(kind, X, M, Y, sqi_v, tr, va, seed, dev, max_epochs=max_epochs, log=log)
            model, T, B = out["model"], out["T"], out["bias"]
            s_v = sqi_v if out["sqi_used"] else None
            s_e = sqi_e if out["sqi_used"] else None
            allv = np.arange(len(Y))
            lv = predict_logits(model, X, M, s_v, allv, dev)
            le = predict_logits(model, e["X11"], e["mask"], s_e, np.arange(len(e["y"])), dev)
            for ev, sp, lg, yy in ((v["event"], split, lv, Y), (e["event"], e["split"], le, e["y"])):
                rows.append(pd.DataFrame({"event": ev, "split": sp, "seed": seed, "model": kind,
                                          "logit": lg, "p": calibrate(lg, T, B), "y": yy}))
            torch.save({"state_dict": model.state_dict(), "T": T, "bias": B, "t_star": out["t_star"], "kind": kind,
                        "seed": seed, "scaler": scaler.state(), "best_epoch": out["best_epoch"],
                        "history": out["history"], "n_params": n_params(model)},
                       C.MODELS / f"{kind}_s{seed}.pt")
            te = split == "test"
            m = metrics_at(Y[te], calibrate(lv[te], T, B), out["t_star"])
            log(f"   {kind} s{seed}: best ep {out['best_epoch']} ({out['wall_s'] / 60:.1f} min), T={T:.2f}, "
                f"b={B:.2f}, t*={out['t_star']:.3f} | TEST AUC {m['auc']:.3f} score {m['score']:.2f} TPR {m['tpr']:.3f} TNR {m['tnr']:.3f}")
        new = pd.concat(rows, ignore_index=True)
        f = C.MODELS / f"preds_{kind}.parquet"
        if f.exists():   # keep other seeds already on disk
            old = pd.read_parquet(f)
            old = old[~old.seed.isin(seeds)]
            new = pd.concat([old, new], ignore_index=True)
        new.to_parquet(f, index=False)


def crossfit(kind, seed=0, k=5, max_epochs=100):
    """Out-of-fold scores over train+val grouped by patient record (each from a model that never saw it)."""
    v, e, fv, fe = load()
    dev = C.device()
    split = v["split"]
    pool = np.flatnonzero(np.isin(split, ["train", "val"]))
    recs = np.unique(v["record"][pool])
    rng = np.random.default_rng(seed)
    fold_of = dict(zip(rng.permutation(recs), np.arange(len(recs)) % k))
    folds = np.array([fold_of[r] for r in v["record"][pool]])
    X, M, Y = v["X11"], v["mask"], v["y"].astype(int)
    oof = np.full(len(Y), np.nan)
    for f in range(k):
        te_idx = pool[folds == f]
        rest = pool[folds != f]
        # inner early-stopping set: 10% of remaining records
        rrec = np.unique(v["record"][rest])
        es_rec = set(rng.choice(rrec, max(1, len(rrec) // 10), replace=False))
        es = np.array([i for i in rest if v["record"][i] in es_rec])
        tr = np.array([i for i in rest if v["record"][i] not in es_rec])
        scaler = SQIScaler.fit(fv.iloc[tr])
        sqi = scaler.transform(fv)
        log(f"== crossfit {kind} fold {f}: train {len(tr)} es {len(es)} oof {len(te_idx)}")
        out = train_model(kind, X, M, Y, sqi, tr, es, seed, dev, max_epochs=max_epochs, log=log)
        lg = predict_logits(out["model"], X, M, sqi if out["sqi_used"] else None, te_idx, dev)
        oof[te_idx] = calibrate(lg, out["T"], out["bias"])
    df = pd.DataFrame({"event": v["event"][pool], "split": split[pool], "record": v["record"][pool],
                       "fold": folds, "p": oof[pool], "y": Y[pool], "model": kind})
    df.to_parquet(C.MODELS / f"oof_{kind}.parquet", index=False)
    log(f"crossfit done: OOF AUC {metrics_at(df.y, df.p, 0.5)['auc']:.3f}")


PUBLISHED = [
    # block, model, auc, score, score_sd, source
    ("published", "Rule-based (VTaC Table 4)", None, 67.32, None, "Lehman et al. 2023"),
    ("published", "CNN (VTaC Table 4)", 0.936, 76.17, None, "Lehman et al. 2023"),
    ("published", "FCN (VTaC Table 4)", 0.949, 80.08, 2.46, "Lehman et al. 2023"),
    ("published", "SL-S4Wave (preprint)", 0.960, 83.25, None, "arXiv 2606.19888"),
    ("published", "Sentry (preprint)", 0.953, 83.33, None, "arXiv 2609.12365"),
]


def main_table():
    rows = [dict(block=b, model=m, auc_mean=a, score_mean=s, score_sd=sd, source=src) for b, m, a, s, sd, src in PUBLISHED]
    v = np.load(C.PROC / "vtac.npz")
    yt = v["y"][v["split"] == "test"]
    rows.append(dict(block="ours", model="B0 monitor as-is", auc_mean=None, score_mean=challenge_score(yt, np.ones_like(yt)),
                     score_sd=0.0, tpr_mean=1.0, tnr_mean=0.0, n_params=0, source="ours"))
    names = {"gbm_sqi": "B1 LightGBM-SQI", "fcn": "M1 FCN", "fcn_sqi": "M2 FCN+SQI"}
    for key, label in names.items():
        f = C.MODELS / f"preds_{key}.parquet"
        if not f.exists():
            continue
        d = pd.read_parquet(f)
        ms, val_scores = [], []
        for s, g in d.groupby("seed"):
            gv, gt = g[g.split == "val"], g[g.split == "test"]
            t = best_threshold(gv.y.values, gv.p.values)
            ms.append(metrics_at(gt.y.values, gt.p.values, t))
            val_scores.append(metrics_at(gv.y.values, gv.p.values, t)["score"])
        mdf = pd.DataFrame(ms)
        npar = None
        if key != "gbm_sqi":
            ck = torch.load(C.MODELS / f"{key}_s0.pt", weights_only=False)
            npar = ck["n_params"]
        rows.append(dict(block="ours", model=label, key=key, n_seeds=len(ms), n_params=npar,
                         val_score_mean=float(np.mean(val_scores)),
                         **{f"{k}_mean": mdf[k].mean() for k in ("auc", "score", "tpr", "tnr", "ppv", "f1")},
                         **{f"{k}_sd": mdf[k].std(ddof=1) if len(mdf) > 1 else 0.0 for k in ("auc", "score", "tpr", "tnr", "ppv", "f1")},
                         source="ours"))
    t = pd.DataFrame(rows)
    t.to_csv(C.METRICS / "main_table.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(t[["block", "model", "auc_mean", "auc_sd", "score_mean", "score_sd", "tpr_mean", "tnr_mean"]].round(3).to_string()
              if "auc_sd" in t else t.to_string())


if __name__ == "__main__":
    PL.guard_frozen(__file__)
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["fcn", "fcn_sqi"])
    ap.add_argument("--seeds", nargs="+", type=int, default=list(C.SEEDS))
    ap.add_argument("--max-epochs", type=int, default=100)
    ap.add_argument("--crossfit", action="store_true")
    ap.add_argument("--table-only", action="store_true")
    a = ap.parse_args()
    if a.crossfit:
        for kind in a.models:
            crossfit(kind, max_epochs=a.max_epochs)
    elif not a.table_only:
        run_seeds(a.models, a.seeds, a.max_epochs)
    main_table()

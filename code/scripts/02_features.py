"""Compute SQI / physiology features for VTaC and Challenge 2015 windows -> parquet."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from alarmtriage import config as C
from alarmtriage import pipeline as PL
from alarmtriage.sqi import FEATURES, features


def _job(args):
    x, m = args
    return features(x, m)


def run(npz_name: str, out_name: str, workers: int = 10):
    d = np.load(C.PROC / npz_name, allow_pickle=False)
    jobs = list(zip(d["X10raw"], d["mask"]))
    with ProcessPoolExecutor(workers) as ex:
        rows = list(ex.map(_job, jobs, chunksize=32))
    df = pd.DataFrame(rows, columns=FEATURES)
    df.insert(0, "event", d["event"])
    df.insert(1, "split", d["split"])
    df.insert(2, "y", d["y"])
    df.to_parquet(C.PROC / out_name, index=False)
    nan_rate = df[FEATURES].isna().mean().sort_values(ascending=False)
    print(f"{out_name}: {df.shape}; most-missing features:\n{nan_rate.head(6).round(3).to_string()}", flush=True)
    return df


if __name__ == "__main__":
    PL.guard_frozen(__file__)
    v = run("vtac.npz", "features_vtac.parquet")
    c = run("cinc15_vt.npz", "features_cinc15.parquet")
    # quick sanity: univariate AUCs on VTaC train
    from sklearn.metrics import roc_auc_score
    tr = v[v.split == "train"]
    aucs = {}
    for f in FEATURES:
        s = tr[f]
        ok = s.notna()
        if ok.sum() > 100 and s[ok].nunique() > 1:
            a = roc_auc_score(tr.y[ok], s[ok])
            aucs[f] = max(a, 1 - a)
    print("top univariate |AUC| (train):")
    print(pd.Series(aucs).sort_values(ascending=False).head(12).round(3).to_string())

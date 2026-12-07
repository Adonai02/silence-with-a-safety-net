"""Shared helpers for the post-training scripts (05-09): predictions, best model, representative seed."""
from __future__ import annotations

import json
from functools import lru_cache

import numpy as np
import pandas as pd

from . import config as C
from .evaluate import best_threshold, metrics_at

MODEL_KEYS = ("gbm_sqi", "fcn", "fcn_sqi")


@lru_cache(maxsize=None)
def preds(model: str) -> pd.DataFrame:
    return pd.read_parquet(C.MODELS / f"preds_{model}.parquet")


def available_models() -> list[str]:
    return [m for m in MODEL_KEYS if (C.MODELS / f"preds_{m}.parquet").exists()]


def seed_frame(model: str, seed: int) -> pd.DataFrame:
    d = preds(model)
    return d[d.seed == seed]


def t_star(model: str, seed: int) -> float:
    g = seed_frame(model, seed)
    gv = g[g.split == "val"]
    return best_threshold(gv.y.values, gv.p.values)


def seed_test_metrics(model: str) -> pd.DataFrame:
    rows = []
    for s in sorted(preds(model).seed.unique()):
        g = seed_frame(model, s)
        t = t_star(model, s)
        gv, gt = g[g.split == "val"], g[g.split == "test"]
        rows.append({"seed": s, "t_star": t, "val_score": metrics_at(gv.y, gv.p, t)["score"],
                     **metrics_at(gt.y, gt.p, t)})
    return pd.DataFrame(rows)


NET_KEYS = ("fcn", "fcn_sqi")


def best_model() -> str:
    """Network (M1 or M2, plan §6) with the highest mean VALIDATION Challenge Score.

    Restricted to the networks because 07_explain (Integrated Gradients), 08_examples and the demo all
    need the certified model to be the network they explain; picking B1 here would pair GBM thresholds
    with network scores. Falls back to any available model only if no network exists yet.
    """
    cands = [m for m in available_models() if m in NET_KEYS] or available_models()
    best, best_v = None, -1.0
    for m in cands:
        v = seed_test_metrics(m).val_score.mean()
        if v > best_v:
            best, best_v = m, v
    return best


REP_RULES = ("median", "median_certified")


def representative_seed(model: str, rule: str = "median", certified_seeds: list[int] | None = None) -> int:
    """Seed for figures/examples.

    rule="median" (plan/code/PLAN.md §6): seed with the median test Challenge Score.
    rule="median_certified": the same, but only among `certified_seeds` (seeds that certify at alpha=0.05 on
    validation); falls back to "median" if none certify. Certification uses validation data only.
    """
    t = seed_test_metrics(model)
    if rule == "median_certified" and certified_seeds:
        t = t[t.seed.isin(certified_seeds)]
    elif rule not in REP_RULES:
        raise ValueError(rule)
    t = t.sort_values("score").reset_index(drop=True)
    return int(t.seed.iloc[len(t) // 2])


def save_json(obj, path):
    def conv(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return None if not np.isfinite(o) else float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, float) and not np.isfinite(o):
            return None
        raise TypeError(type(o))
    def clean(o):   # plain-float NaN/inf never reach `default`; map them to null so strict parsers (JS) accept the file
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, float) and not np.isfinite(o):
            return None
        if isinstance(o, np.floating):
            return None if not np.isfinite(o) else float(o)
        if isinstance(o, np.ndarray):
            return clean(o.tolist())
        return o
    path.write_text(json.dumps(clean(obj), indent=2, default=conv, allow_nan=False))


def load_json(path):
    return json.loads(path.read_text())


def guard_frozen(script: str) -> None:
    """Refuse to overwrite the outputs behind a frozen results/summary.json unless FORCE=1 or --force.

    Call first thing in a pipeline script. `--force` is removed from sys.argv so argparse never sees it.
    run_variant.sh writes to results/variants/<name>/, whose summary.json is never frozen.
    """
    import os
    import sys
    if "--force" in sys.argv:
        sys.argv.remove("--force")
        return
    if os.environ.get("FORCE") == "1":
        return
    f = C.RESULTS / "summary.json"
    if f.exists():
        s = load_json(f)
        if s.get("frozen_at"):
            raise SystemExit(f"{os.path.basename(script)}: results/summary.json is FROZEN ({s.get('version')}, "
                             f"{s['frozen_at']}); this step would overwrite the outputs behind it. Use FORCE=1 or "
                             "--force, or scripts/run_variant.sh for a side-by-side copy.")

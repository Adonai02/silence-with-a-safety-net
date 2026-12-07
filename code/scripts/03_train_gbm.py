"""B1: LightGBM on SQI features (5 seeds) + SHAP values for the one-line reasons.

Outputs: results/models/preds_gbm_sqi.parquet (event, split, seed, model, p, y)
         results/models/shap_gbm_seed0.parquet (event, split, <feature SHAP>...)
         results/models/gbm_s{seed}.txt
"""
from __future__ import annotations

import json

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap

from alarmtriage import config as C
from alarmtriage import pipeline as PL
from alarmtriage.evaluate import best_threshold, metrics_at
from alarmtriage.sqi import FEATURES


def main():
    PL.guard_frozen(__file__)
    v = pd.read_parquet(C.PROC / "features_vtac.parquet")
    e = pd.read_parquet(C.PROC / "features_cinc15.parquet")
    tr, va = v[v.split == "train"], v[v.split == "val"]
    preds, info = [], {}
    for seed in C.SEEDS:
        params = dict(objective="binary", learning_rate=0.05, num_leaves=31, min_data_in_leaf=20,
                      feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, scale_pos_weight=C.POS_WEIGHT,
                      seed=seed, verbose=-1, deterministic=True, num_threads=8)
        dtr = lgb.Dataset(tr[FEATURES], tr.y)
        dva = lgb.Dataset(va[FEATURES], va.y, reference=dtr)
        bst = lgb.train(params, dtr, num_boost_round=2000, valid_sets=[dva],
                        callbacks=[lgb.early_stopping(100, verbose=False)])
        bst.save_model(str(C.MODELS / f"gbm_s{seed}.txt"))
        for df in (v, e):
            p = bst.predict(df[FEATURES], num_iteration=bst.best_iteration)
            preds.append(pd.DataFrame({"event": df.event, "split": df.split, "seed": seed,
                                       "model": "gbm_sqi", "p": p, "y": df.y}))
        pv = preds[-2][preds[-2].split == "val"]
        t = best_threshold(pv.y, pv.p)
        pt = preds[-2][preds[-2].split == "test"]
        m = metrics_at(pt.y, pt.p, t)
        info[seed] = {"best_iter": bst.best_iteration, "t_star": t, **{k: m[k] for k in ("auc", "score", "tpr", "tnr", "ppv")}}
        print(f"gbm seed {seed}: iters {bst.best_iteration} test AUC {m['auc']:.3f} score {m['score']:.2f}", flush=True)
        if seed == 0:
            expl = shap.TreeExplainer(bst)
            allf = pd.concat([v, e], ignore_index=True)
            sv = expl.shap_values(allf[FEATURES])
            sv = sv[1] if isinstance(sv, list) else sv
            sh = pd.DataFrame(sv, columns=FEATURES)
            sh.insert(0, "event", allf.event.values)
            sh.insert(1, "split", allf.split.values)
            sh.to_parquet(C.MODELS / "shap_gbm_seed0.parquet", index=False)
            imp = pd.Series(np.abs(sv).mean(0), index=FEATURES).sort_values(ascending=False)
            print("top SHAP features:\n" + imp.head(10).round(3).to_string(), flush=True)
    pd.concat(preds, ignore_index=True).to_parquet(C.MODELS / "preds_gbm_sqi.parquet", index=False)
    (C.METRICS / "gbm_seeds.json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()

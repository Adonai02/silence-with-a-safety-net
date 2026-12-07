"""External test on Challenge 2015 VT alarms with the FROZEN VTaC model, temperature, t* and lambda.

H2: does the promise (true alarms among quieted <= alpha) survive the move to a new data source?
Recalibration fix: 100 random 50/50 splits of the Challenge VT alarms, LTT on one half, evaluate the other.
Outputs: results/metrics/external.csv, external_summary.json, external_recal.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from alarmtriage import config as C
from alarmtriage import pipeline as PL
from alarmtriage.certify import cp_interval, evaluate_rule, ltt
from alarmtriage.evaluate import bootstrap_ci, metrics_at, safe_auc


def main():
    PL.guard_frozen(__file__)
    cs = PL.load_json(C.METRICS / "certify_summary.json")
    model, rep = cs["model"], cs["representative_seed"]
    cert = pd.read_csv(C.METRICS / "certified.csv")
    rows = []
    for seed in sorted(PL.preds(model).seed.unique()):
        g = PL.seed_frame(model, seed)
        ex = g[g.split == "external"]
        ts = PL.t_star(model, seed)
        m = metrics_at(ex.y.values, ex.p.values, ts)
        auc = bootstrap_ci(ex.y.values, ex.p.values, safe_auc, n=1000, seed=seed)
        for a in C.ALPHAS:
            c = cert[(cert.seed == seed) & (cert.alpha == a)].iloc[0]
            lam = None if pd.isna(c["lambda"]) else float(c["lambda"])
            ev = evaluate_rule(ex.p.values, ex.y.values, lam, ts)
            pt, lo, hi = ev["realized_risk"]
            held = None if lam is None else bool((ev["n_quiet"] == 0 or pt <= a) and lo <= a)
            rows.append({"seed": seed, "alpha": a, "certified_on_vtac": lam is not None, "lambda": lam,
                         "auc": auc[0], "auc_lo": auc[1], "auc_hi": auc[2], "score": m["score"],
                         "tpr": m["tpr"], "tnr": m["tnr"], "n_quiet": ev["n_quiet"],
                         "realized_risk": pt, "risk_lo": lo, "risk_hi": hi,
                         "true_silenced_count": ev["true_silenced_count"], "n_true": ev["n_true"],
                         "fa_suppressed": ev["fa_suppressed"], "alarm_reduction": ev["alarm_reduction"],
                         "guarantee_held": held})
    df = pd.DataFrame(rows)
    df.to_csv(C.METRICS / "external.csv", index=False)
    with pd.option_context("display.width", 200):
        print(df.round(3).to_string(), flush=True)

    # recalibration on the new site (representative seed)
    g = PL.seed_frame(model, rep)
    ex = g[g.split == "external"].reset_index(drop=True)
    ts = PL.t_star(model, rep)
    rng = np.random.default_rng(0)
    recal = []
    for a in (0.10, 0.05):
        for i in range(100):
            idx_t = rng.permutation(np.flatnonzero(ex.y.values == 1))
            idx_f = rng.permutation(np.flatnonzero(ex.y.values == 0))
            cal = np.r_[idx_t[: len(idx_t) // 2], idx_f[: len(idx_f) // 2]]
            te = np.setdiff1d(np.arange(len(ex)), cal)
            res = ltt(ex.p.values[cal], ex.y.values[cal], a, C.DELTA)
            ev = evaluate_rule(ex.p.values[te], ex.y.values[te], res.lam, ts)
            r = ev["realized_risk"][0]
            recal.append({"alpha": a, "split": i, "certified": res.certified,
                          "violation": bool(res.certified and ev["n_quiet"] > 0 and r > a),
                          "fa_suppressed": ev["fa_suppressed"], "realized_risk": r,
                          "true_silenced_count": ev["true_silenced_count"]})
    rc = pd.DataFrame(recal)
    rc.to_csv(C.METRICS / "external_recal.csv", index=False)
    recal_summary = {}
    for a, d in rc.groupby("alpha"):
        recal_summary[f"{a:.2f}"] = {"n_splits": len(d), "certified_rate": float(d.certified.mean()),
                                     "violation_rate": float(d.violation.mean()),
                                     "fa_suppressed": float(d.fa_suppressed.mean())}
        print(f"recalibrated alpha={a}: certified {d.certified.mean():.2f}, violation rate {d.violation.mean():.3f}, "
              f"FA suppressed {d.fa_suppressed.mean():.3f}", flush=True)

    r5 = df[(df.seed == rep) & (df.alpha == 0.05)].iloc[0]
    if not r5.certified_on_vtac:
        r5 = df[(df.seed == rep) & (df.alpha == 0.10)].iloc[0]
    a_key = f"{float(r5.alpha):.2f}"
    rc_used = recal_summary.get(a_key, {})
    PL.save_json({
        "model": model, "seed": rep, "alpha_used": float(r5.alpha),
        "auc": [float(r5.auc), float(r5.auc_lo), float(r5.auc_hi)], "score": float(r5.score),
        "realized_risk": [r5.realized_risk, r5.risk_lo, r5.risk_hi],
        "true_silenced_count": int(r5.true_silenced_count), "n_true": int(r5.n_true), "n_quiet": int(r5.n_quiet),
        "fa_suppressed": float(r5.fa_suppressed),
        "guarantee_held": None if pd.isna(r5.guarantee_held) else bool(r5.guarantee_held),
        "held_by_alpha_all_seeds": {f"{a:.2f}": df[(df.alpha == a)].guarantee_held.tolist() for a in C.ALPHAS},
        # schema (plan/README.md §6.2): flat violation_rate / fa_suppressed at alpha_used; all alphas in by_alpha
        "recalibrated": {"alpha": float(r5.alpha), "violation_rate": rc_used.get("violation_rate"),
                         "fa_suppressed": rc_used.get("fa_suppressed"), "certified_rate": rc_used.get("certified_rate"),
                         "n_splits": rc_used.get("n_splits"), "by_alpha": recal_summary},
        "vtac_test_auc_same_seed": float(PL.seed_test_metrics(model).set_index("seed").loc[rep, "auc"]),
    }, C.METRICS / "external_summary.json")


if __name__ == "__main__":
    main()

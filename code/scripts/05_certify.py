"""Certified triage (LTT + Clopper-Pearson) on VTaC: per seed x alpha, validity re-splits, sample size.

Calibration = official validation split; evaluation = official test split (applied once).
Outputs: results/metrics/certified.csv, certified_ltt_grid.csv, validity.json, samplesize.csv, certify_summary.json
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from alarmtriage import config as C
from alarmtriage import pipeline as PL
from alarmtriage.certify import evaluate_rule, ltt, sample_size_curve, validity_resplits


def per_seed(model: str) -> pd.DataFrame:
    rows, grid_rows = [], []
    for seed in sorted(PL.preds(model).seed.unique()):
        g = PL.seed_frame(model, seed)
        cal, te = g[g.split == "val"], g[g.split == "test"]
        ts = PL.t_star(model, seed)
        for a in C.ALPHAS:
            res = ltt(cal.p.values, cal.y.values, a, C.DELTA)
            ev = evaluate_rule(te.p.values, te.y.values, res.lam, ts)
            r = {"model": model, "seed": seed, "alpha": a, "certified": res.certified,
                 "lambda": res.lam, "t_star": ts,
                 "cal_n_quiet": int(res.n[res.certified_mask].max()) if res.certified else 0}
            r.update({k: ev[k] for k in ("fa_suppressed", "true_silenced", "true_silenced_count", "n_true",
                                          "defer_rate", "alarm_reduction", "quiet_rate", "n_quiet", "n_defer", "n_sound")})
            r["realized_risk"], r["risk_lo"], r["risk_hi"] = ev["realized_risk"]
            r["rule_of_three"] = ev["rule_of_three"]
            r.update({f"cell_{k}": v for k, v in ev["per_cell"].items()})
            rows.append(r)
            for j in range(len(res.grid)):
                grid_rows.append({"seed": seed, "alpha": a, "lam": res.grid[j], "n": res.n[j], "k": res.k[j],
                                  "pval": res.pval[j], "ucb": res.ucb[j], "certified": bool(res.certified_mask[j])})
    pd.DataFrame(grid_rows).to_csv(C.METRICS / "certified_ltt_grid.csv", index=False)
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> dict:
    out = {}
    nseed = df.seed.nunique()
    for a in C.ALPHAS:
        d = df[df.alpha == a]
        c = d[d.certified]
        def ms(col):
            if len(c) == 0:
                return [None, None]
            return [float(c[col].mean()), float(c[col].std(ddof=1)) if len(c) > 1 else 0.0]
        rr = [float(c.realized_risk.fillna(0).mean()), float(c.risk_lo.mean()), float(c.risk_hi.mean())] if len(c) else [None] * 3
        def ms_all(col):   # every seed; an uncertified seed quiets nothing (fa_suppressed = 0, all sub-t* DEFER)
            return [float(d[col].mean()), float(d[col].std(ddof=1)) if len(d) > 1 else 0.0]
        out[f"{a:.2f}"] = {
            "certified_seeds": f"{len(c)}/{nseed}",
            "lambda": ms("lambda"), "fa_suppressed": ms("fa_suppressed"), "true_silenced": ms("true_silenced"),
            "true_silenced_count": ms("true_silenced_count"), "realized_risk": rr,
            "defer_rate": ms("defer_rate"), "alarm_reduction": ms("alarm_reduction"),
            "n_seeds_defer_band_empty": int(((c["lambda"] >= c.t_star)).sum()) if len(c) else 0,
            "all_seeds": {k: ms_all(k) for k in ("fa_suppressed", "true_silenced", "true_silenced_count",
                                                 "defer_rate", "alarm_reduction")},
            "note": "mean/sd over certified seeds only; all_seeds = mean/sd over every seed with uncertified seeds "
                    "counted as quieting nothing; realized_risk = [mean point, mean CP lo, mean CP hi]",
        }
    return out


def rep_warnings(df: pd.DataFrame, rep: int) -> list[str]:
    """Loud notes about the representative seed's operating point (they change the story cards)."""
    out = []
    r = df[df.seed == rep].set_index("alpha")
    if not bool(r.loc[0.05, "certified"]):
        out.append(f"representative seed {rep} does NOT certify at alpha=0.05; story falls back to alpha=0.10 "
                   f"(plan §10.1)")
        used = 0.10 if bool(r.loc[0.10, "certified"]) else None
    else:
        used = 0.05
    if used is not None and r.loc[used, "lambda"] >= r.loc[used, "t_star"]:
        out.append(f"seed {rep} at alpha={used:.2f}: lambda {r.loc[used, 'lambda']:.4f} >= t* {r.loc[used, 't_star']:.4f}"
                   f" -> no DEFER band (QUIET overrides SOUND on [t*, lambda]); E3 'Bed 4' card will be empty")
    if used is None:
        out.append(f"representative seed {rep} certifies at neither 0.05 nor 0.10: nothing is quieted")
    return out


def main():
    PL.guard_frozen(__file__)
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--skip-samplesize", action="store_true")
    ap.add_argument("--rep-rule", choices=PL.REP_RULES, default="median_certified",
                    help="median_certified (default; user decision 2026-11-23, option b) = median test Score among seeds "
                         "that certify at alpha=0.05 on validation; median = plan §6 (median test Score over all seeds)")
    a = ap.parse_args()
    model = a.model or PL.best_model()
    df = per_seed(model)
    df.to_csv(C.METRICS / "certified.csv", index=False)
    cert05 = sorted(int(x) for x in df[(df.alpha == 0.05) & df.certified].seed)
    rep_plan = PL.representative_seed(model, "median")
    rep = PL.representative_seed(model, a.rep_rule, cert05)
    print(f"best model = {model}; representative seed = {rep} (rule {a.rep_rule}; plan-rule seed {rep_plan}; "
          f"seeds certified at 0.05: {cert05})", flush=True)
    warnings = rep_warnings(df, rep)
    n05 = f"{len(cert05)}/{df.seed.nunique()}"
    disclosure = None
    if a.rep_rule == "median_certified" and rep != rep_plan:
        disclosure = (f"Representative seed {rep} was chosen post hoc by the rule 'median test Score among seeds that "
                      f"certify at alpha=0.05' (user decision 2026-11-23). The pre-registered plan rule 'median test Score "
                      f"over all seeds' picks seed {rep_plan}, which does not certify at alpha=0.05 (it misses by one true "
                      f"alarm), so its story would fall back to alpha=0.10 with no DEFER band. {n05} seeds certify at "
                      f"alpha=0.05. Headline numbers average over seeds (certified seeds only, and all seeds with "
                      f"uncertified seeds counted as quieting nothing); figures, example cards, the per-100 breakdown, the "
                      f"validity re-splits, the external test and the explanations use seed {rep}.")
        warnings.append("DISCLOSURE: " + disclosure)
    for w in warnings:
        print("WARNING: " + w, flush=True)
    # also certify the other models (for the trade-off figure / ablation)
    others = [m for m in PL.available_models() if m != model]
    if others:
        pd.concat([per_seed(m) for m in others]).to_csv(C.METRICS / "certified_other_models.csv", index=False)
        per_seed(model)  # rewrite grid file for the best model
    summ = summarize(df)
    with pd.option_context("display.width", 200):
        print(df[["seed", "alpha", "certified", "lambda", "fa_suppressed", "true_silenced_count", "realized_risk",
                  "risk_hi", "defer_rate", "alarm_reduction"]].round(3).to_string())

    # validity: pooled val+test of the representative seed, grouped by patient record
    g = PL.seed_frame(model, rep)
    vt = np.load(C.PROC / "vtac.npz")
    rec = dict(zip(vt["event"], vt["record"]))
    pool = g[g.split.isin(["val", "test"])]
    groups = pool.event.map(rec).values
    validity = {}
    for al in (0.10, 0.05, 0.02):
        v = validity_resplits(pool.p.values, pool.y.values, groups, al, C.DELTA, n_splits=200, seed=0)
        validity[f"{al:.2f}"] = v
        print(f"validity alpha={al}: certified {v['n_certified']}/200, violation rate {v['violation_rate']:.3f} "
              f"(given certified {v['violation_rate_given_certified']:.3f})", flush=True)

    # sample size from out-of-fold scores (if cross-fitting has been run)
    samplesize = {}
    oof = C.MODELS / f"oof_{model}.parquet"
    if not oof.exists():   # run_all.sh cross-fits fcn_sqi; use any OOF file rather than silently skipping
        alt = sorted(C.MODELS.glob("oof_*.parquet"))
        if alt:
            oof = alt[0]
            print(f"(no OOF scores for {model}; sample-size curve uses {oof.name})", flush=True)
    if not a.skip_samplesize and oof.exists():
        samplesize["model"] = oof.stem.removeprefix("oof_")
        o = pd.read_parquet(oof).dropna(subset=["p"])
        sizes = [100, 200, 400, 800, 1600, 3200, len(o)]
        rows = sample_size_curve(o.p.values, o.y.values, (0.10, 0.05, 0.02), sizes, n_rep=200, seed=0)
        ss = pd.DataFrame(rows)
        ss.to_csv(C.METRICS / "samplesize.csv", index=False)
        print(ss.round(3).to_string(), flush=True)
        for al in (0.10, 0.05, 0.02):
            # the largest size is the whole pool: every "subsample" is identical, so P(cert) there is 0 or 1
            d = ss[(ss.alpha == al) & (ss.p_certified >= 0.8)]
            samplesize[f"{al:.2f}"] = {"n_needed_for_80pct_certified": int(d.n.min()) if len(d) else None,
                                       "max_n_tested": int(ss.n.max())}
    elif not oof.exists():
        print("(no OOF scores yet: run 04_train_nets.py --crossfit for the sample-size experiment)", flush=True)

    PL.save_json({"model": model, "representative_seed": rep, "representative_rule": a.rep_rule,
                  "representative_seed_plan_rule": rep_plan, "seeds_certified_0.05": cert05,
                  "representative_rule_disclosure": disclosure,
                  "warnings": warnings, "certified": summ,
                  "validity": {k: {kk: vv for kk, vv in v.items() if kk != "risks"} for k, v in validity.items()},
                  "samplesize": samplesize}, C.METRICS / "certify_summary.json")
    PL.save_json(validity, C.METRICS / "validity.json")


if __name__ == "__main__":
    main()

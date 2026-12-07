"""Build results/summary.json (schema: plan/README.md §6.2) and results/numbers.tex (plan/code/PLAN.md §12)."""
from __future__ import annotations

import datetime as dt
import json

import numpy as np
import pandas as pd

from . import config as C
from . import pipeline as PL
from .evaluate import challenge_score

ALPHA_WORD = {0.10: "Ten", 0.05: "Five", 0.02: "Two", 0.01: "One"}


def _ms(s: pd.Series):
    s = s.dropna()
    if len(s) == 0:
        return [None, None]
    return [float(s.mean()), float(s.std(ddof=1)) if len(s) > 1 else 0.0]


def _load(name):
    f = C.METRICS / name
    return PL.load_json(f) if f.exists() else None


def build(version: str = "draft", frozen: bool = False) -> dict:
    counts = _load("data_counts.json") or {}
    vt = counts.get("vtac", {})
    ex = counts.get("cinc15_vt", {})
    s: dict = {"version": version, "frozen_at": dt.datetime.now().isoformat(timespec="seconds") if frozen else None}
    s["data"] = {
        "vtac": {"n_train": vt.get("split", {}).get("train"), "n_val": vt.get("split", {}).get("val"),
                 "n_test": vt.get("split", {}).get("test"), "n_test_true": vt.get("n_true_by_split", {}).get("test"),
                 "n_events": vt.get("n_events"), "n_true": vt.get("n_true"), "n_records": vt.get("n_records"),
                 "pct_false": (1 - vt["n_true"] / vt["n_events"]) if vt.get("n_events") else None},
        "cinc15_vt": {"n": ex.get("n"), "n_true": ex.get("n_true")},
    }
    v = np.load(C.PROC / "vtac.npz")
    yt = v["y"][v["split"] == "test"]
    models = {"monitor_as_is": {"tpr": 1.0, "tnr": 0.0, "score": challenge_score(yt, np.ones_like(yt))}}
    import torch
    for m in PL.available_models():
        t = PL.seed_test_metrics(m)
        npar = 0
        if m != "gbm_sqi":
            npar = torch.load(C.MODELS / f"{m}_s0.pt", weights_only=False)["n_params"]
        models[m] = {k: _ms(t[k]) for k in ("auc", "score", "tpr", "tnr", "ppv")}
        models[m]["n_params"] = int(npar)
        models[m]["n_seeds"] = int(len(t))
    vis = _load("vision_llm.json")
    models["vision_llm"] = vis if vis else None
    s["models"] = models
    cs = _load("certify_summary.json") or {}
    s["best_model"] = cs.get("model")
    s["representative_seed"] = cs.get("representative_seed")
    s["representative_rule"] = cs.get("representative_rule", "median")
    s["seeds_certified_0.05"] = cs.get("seeds_certified_0.05")
    s["representative_seed_plan_rule"] = cs.get("representative_seed_plan_rule")
    s["representative_rule_disclosure"] = cs.get("representative_rule_disclosure")
    s["certified"] = cs.get("certified")
    s["validity"] = {k: {"n_splits": v_["n_splits"], "violation_rate": v_["violation_rate"],
                         "n_certified": v_["n_certified"],
                         "violation_rate_given_certified": v_["violation_rate_given_certified"]}
                     for k, v_ in (cs.get("validity") or {}).items()}
    s["samplesize"] = cs.get("samplesize")
    s["external"] = _load("external_summary.json")
    e = _load("explain.json")
    s["explain"] = e
    exm = _load("examples.json")
    if exm:
        key = f"per100_{exm['alpha']:.2f}"
        pc = exm.get(key, {})
        icons = pc.get("icons", {})
        s["per100"] = {"alpha": exm["alpha"], **icons, "exact": pc.get("exact_per100"), "counts_test": pc.get("counts"),
                       "method": "largest remainder; a nonzero true_quiet or true_defer always gets >= 1 icon, taken from the "
                                 "non-true cell with the largest rounding surplus (conservative)"}
        s["per100_alt"] = {k: v_ for k, v_ in exm.items() if k.startswith("per100_") and k != key}
        s["examples"] = [x for x in exm["examples"]]
        s["night_timeline"] = exm.get("night")
        s["warnings"] = list(dict.fromkeys((cs.get("warnings") or []) + (exm.get("warnings") or [])))
    else:
        s["per100"], s["examples"] = None, []
        s["warnings"] = cs.get("warnings") or []
    s["hypotheses"] = hypotheses(s)
    return s


def hypotheses(s: dict) -> dict:
    out = {}
    best = s.get("best_model")
    c5 = (s.get("certified") or {}).get("0.05") or {}
    if best:
        npar = (s["models"].get(best) or {}).get("n_params")
        out["H1"] = {"claim": "<1M-parameter model certifies suppression at alpha=0.05 on VTaC test",
                     "certified_seeds": c5.get("certified_seeds"), "n_params": npar,
                     "fa_suppressed": c5.get("fa_suppressed")}
    ext = s.get("external") or {}
    if ext:
        out["H2"] = {"claim": "frozen model + threshold keep realized risk <= alpha on Challenge 2015 VT",
                     "alpha_used": ext.get("alpha_used"), "guarantee_held": ext.get("guarantee_held"),
                     "realized_risk": ext.get("realized_risk"), "recalibrated": ext.get("recalibrated")}
    e = s.get("explain") or {}
    if e:
        out["H3"] = {"claim": "attribution is faithful (deletion) and pulse channels weigh more in quieted false alarms",
                     "deletion_top10": e.get("deletion_drop_top10"), "deletion_random10": e.get("deletion_drop_random10"),
                     "deletion_p": e.get("deletion_wilcoxon_p"),
                     "pulse_share_quieted_false": e.get("pulse_attr_share_quieted_false_pulse_present"),
                     "pulse_share_sounded_true": e.get("pulse_attr_share_sounded_true_pulse_present")}
    vis = (s.get("models") or {}).get("vision_llm")
    if vis:
        out["H4"] = {"claim": "a general vision-language model reading the strip underperforms the small CNN",
                     "model": vis.get("model_name"), "auc": vis.get("auc"), "score": vis.get("score"),
                     "kappa": vis.get("kappa"), "m2_seed_auc": vis["m2"]["auc"], "m2_seed_score": vis["m2"]["score"],
                     "held": bool(vis.get("score") is not None and vis["score"] < vis["m2"]["score"])}
    return out


# ---------------------------------------------------------------- numbers.tex
def _pct(x, d=1):
    return None if x is None else f"{100 * x:.{d}f}\\%"


def _pm(ms, d=3, scale=1.0, pct=False):
    if not ms or ms[0] is None:
        return None
    m, sd = ms[0] * scale, (ms[1] or 0) * scale
    suf = "\\%" if pct else ""
    return f"{m:.{d}f}{suf}~$\\pm$~{sd:.{d}f}{suf}"


def macros(s: dict) -> dict[str, str | None]:
    M: dict[str, str | None] = {}
    d = s["data"]
    M["NTrain"], M["NVal"], M["NTest"] = (f"{d['vtac'][k]:,}" if d["vtac"][k] else None for k in ("n_train", "n_val", "n_test"))
    M["NTestTrue"] = str(d["vtac"]["n_test_true"])
    M["NExt"], M["NExtTrue"] = str(d["cinc15_vt"]["n"]), str(d["cinc15_vt"]["n_true"])
    mo = s["models"]
    M["BzeroScore"] = f"{mo['monitor_as_is']['score']:.1f}"
    for key, pre in (("gbm_sqi", "Gbm"), ("fcn", "Fcn"), ("fcn_sqi", "FcnSqi")):
        mm = mo.get(key)
        M[f"{pre}AUC"] = _pm(mm["auc"], 3) if mm else None
        M[f"{pre}Score"] = _pm(mm["score"], 1) if mm else None
        M[f"{pre}TPR"] = _pm(mm["tpr"], 1, 100, True) if mm else None
        M[f"{pre}TNR"] = _pm(mm["tnr"], 1, 100, True) if mm else None
        M[f"{pre}Params"] = (f"{mm['n_params'] / 1000:.0f}k" if mm and mm["n_params"] else None)
    M["BestModel"] = {"fcn_sqi": "FCN+SQI", "fcn": "FCN", "gbm_sqi": "LightGBM-SQI"}.get(s.get("best_model"))
    cert = s.get("certified") or {}
    for a, w in ALPHA_WORD.items():
        c = cert.get(f"{a:.2f}") or {}
        M[f"Cert{w}Seeds"] = c.get("certified_seeds")
        M[f"Cert{w}FaSupp"] = _pct((c.get("fa_suppressed") or [None])[0])
        M[f"Cert{w}TrueSil"] = _pct((c.get("true_silenced") or [None])[0])
        tsc = (c.get("true_silenced_count") or [None])[0]
        M[f"Cert{w}TrueSilCount"] = None if tsc is None else f"{tsc:.1f}"
        rr = c.get("realized_risk") or [None, None, None]
        M[f"Cert{w}Risk"] = _pct(rr[0])
        M[f"Cert{w}RiskHi"] = _pct(rr[2])
        M[f"Cert{w}Defer"] = _pct((c.get("defer_rate") or [None])[0])
        M[f"Cert{w}Reduction"] = _pct((c.get("alarm_reduction") or [None])[0])
        al = c.get("all_seeds") or {}   # every seed; uncertified seeds quiet nothing (cannot overstate)
        M[f"Cert{w}FaSuppAll"] = _pct((al.get("fa_suppressed") or [None])[0])
        tsa = (al.get("true_silenced_count") or [None])[0]
        M[f"Cert{w}TrueSilCountAll"] = None if tsa is None else f"{tsa:.1f}"
        M[f"Cert{w}DeferAll"] = _pct((al.get("defer_rate") or [None])[0])
    val = s.get("validity") or {}
    M["ValidFiveViol"] = _pct((val.get("0.05") or {}).get("violation_rate"))
    M["ValidTenViol"] = _pct((val.get("0.10") or {}).get("violation_rate"))
    for a, w in (("0.10", "Ten"), ("0.05", "Five")):
        v_ = val.get(a) or {}
        if v_:
            M[f"Valid{w}ViolCount"] = str(round(v_["violation_rate"] * v_["n_splits"]))   # e.g. "1" (of NSplits)
            M[f"Valid{w}Certified"] = str(v_["n_certified"])
            M[f"Valid{w}ViolGivenCert"] = _pct(v_.get("violation_rate_given_certified"))
    M["ValidNSplits"] = str((val.get("0.10") or {}).get("n_splits", 200))
    ss = s.get("samplesize") or {}
    for a, w in ((0.02, "Two"), (0.05, "Five"), (0.10, "Ten")):
        n = (ss.get(f"{a:.2f}") or {}).get("n_needed_for_80pct_certified")
        mx = (ss.get(f"{a:.2f}") or {}).get("max_n_tested")
        M[f"SampleNeeded{w}"] = f"{n:,}" if n else (f"$>${mx:,}" if mx else None)
    e = s.get("external") or {}
    M["ExtAUC"] = f"{e['auc'][0]:.3f} [{e['auc'][1]:.3f}, {e['auc'][2]:.3f}]" if e else None
    M["ExtScore"] = f"{e['score']:.1f}" if e else None
    rr = (e.get("realized_risk") if e else None) or [None, None, None]
    M["ExtRisk"] = _pct(rr[0]) if rr[0] is not None else ("n/a" if e else None)
    M["ExtRiskHi"] = _pct(rr[2])
    M["ExtGuaranteeHeld"] = None if not e else ("yes" if e.get("guarantee_held") else ("no" if e.get("guarantee_held") is False else "n/a"))
    rc = (e.get("recalibrated") or {}) if e else {}
    M["ExtRecalViol"] = _pct(rc.get("violation_rate"))
    M["ExtRecalFaSupp"] = _pct(rc.get("fa_suppressed"))
    M["ExtRecalCertified"] = _pct(rc.get("certified_rate"), 0)   # at alpha_used; 0% -> the two above are vacuous
    r10 = (rc.get("by_alpha") or {}).get("0.10") or {}
    M["ExtRecalTenCertified"] = _pct(r10.get("certified_rate"), 0)
    M["ExtRecalTenViol"] = _pct(r10.get("violation_rate"))
    M["ExtRecalTenFaSupp"] = _pct(r10.get("fa_suppressed"))   # averaged over all splits, uncertified = 0
    x = s.get("explain") or {}
    M["DelTopTen"] = f"{x['deletion_drop_top10']:.2f}" if x else None
    M["DelRandTen"] = f"{x['deletion_drop_random10']:.2f}" if x else None
    M["PulseShareQuiet"] = _pct(x.get("pulse_attr_share_quieted_false_pulse_present")) if x else None
    M["PulseShareSound"] = _pct(x.get("pulse_attr_share_sounded_true_pulse_present")) if x else None
    p = s.get("per100") or {}
    if p:
        M["PerHundredFalseQuiet"] = str(p["false_quiet"])
        M["PerHundredTrueQuiet"] = str(p["true_quiet"])
        M["PerHundredTrueQuietExact"] = f"{p['exact']['true_quiet']:.1f}"
        M["PerHundredSound"] = str(p["true_sound"] + p["false_sound"])
        M["PerHundredDefer"] = str(p["true_defer"] + p["false_defer"])
        M["PerHundredAlpha"] = f"{p['alpha']:.2f}"
        ex = p.get("exact") or {}
        if ex:   # exact per-100 values for the text (icons are rounded)
            M["PerHundredFalseQuietExact"] = f"{ex['false_quiet']:.1f}"
            M["PerHundredSoundExact"] = f"{ex['true_sound'] + ex['false_sound']:.1f}"
            M["PerHundredDeferExact"] = f"{ex['true_defer'] + ex['false_defer']:.1f}"
            M["PerHundredTrueDeferExact"] = f"{ex['true_defer']:.1f}"
            M["PerHundredNoLongerSoundExact"] = f"{100 - ex['true_sound'] - ex['false_sound']:.1f}"
    vis = mo.get("vision_llm") or {}
    M["VisAUC"] = f"{vis['auc']:.3f}" if vis.get("auc") is not None else None
    M["VisScore"] = f"{vis['score']:.1f}" if vis.get("score") is not None else None
    M["VisKappa"] = f"{vis['kappa']:.2f}" if vis.get("kappa") is not None else None
    M["VisCost"] = f"\\${vis['cost_usd']:.2f}" if vis.get("cost_usd") is not None else None
    if vis:
        M["VisModel"] = vis.get("model_name")
        M["VisParams"] = vis.get("n_params_text")
        M["VisN"] = str(vis["n_events"])
        M["VisInvalid"] = str(vis["n_invalid"] + vis["n_missing"])
        M["VisAUCLo"], M["VisAUCHi"] = (f"{x:.3f}" for x in vis["auc_ci"])
        M["VisTPR"] = _pct(vis["tpr"])
        M["VisTNR"] = _pct(vis["tnr"])
        M["VisMissedVT"] = str(vis["fn"])
        M["VisAgree"] = _pct(vis["agreement"], 0)
        M["VisConfMode"] = f"{vis['confidence_mode']:.2f}"
        M["VisConfModeShare"] = _pct(vis["confidence_mode_share"], 0)
        M["VisNDistinctConf"] = str(vis["n_distinct_confidence"])
        M["VisBalAcc"] = _pct(vis["balanced_accuracy"]) if vis.get("balanced_accuracy") is not None else None
        M["VisFN"], M["VisTP"], M["VisTN"], M["VisFP"] = (str(vis[k]) for k in ("fn", "tp", "tn", "fp"))
        M["VisSaidVT"] = str(vis["n_said_true_vt"])
        st = vis["vs_tiers"]["SOUND_true"]
        M["VisSoundTrueN"], M["VisSoundTrueSaidVT"] = str(st["n"]), str(st["vision_says_true_vt"])
        q = vis["vs_tiers"]["QUIET_false"]
        M["VisQuietFalseN"] = str(q["n"])
        M["VisQuietFalseSaidVT"] = str(q["vision_says_true_vt"])
        M["VisMtwoSeed"] = str(vis["m2"]["seed"])
        M["VisMtwoAUC"] = f"{vis['m2']['auc']:.3f}"
        M["VisMtwoScore"] = f"{vis['m2']['score']:.1f}"
        M["VisSecPerAlarm"] = f"{vis['latency']['vision_median_s']:.0f}"
        M["VisFcnMsPerAlarm"] = f"{1000 * vis['latency']['fcn_sqi']['median_s']:.0f}"
        M["VisRunHours"] = f"{vis['latency']['vision_total_h']:.1f}"
    return M


def write_numbers(s: dict, frozen: bool) -> None:
    M = macros(s)
    lines = ["% Auto-generated by code/scripts/09_summary.py from results/summary.json. Do not edit by hand.",
             f"% version: {s['version']}  frozen_at: {s['frozen_at']}",
             "\\providecommand{\\textcolor}[2]{#2}"]
    pending = lambda k: k.startswith("Vis") or k.startswith("SampleNeeded")  # noqa: E731  (filled by later runs)
    for k, v in M.items():
        if not frozen or (v is None and pending(k)):
            val = "\\textcolor{red}{TBD}"
        else:
            val = "n/a" if v is None else v   # legitimately not applicable (e.g. 0/5 seeds certified)
        lines.append(f"\\newcommand{{\\{k}}}{{{val}}}")
    (C.RESULTS / "numbers.tex").write_text("\n".join(lines) + "\n")
    # draft values always visible to the code session (not for the report)
    (C.METRICS / "numbers_preview.txt").write_text("\n".join(f"{k} = {v}" for k, v in M.items()) + "\n")


# ---------------------------------------------------------------- README results block
def _f(x, fmt):
    return "–" if x is None else format(x, fmt)


def _msf(ms, d=3, scale=1.0):
    if not ms or ms[0] is None:
        return "–"
    return f"{ms[0] * scale:.{d}f} ± {(ms[1] or 0) * scale:.{d}f}"


def _conf_sentence(vis: dict) -> str:
    """README wording of the near-constant-confidence caveat (same facts as vision_llm.json auc_note)."""
    cv = vis["confidence_values"]
    mode = f"{vis['confidence_mode']:g}"
    n = sum(cv.values())
    rest = {k: v for k, v in cv.items() if k != mode}
    others = " and ".join(f"{v} say {float(k):.1f}" for k, v in rest.items())
    return (f"{cv[mode]} of {n} replies ({100 * vis['confidence_mode_share']:.0f}%) state confidence {mode}"
            + (f" (the other {others})" if len(rest) == 1 else (f" ({others})" if rest else "")) +
            f", so its AUC ({vis['auc']:.3f}) is close to its balanced accuracy at the verdict "
            f"({vis['balanced_accuracy']:.3f}) and is not a ranking measure comparable to M2's AUC; compare the "
            "Challenge Score instead. ")


def readme_block(s: dict) -> str:
    """Markdown results block for code/README.md, generated from summary.json (never hand-typed)."""
    L = []
    state = (f"**Frozen {s['version']}** ({s['frozen_at']})" if s.get("frozen_at")
             else "**Draft, not frozen**: numbers may still change")
    L.append(f"{state}. Source: `results/summary.json`.\n")
    mo = s["models"]
    L += ["| VTaC test set (482 alarms) | Params | AUC | Challenge Score | TPR | TNR |", "|---|---|---|---|---|---|",
          "| *Published* FCN (VTaC Table 4) | | 0.949 | 80.08 ± 2.46 | | |",
          "| *Published* rule-based (VTaC Table 4) | | | 67.32 | | |",
          f"| Ours: B0 monitor as-is | 0 | | {mo['monitor_as_is']['score']:.1f} | 100% | 0% |"]
    for key, lab in (("gbm_sqi", "B1 LightGBM-SQI"), ("fcn", "M1 FCN"), ("fcn_sqi", "M2 FCN+SQI")):
        m = mo.get(key)
        if not m:
            continue
        par = f"{m['n_params'] / 1000:.0f}k" if m.get("n_params") else "–"
        L.append(f"| Ours: {lab} | {par} | {_msf(m['auc'])} | {_msf(m['score'], 1)} | "
                 f"{_msf(m['tpr'], 1, 100)}% | {_msf(m['tnr'], 1, 100)}% |")
    vis = mo.get("vision_llm")
    if vis:
        L.append(f"| General vision AI: {vis.get('model_name')}, zero-shot, local† | {vis.get('n_params_text', '–')} | "
                 f"{vis['auc']:.3f} | {vis['score']:.1f} | {100 * vis['tpr']:.1f}% | {100 * vis['tnr']:.1f}% |")
        L.append(f"\n† Stretch (H4): one zero-shot pass over the rendered 10-s strip, a single run (no ±). "
                 f"Median {vis['latency']['vision_median_s']:.0f} s per alarm vs "
                 f"{1000 * vis['latency']['fcn_sqi']['median_s']:.0f} ms for M2 on the same laptop (vision on the GPU, "
                 f"M2 on the CPU). Agreement with M2 (seed {vis['m2']['seed']}): "
                 f"{100 * vis['agreement']:.0f}%, κ {vis['kappa']:.2f}. "
                 + (_conf_sentence(vis) if vis.get("auc_note") else
                    f"{100 * vis['confidence_mode_share']:.0f}% of its answers state confidence {vis['confidence_mode']:g}. ")
                 + (f"{vis['deviation']} " if vis.get("deviation") else "")
                 + "Details: `results/metrics/vision_llm.json`.")
    best = {"fcn_sqi": "M2 FCN+SQI", "fcn": "M1 FCN", "gbm_sqi": "B1 LightGBM-SQI"}.get(s.get("best_model"), s.get("best_model"))
    cert = s.get("certified") or {}
    if cert:
        n_true = (s["data"]["vtac"] or {}).get("n_test_true")
        L += ["", f"**Certified triage** ({best}; calibrated on validation, applied once to test; mean over certified seeds):", "",
              "| α | Seeds certified | False alarms quieted | Real VTs quieted (of "
              f"{n_true}) | Realized risk [95% CP upper] | Deferred | Alarms that no longer sound | "
              "False alarms quieted, all seeds* |",
              "|---|---|---|---|---|---|---|---|"]
        for k in ("0.10", "0.05", "0.02", "0.01"):
            c = cert.get(k) or {}
            rr = c.get("realized_risk") or [None] * 3
            L.append(f"| {k} | {c.get('certified_seeds', '–')} | {_f((c.get('fa_suppressed') or [None])[0], '.1%')} | "
                     f"{_f((c.get('true_silenced_count') or [None])[0], '.1f')} | "
                     f"{_f(rr[0], '.1%')} [{_f(rr[2], '.1%')}] | {_f((c.get('defer_rate') or [None])[0], '.1%')} | "
                     f"{_f((c.get('alarm_reduction') or [None])[0], '.1%')} | "
                     f"{_f(((c.get('all_seeds') or {}).get('fa_suppressed') or [None])[0], '.1%')} |")
        L.append("\n\\* every seed, an uncertified seed counted as quieting nothing.")
    val = s.get("validity") or {}
    if val:
        L += ["", f"**Validity** ({next(iter(val.values()))['n_splits']} patient-grouped re-splits of validation + test, "
              f"representative seed): realized risk above α in " +
              ", ".join(f"{round(v_['violation_rate'] * v_['n_splits'])} of {v_['n_splits']} re-splits at α = {k} "
                        f"({v_['n_certified']} certified)" for k, v_ in val.items()) +
              "; the promise allows up to 5% (δ)."]
    ss = s.get("samplesize") or {}
    if ss.get("0.05") or ss.get("0.02"):
        parts = []
        for k in ("0.10", "0.05", "0.02"):
            d = ss.get(k) or {}
            n = d.get("n_needed_for_80pct_certified")
            parts.append(f"α = {k}: {n:,}" if n else f"α = {k}: > {d.get('max_n_tested', 0):,}")
        L += ["", "**Calibration alarms needed** for an 80% chance to certify (out-of-fold scores): " + ", ".join(parts) + "."]
    e = s.get("external") or {}
    if e:
        rr = e.get("realized_risk") or [None] * 3
        held = {True: "yes", False: "no", None: "n/a"}[e.get("guarantee_held")]
        rc = e.get("recalibrated") or {}
        L += ["", f"**New hospital** (Challenge 2015 VT, {s['data']['cinc15_vt']['n']} alarms, frozen model, seed {e['seed']}, "
              f"α = {e['alpha_used']:.2f}): AUC {e['auc'][0]:.3f} [{e['auc'][1]:.3f}, {e['auc'][2]:.3f}], "
              f"Challenge Score {e['score']:.1f}, realized risk {_f(rr[0], '.1%')} [95% CP {_f(rr[1], '.1%')}–{_f(rr[2], '.1%')}], "
              f"{e['true_silenced_count']} of {e['n_true']} real VTs quieted; promise held: **{held}**"
              + (" (point estimate; the 95% upper bound is above α)" if e.get("guarantee_held") and rr[2] is not None
                 and rr[2] > e["alpha_used"] else "") + "."]
        byal = rc.get("by_alpha") or {}
        if byal:
            L.append("Recalibrated on half of the new site (100 splits): " + "; ".join(
                f"α = {k}: certified in {_f(v_['certified_rate'], '.0%')} of splits, violations {_f(v_['violation_rate'], '.0%')}, "
                f"false alarms quieted {_f(v_['fa_suppressed'], '.1%')}" for k, v_ in byal.items()) + ".")
    x = s.get("explain") or {}
    if x:
        L += ["", f"**Explanations** ({x.get('net_model')}, seed {x.get('net_seed')}): deleting the top-10% attributed samples "
              f"moves the logit by {x['deletion_drop_top10']:.2f} vs. {x['deletion_drop_random10']:.2f} for random deletion "
              f"(Wilcoxon p = {x['deletion_wilcoxon_p']:.1g}); pulse-channel share of attribution (alarms with a pulse channel): "
              f"{_f(x.get('pulse_attr_share_quieted_false_pulse_present'), '.1%')} in quieted false alarms vs. "
              f"{_f(x.get('pulse_attr_share_sounded_true_pulse_present'), '.1%')} in sounded real VTs."]
    p = s.get("per100") or {}
    if p:
        ex = p.get("exact") or {}
        L += ["", f"**Out of every 100 alarms** (test set, representative seed {s.get('representative_seed')}, "
              f"α = {p['alpha']:.2f}; exact values): {ex['false_quiet']:.1f} false alarms quiet, "
              f"{ex['true_defer'] + ex['false_defer']:.1f} deferred to the screen, {ex['true_sound'] + ex['false_sound']:.1f} sound; "
              f"real VTs: {ex['true_quiet']:.1f} quieted and {ex['true_defer']:.1f} deferred per 100."]
    L += ["", "*What the promise means:* with 95% confidence, at most α of the **quieted** alarms are real VTs "
          "(P(real VT | quieted) ≤ α). It is not a bound on the share of real VTs that are missed, and the DEFER tier "
          "(a silent screen note) carries no guarantee."]
    if s.get("representative_rule_disclosure"):
        L += ["", "*Representative seed:* " + s["representative_rule_disclosure"]]
    return "\n".join(L)


def update_readme(s: dict) -> None:
    f = C.CODE_DIR / "README.md"
    if C.IS_VARIANT or not f.exists():
        return
    txt = f.read_text()
    a, b = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
    if a not in txt or b not in txt:
        return
    head, rest = txt.split(a, 1)
    _, tail = rest.split(b, 1)
    f.write_text(f"{head}{a}\n{readme_block(s)}\n{b}{tail}")


def write(version="draft", frozen=False) -> dict:
    s = build(version, frozen)
    PL.save_json(s, C.RESULTS / "summary.json")
    write_numbers(s, frozen)
    update_readme(s)
    return s

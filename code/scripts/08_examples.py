"""Select E1-E5 (+ backups), render example cards, per-100 waffle, night timeline.

  uv run python scripts/08_examples.py           # full (needs 05_certify + 07_explain outputs)
  uv run python scripts/08_examples.py --quick   # EXAMPLES v0: E1/E2 from whatever model exists, no saliency

Outputs: results/figures/{pdf,png}/fig_examples_E*.{pdf,png} (+ _clean variants, backups E1b, E1c ...),
         results/examples/E*.json, fig_per100_waffle (+ _a10 or _a05 for the other alpha), fig_night_timeline, results/metrics/examples.json
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from alarmtriage import config as C
from alarmtriage import data_vtac
from alarmtriage import pipeline as PL
from alarmtriage.certify import evaluate_rule, ltt, tiers
from alarmtriage.examples import STORY, apply_picks, ecg_burst, night_timeline, post_onset_drop, render_card, select, waffle
from alarmtriage.explain import integrated_gradients, load_net, one_line_reason, smooth
from alarmtriage.preprocess import model_input
from alarmtriage.sqi import FEATURES
from alarmtriage.train import SQIScaler


def operating_point(model, seed, quick):
    """Return alpha_used, lam, t_star for the representative seed."""
    ts = PL.t_star(model, seed)
    if not quick and (C.METRICS / "certified.csv").exists():
        cert = pd.read_csv(C.METRICS / "certified.csv")
        cert = cert[(cert.seed == seed) & (cert.model == model)]
        for a in (0.05, 0.10):
            c = cert[cert.alpha == a]
            if len(c) and bool(c.iloc[0].certified):
                return a, float(c.iloc[0]["lambda"]), ts
        return 0.10, None, ts
    g = PL.seed_frame(model, seed)
    cal = g[g.split == "val"]
    for a in (0.05, 0.10):
        r = ltt(cal.p.values, cal.y.values, a, C.DELTA)
        if r.certified:
            return a, r.lam, ts
    return 0.10, None, ts


def norm_sal(a):
    s = smooth(np.abs(a))
    m = np.percentile(s, 99.5) + 1e-12
    return np.clip(s / m, 0, 1)


def main():
    PL.guard_frozen(__file__)
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    if a.quick:
        avail = PL.available_models()
        model = "fcn_sqi" if "fcn_sqi" in avail else ("fcn" if "fcn" in avail else "gbm_sqi")
        seed = int(PL.preds(model).seed.min())
    else:
        cs = PL.load_json(C.METRICS / "certify_summary.json")
        model, seed = cs["model"], cs["representative_seed"]
    alpha, lam, ts = operating_point(model, seed, a.quick)
    print(f"model {model} seed {seed}: alpha {alpha}, lambda {lam}, t* {ts:.3f}", flush=True)

    v = np.load(C.PROC / "vtac.npz")
    vs = np.load(C.PROC / "vtac_story.npz")
    e = np.load(C.PROC / "cinc15_vt.npz")
    fv = pd.read_parquet(C.PROC / "features_vtac.parquet")
    fe = pd.read_parquet(C.PROC / "features_cinc15.parquet")
    g = PL.seed_frame(model, seed).set_index("event")
    sh = pd.read_parquet(C.MODELS / "shap_gbm_seed0.parquet").set_index("event")

    # table of candidates (test + external)
    te_idx = vs["idx"]
    story_of = {ev: vs["story"][k] for k, ev in enumerate(vs["event"])}
    rows = []
    for split, arr, feats, idxs in (("test", v, fv, te_idx), ("external", e, fe, np.arange(len(e["y"])))):
        for i in idxs:
            ev = arr["event"][i]
            st = story_of[ev] if split == "test" else e["story"][i]
            f = feats.iloc[i]
            rows.append({"event": ev, "split": split, "i": int(i), "y": int(arr["y"][i]), "p": float(g.loc[ev, "p"]),
                         "pulse_present": bool(arr["mask"][i][2:].sum() > 0),
                         "steady_chaotic": float(f["steady_pulse_chaotic_ecg"]),
                         "pulse_trend": float(np.nanmin([f["abp_pulse_amp_last3s_vs_first7s"], f["ppg_pulse_amp_last3s_vs_first7s"], np.inf])),
                         "pulse_cv": float(f["min_pulse_rate_cv"]),
                         "ecg_burst": ecg_burst(st, arr["mask"][i]),
                         "post_drop": post_onset_drop(st, arr["mask"][i]) if split == "test" else np.nan})
    df = pd.DataFrame(rows)
    df["decision"] = tiers(df.p.values, lam, ts)
    sel = select(df, lam, ts, n_backup=4)          # extra candidates so backups survive de-duplication
    warnings = []
    picks_file = C.CODE_DIR / "example_picks.json"
    if not a.quick and picks_file.exists():
        warnings += apply_picks(sel, df, PL.load_json(picks_file).get("picks"), n_backup=4)
    primaries = {v_[0] for v_ in sel.values() if v_}
    sel = {k: (v_[:1] + [x for x in v_[1:] if x not in primaries])[:3] for k, v_ in sel.items()}  # no event twice
    print({k: v_ for k, v_ in sel.items()}, flush=True)
    if alpha != 0.05:
        warnings.append(f"seed {seed} does not certify at alpha=0.05; cards use alpha={alpha:.2f} (plan §10.1)")
    for slot in (["E1", "E2"] if a.quick else ["E1", "E2", "E3", "E4", "E5"]):
        if sel.get(slot):
            continue
        if slot == "E3":
            why = (f"no DEFER band: lambda {lam:.4f} >= t* {ts:.4f} at alpha={alpha:.2f}" if lam is not None and lam >= ts
                   else f"no test alarm falls in [lambda, t*) at alpha={alpha:.2f}")
        elif slot == "E1":
            why = "no quieted false alarm with a pulse" + (" (nothing certified)" if lam is None else "")
        else:
            why = "no candidate matches the selection rule"
        warnings.append(f"slot {slot} '{STORY[slot]}' is EMPTY: {why}")
    for w in warnings:
        print("WARNING: " + w, flush=True)

    # saliency
    ig = None
    if not a.quick and (C.MODELS / "ig_test.npz").exists():
        z = np.load(C.MODELS / "ig_test.npz")
        ig = {ev: z["attr"][k].astype(np.float32) for k, ev in enumerate(z["event"])}
        net_model, net_seed = str(z["model"]), int(z["seed"])
        dev = C.device()
        net, ck = load_net(C.MODELS / f"{net_model}_s{net_seed}.pt", dev)
        scaler = SQIScaler.from_state(ck["scaler"])
    ann = data_vtac.per_annotator()

    slots = ["E1", "E2"] if a.quick else ["E1", "E2", "E3", "E4", "E5"]
    meta_all = []
    for slot in slots:
        for rank, ev in enumerate(sel.get(slot, [])):
            if a.quick and rank > 1:
                break
            r = df[df.event == ev].iloc[0]
            is_ext = r.split == "external"
            arr = e if is_ext else v
            i = r.i
            st = e["story"][i] if is_ext else story_of[ev]
            feats = (fe if is_ext else fv).iloc[i][FEATURES].to_dict()
            reason = one_line_reason(feats, sh.loc[ev, FEATURES].to_dict(), list(arr["names"][i]), r.decision)
            sal = None
            if ig is not None:
                if is_ext:
                    x8 = model_input(e["X11"][i:i + 1], e["mask"][i:i + 1])
                    sq = scaler.transform(fe.iloc[i:i + 1]) if net_model == "fcn_sqi" else None
                    att = integrated_gradients(net, x8, sq, dev)[0]
                else:
                    att = ig[ev]
                sal = norm_sal(att)
            note = ""
            ann_rows = None
            if slot == "E4" and ann is not None:
                ann_rows = ann[ann["event"] == ev].to_dict("records")
                if ann_rows:
                    parts = []
                    for rr in ann_rows:
                        adj = str(rr.get("is_adjudication", "")).upper() == "TRUE"
                        parts.append(f"adjudicated {str(rr['decision']).upper()}" if adj
                                     else f"A{rr['annotator']} {str(rr['decision']).upper()}")
                    note = "annotators: " + " · ".join(parts)
            suffix = "" if rank == 0 else "bcdef"[rank - 1]
            stem = f"fig_examples_{slot}{suffix}"
            dataset = "PhysioNet/CinC 2015" if is_ext else "VTaC"
            render_card(slot, st, arr["mask"][i], list(arr["names"][i]), list(arr["units"][i]), r.decision, r.p,
                        r.y, reason, ev, dataset, sal, stem, extra_note=note)
            render_card(slot, st, arr["mask"][i], list(arr["names"][i]), list(arr["units"][i]), r.decision, r.p,
                        r.y, reason, ev, dataset, None, stem + "_clean", extra_note=note)
            meta = {"id": f"{slot}{suffix}", "story": STORY[slot], "record": str(v["record"][i]) if not is_ext else ev,
                    "event": ev, "dataset": dataset, "label": "true" if r.y else "false", "p_true": round(r.p, 4),
                    "decision": r.decision, "reason": reason, "alpha": alpha, "lambda": lam, "t_star": ts,
                    "model": model, "seed": seed, "annotators": ann_rows,
                    "card_png": f"results/figures/png/{stem}.png", "card_clean_png": f"results/figures/png/{stem}_clean.png",
                    "quick": a.quick}
            PL.save_json(meta, C.EXAMPLES / f"{slot}{suffix}.json")
            meta_all.append(meta)
            print(f"{slot}{suffix}: {ev} y={r.y} p={r.p:.3f} {r.decision} | {reason}", flush=True)

    out = {"examples": meta_all, "alpha": alpha, "lambda": lam, "t_star": ts, "model": model, "seed": seed,
           "warnings": warnings}
    if not a.quick:
        tdf = df[df.split == "test"]
        alt = 0.10 if alpha != 0.10 else 0.05
        for al, stem in ((alpha, "fig_per100_waffle"), (alt, f"fig_per100_waffle_a{round(alt * 100):02d}")):
            l2 = lam if al == alpha else operating_point_alpha(model, seed, al)[0]
            ev_ = evaluate_rule(tdf.p.values, tdf.y.values, l2, ts)
            w = waffle(ev_["per_cell"], al, stem=stem)
            out[f"per100_{al:.2f}"] = {"alpha": al, "lambda": l2, **w, "counts": ev_["per_cell"]}
        out["night"] = night_timeline(tdf[["y", "decision"]])
    PL.save_json(out, C.METRICS / ("examples_quick.json" if a.quick else "examples.json"))


def operating_point_alpha(model, seed, al):
    cert = pd.read_csv(C.METRICS / "certified.csv")
    c = cert[(cert.seed == seed) & (cert.alpha == al) & (cert.model == model)].iloc[0]
    return (None if not bool(c.certified) else float(c["lambda"]),)


if __name__ == "__main__":
    main()

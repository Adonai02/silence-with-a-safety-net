"""Score the vision-language model's verdicts (H4) against the labels and the certified model M2.

Writes results/metrics/vision_llm.json and fig_vision_llm. Reads only cached responses, except for the example-card
alarms that are not in the VTaC test set (E5 is a Challenge 2015 alarm): those few are queried here (and cached).
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import cohen_kappa_score, roc_curve

from . import config as C
from . import pipeline as PL
from . import vision_llm as V
from .certify import tiers
from .evaluate import bootstrap_ci, challenge_score, confusion, metrics_at, safe_auc
from .examples import save

NAMES = {"qwen3.6:35b-mlx": ("Qwen3.6 35B-A3B", "35B (3B active)")}   # Ollama tag -> (name, size)
NEAR_CONSTANT = 0.95   # share of replies with the same confidence above which the AUC is not a ranking measure
PRESPECIFIED = ("E1", "E2")   # plan/code/PLAN.md §11.5: the E6 quotes come from these cards
DEVIATION = ("Pre-registered (plan/README.md H4, plan/code/PLAN.md §11) with a Claude vision model, a 50-alarm pilot "
             "and a $20 cap; run instead with a local open model (Qwen3.6 35B-A3B, 4-bit nvfp4) by the user's choice: "
             "$0, no waveform leaves the laptop. The result speaks for this one configuration: zero-shot, one prompt, "
             "thinking off, temperature 0.")
VIS_COL = "#B9770E"
M2_COL = "#1F618D"   # figures.MCOL["fcn_sqi"]


def _p_true(r: dict | None) -> float:
    """Confidence oriented to P(real VT). Missing/invalid reply -> 0.5 (and the verdict defaults to 'sound')."""
    if not r or not r.get("valid"):
        return 0.5
    return float(r["confidence"]) if r["verdict"] == "true_vt" else 1.0 - float(r["confidence"])


def fcn_latency(n: int = 100) -> dict:
    """Wall time per alarm of the frozen pipeline: SQI features + network + calibration + tier (CPU, one at a time)."""
    import torch
    from . import demo as D, sqi
    from .preprocess import model_input
    from .train import calibrate
    S = D._setup()
    v = S["vtac"]
    idx = np.flatnonzero(v["split"] == "test")[:n + 5]
    net = S["net"].to("cpu").eval()
    tt = []
    for k, i in enumerate(idx):
        t0 = time.perf_counter()
        sqi.features(v["X10raw"][i], v["mask"][i])
        x8 = model_input(v["X11"][i:i + 1], v["mask"][i:i + 1])
        sq = S["scaler"].transform(S["fv"].iloc[i:i + 1])
        with torch.no_grad():
            lg = net(torch.from_numpy(x8), torch.from_numpy(sq))
        tiers(np.array([float(calibrate(float(lg), S["T"], S["bias"]))]), S["lam"], S["t_star"])
        if k >= 5:   # skip warm-up
            tt.append(time.perf_counter() - t0)
    return {"median_s": float(np.median(tt)), "p90_s": float(np.percentile(tt, 90)), "n": len(tt),
            "note": "unoptimized Python on the laptop CPU; includes the 53 signal-quality features"}


def _card_quotes(ex: dict, R: dict, digest: str) -> list[dict]:
    """Vision replies for the example-card alarms (E6). Queries the few that are not in the VTaC test run."""
    cinc = np.load(C.PROC / "cinc15_vt.npz")
    out = []
    for e in ex["examples"]:
        ev = e.get("event")
        if not ev or not re.fullmatch(r"E\d", e["id"]):   # primary cards only, not the b/c backups
            continue
        r = R.get(ev) or V.cached(ev, digest)
        if r is None and ev in set(cinc["event"].astype(str)):
            i = int(np.flatnonzero(cinc["event"] == ev)[0])
            png = V.STRIPS / f"{ev}.png"
            V.render_strip(cinc["X10raw"][i], cinc["mask"][i], cinc["names"][i], cinc["units"][i], png)
            r = {"event": ev, "model": V.MODEL, "model_digest": digest, "prompt_sha": V.PROMPT_SHA,
                 "render_version": V.RENDER_VERSION, "png_sha256": hashlib.sha256(png.read_bytes()).hexdigest(),
                 **V.ask(png)}
            (V.RESP / f"{ev}.json").write_text(json.dumps(r, indent=2))
        if r is None:
            continue
        src = V.STRIPS / f"{ev}.png"
        if src.exists():   # the image the vision AI saw, kept with the figures (strips/ itself is not in git)
            shutil.copyfile(src, C.FIG_PNG / f"fig_vision_strip_{e['id']}.png")
        out.append({"id": e["id"], "prespecified_e6": e["id"] in PRESPECIFIED, "story": e.get("story"),
                    "event": ev, "dataset": e.get("dataset"),
                    "label": e.get("label"), "model_decision": e.get("decision"), "model_p_true": e.get("p_true"),
                    "model_reason": e.get("reason"), "vision_verdict": r.get("verdict"),
                    "vision_confidence": r.get("confidence"), "vision_evidence": r.get("evidence"),
                    "strip_png": f"results/figures/png/fig_vision_strip_{e['id']}.png"})
    return out


def figure(s: dict | None = None) -> None:
    """Redraw fig_vision_llm from the cached replies and a saved vision_llm.json (default: the frozen summary's),
    without re-measuring latency or rewriting any number."""
    if s is None:
        s = (PL.load_json(C.RESULTS / "summary.json").get("models") or {}).get("vision_llm") \
            or PL.load_json(C.METRICS / "vision_llm.json")
    d = np.load(C.PROC / "vtac.npz")
    te = d["split"] == "test"
    ev, y = d["event"][te].astype(str), d["y"][te].astype(int)
    R = {e: r for e, r in V.load_responses(ev).items()
         if r.get("model_digest") == s["model_digest"] and r.get("prompt_sha") == s["prompt_sha"]}
    p = np.array([_p_true(R.get(e)) for e in ev])
    keep = np.array([not (e in R and R[e].get("valid") and R[e]["verdict"] == "false_alarm") for e in ev])
    g = PL.seed_frame(s["m2"]["model"], s["m2"]["seed"])
    pm = g[g.split == "test"].set_index("event").loc[ev].p.values
    fig_vision_llm(y, p, keep, pm, pm >= s["m2"]["t_star"], s)


def score(allow_partial: bool = False) -> dict:
    d = np.load(C.PROC / "vtac.npz")
    te = d["split"] == "test"
    ev, y = d["event"][te].astype(str), d["y"][te].astype(int)
    meta = json.loads((C.VISION / "meta.json").read_text())
    digest = meta["model_digest"]
    R = {e: r for e, r in V.load_responses(ev).items()
         if r.get("model_digest") == digest and r.get("prompt_sha") == V.PROMPT_SHA}
    n_missing = int(sum(e not in R for e in ev))
    if n_missing:
        msg = f"{n_missing} of {len(ev)} test alarms have no vision reply (scored as 'sound', p=0.5)"
        if not allow_partial:
            raise SystemExit(f"vision score: {msg}. Finish `10_vision_llm.py run` first, or pass --allow-partial "
                             "(never for a frozen version).")
        print("WARNING:", msg)
    n_invalid = int(sum(1 for e in ev if e in R and not R[e].get("valid")))
    p = np.array([_p_true(R.get(e)) for e in ev])
    keep = np.array([not (e in R and R[e].get("valid") and R[e]["verdict"] == "false_alarm") for e in ev])
    tp, tn, fp, fn = confusion(y, keep)
    auc_pt, auc_lo, auc_hi = bootstrap_ci(y, p, safe_auc)
    conf = np.array([R[e]["confidence"] for e in ev if e in R and R[e].get("valid")])
    vals, cnts = np.unique(np.round(conf, 3), return_counts=True)
    order = np.argsort(-cnts)

    # the certified model M2, representative seed: same alarms, same order
    ex = PL.load_json(C.METRICS / "examples.json")
    g = PL.seed_frame(ex["model"], ex["seed"])
    g = g[g.split == "test"].set_index("event").loc[ev]
    pm = g.p.values
    m2 = metrics_at(y, pm, ex["t_star"])
    keep_m2 = pm >= ex["t_star"]
    tier = tiers(pm, ex["lambda"], ex["t_star"])
    cross = {}
    for t in ("QUIET", "DEFER", "SOUND"):
        for lab, yy in (("false", 0), ("true", 1)):
            sel = (tier == t) & (y == yy)
            cross[f"{t}_{lab}"] = {"n": int(sel.sum()), "vision_says_true_vt": int((keep & sel).sum())}
    wall = np.array([R[e]["wall_s"] for e in ev if e in R])
    lat_fcn = fcn_latency()
    # provenance of the images actually sent (strips/ is not in git; a re-render must reproduce these hashes)
    manifest = {e: hashlib.sha256((V.STRIPS / f"{e}.png").read_bytes()).hexdigest()
                for e in ev if (V.STRIPS / f"{e}.png").exists()}
    (C.VISION / "strips_sha256.json").write_text(json.dumps(
        {"render_version": V.RENDER_VERSION, "sha256": manifest}, indent=1, sort_keys=True))
    n_conf = int(len(vals))
    mode, mode_share = float(vals[order[0]]), float(cnts[order[0]] / cnts.sum())
    bal_acc = (tp / (tp + fn) + tn / (tn + fp)) / 2
    auc_note = None
    if mode_share >= NEAR_CONSTANT:
        others = ", ".join(f"{vals[i]:g} ×{cnts[i]}" for i in order[1:]) or "none"
        auc_note = (f"{cnts[order[0]]} of {cnts.sum()} replies ({100 * mode_share:.0f}%) state confidence {mode:g} "
                    f"(others: {others}), so p(real VT) is essentially two-valued and this AUC ({auc_pt:.3f}) is close "
                    f"to (TPR+TNR)/2 = {bal_acc:.3f}, the balanced accuracy at the verdict. It is not a ranking measure "
                    "comparable to M2's AUC; compare the Challenge Score at the verdict instead.")

    out = {
        "model": meta["model"], "model_name": NAMES.get(meta["model"], (meta["model"], None))[0],
        "n_params_text": NAMES.get(meta["model"], (None, None))[1], "model_digest": digest, "runtime": meta["runtime"], "prompt_sha": V.PROMPT_SHA,
        "think": meta.get("think"), "options": meta.get("options"), "image": meta.get("image"),
        "zero_shot": True, "n_events": int(len(ev)), "n_missing": n_missing, "n_invalid": n_invalid,
        "auc": float(auc_pt), "auc_ci": [float(auc_lo), float(auc_hi)], "auc_note": auc_note,
        "balanced_accuracy": float(bal_acc),
        "score": float(challenge_score(y, keep)),
        "tpr": tp / (tp + fn), "tnr": tn / (tn + fp), "ppv": tp / (tp + fp) if tp + fp else None,
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "n_said_true_vt": int(keep.sum()),
        "confidence_values": {f"{vals[i]:g}": int(cnts[i]) for i in order[:8]},
        "confidence_mode": mode, "confidence_mode_share": mode_share,
        "n_distinct_confidence": n_conf,
        "kappa": float(cohen_kappa_score(keep.astype(int), keep_m2.astype(int))),
        "agreement": float(np.mean(keep == keep_m2)),
        "m2": {"model": ex["model"], "seed": ex["seed"], "t_star": ex["t_star"], "auc": m2["auc"],
               "score": m2["score"], "tpr": m2["tpr"], "tnr": m2["tnr"]},
        "vs_tiers": cross,
        "latency": {"vision_median_s": float(np.median(wall)), "vision_p90_s": float(np.percentile(wall, 90)),
                    "vision_total_h": float(wall.sum() / 3600), "fcn_sqi": lat_fcn,
                    "note": "vision: wall time of the local Ollama call on the GPU (MLX), strip rendering excluded; "
                            "M2: CPU, signal-quality features + network + calibration + tier"},
        "deviation": DEVIATION,
        "cost_usd": 0.0,
        "cost_note": "open weights run locally (Ollama on the project laptop); no API cost",
    }
    out["quotes"] = _card_quotes(ex, R, digest)
    PL.save_json(out, C.METRICS / "vision_llm.json")
    fig_vision_llm(y, p, keep, pm, keep_m2, out)
    return out


def fig_vision_llm(y, p, keep, pm, keep_m2, s: dict) -> None:
    from .figures import WIDE  # noqa: F401  (also applies the shared rcParams)
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.6), gridspec_kw={"width_ratios": [1.0, 1.05, 0.9]})
    # (a) ROC
    ax = axs[0]
    single = s["confidence_mode_share"] >= NEAR_CONSTANT   # ~two-level score: its "ROC" is one kink; show the point
    for lab, pp, kk, col in ((f"M2, seed {s['m2']['seed']}", pm, keep_m2, M2_COL), ("Vision AI", p, keep, VIS_COL)):
        tp, tn, fp, fn = confusion(y, kk)
        if lab == "Vision AI" and single:
            ax.plot(fp / (fp + tn), tp / (tp + fn), "D", color=col, ms=5, label=f"Vision AI verdict\n({100 * s['confidence_mode_share']:.0f}% say conf.\n{s['confidence_mode']:g}: no curve)")
            continue
        fpr, tpr, _ = roc_curve(y, pp)
        ax.plot(fpr, tpr, color=col, lw=1.2, label=f"{lab}\n(AUC {safe_auc(y, pp):.3f})")
        ax.plot(fp / (fp + tn), tp / (tp + fn), "o", color=col, ms=4)
    ax.plot([0, 1], [0, 1], ":", color="0.6", lw=0.8)
    ax.set_xlabel("false alarms kept (1 − TNR)")
    ax.set_ylabel("real VTs kept (TPR)")
    ax.set_title(f"a  ROC, {len(y)} test alarms", loc="left")
    ax.legend(loc="lower right", frameon=True, framealpha=1.0, edgecolor="0.75", fancybox=False, fontsize=7.5,
              handlelength=1.2, borderaxespad=0.3)
    # (b) what each one does at its decision
    ax = axs[1]
    m2 = s["m2"]
    groups = ("real VTs\nthat sound", "false alarms\nnot sounded")
    xs = np.array([0.0, 1.35])
    for j, (lab, vals, col) in enumerate(((f"M2, seed {m2['seed']}", (m2["tpr"], m2["tnr"]), M2_COL),
                                          ("Vision AI", (s["tpr"], s["tnr"]), VIS_COL))):
        b = ax.bar(xs + (j - 0.5) * 0.46, [100 * v for v in vals], 0.44, color=col, label=lab)
        for r, v in zip(b, vals):
            ax.text(r.get_x() + r.get_width() / 2, 100 * v + 1.5, f"{100 * v:.0f}%", ha="center", fontsize=8)
    ax.set_xticks(xs, groups, fontsize=8.5)
    ax.set_ylim(0, 132)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("%")
    lat = s["latency"]
    ax.set_title(f"b  Challenge Score {m2['score']:.1f} vs {s['score']:.1f}", loc="left")
    ax.text(0.5, -0.36, f"time per alarm: {1000 * lat['fcn_sqi']['median_s']:.0f} ms (M2, CPU) vs "
            f"{lat['vision_median_s']:.0f} s (vision, GPU)",
            transform=ax.transAxes, ha="center", fontsize=8, color="0.35")
    ax.legend(loc="upper center", frameon=False, fontsize=8, ncol=2, bbox_to_anchor=(0.5, 1.03), handlelength=1.0, columnspacing=0.8)
    # (c) agreement
    ax = axs[2]
    M = np.array([[np.sum(keep_m2 & keep), np.sum(keep_m2 & ~keep)],
                  [np.sum(~keep_m2 & keep), np.sum(~keep_m2 & ~keep)]])
    ax.imshow(M, cmap="Greys", vmin=0, vmax=M.max() * 1.6)
    for (i, j), v in np.ndenumerate(M):
        ax.text(j, i, str(v), ha="center", va="center", fontsize=9, color="k")
    ax.set_xticks([0, 1], ["says\nreal VT", "says\nfalse"])
    ax.set_yticks([0, 1], ["M2 sounds\n(p ≥ t*)", "M2 does\nnot sound"])
    ax.set_xlabel("Vision AI")
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(f"c  agreement {100 * s['agreement']:.0f}%, κ {s['kappa']:.2f}", loc="left")
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig_vision_llm")

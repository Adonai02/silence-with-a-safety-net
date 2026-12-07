"""All non-example figures (README §6.3). PDF for the report, 300-dpi PNG for slides."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from . import config as C
from . import pipeline as PL
from .examples import save

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
                     "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
                     "xtick.labelsize": 9, "ytick.labelsize": 9, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})
SINGLE = (3.2, 2.6)   # tight bbox lands at <= ~3.35 in (ACM single column 3.33 in)
WIDE = (7.0, 2.8)
LABEL = {"gbm_sqi": "B1 LightGBM-SQI", "fcn": "M1 FCN", "fcn_sqi": "M2 FCN+SQI"}
MCOL = {"gbm_sqi": "#7D3C98", "fcn": "#117A65", "fcn_sqi": "#1F618D"}
ALPHA_COL = {0.10: "#5DADE2", 0.05: "#2E86C1", 0.02: "#1B4F72", 0.01: "#0B2537"}


def fig_roc(model_best: str, rep_seed: int):
    fig, ax = plt.subplots(figsize=SINGLE)
    for m in PL.available_models():
        s = rep_seed if m == model_best else PL.representative_seed(m)
        g = PL.seed_frame(m, s)
        gt = g[g.split == "test"]
        fpr, tpr, _ = roc_curve(gt.y, gt.p)
        auc = PL.seed_test_metrics(m)
        ax.plot(fpr, tpr, color=MCOL[m], lw=1.2,
                label=f"{LABEL[m]} (AUC {auc.auc.mean():.3f}±{auc.auc.std(ddof=1):.3f})")
        ts = PL.t_star(m, s)
        tp = ((gt.p >= ts) & (gt.y == 1)).sum() / (gt.y == 1).sum()
        fp = ((gt.p >= ts) & (gt.y == 0)).sum() / (gt.y == 0).sum()
        ax.plot(fp, tp, "o", color=MCOL[m], ms=4)
    ax.plot([0, 1], [0, 1], ":", color="0.6", lw=0.8)
    ax.plot([1], [1], "s", color=C.COL_SOUND, ms=4, label="B0 monitor as-is")
    ax.set_xlabel("false alarms kept (1 − TNR)")
    ax.set_ylabel("true alarms kept (TPR)")
    ax.set_title("ROC, VTaC test set (dot = operating point t*)", loc="left")
    ax.legend(loc="lower right", frameon=False, bbox_to_anchor=(1.0, 0.08))
    ax.text(0.98, 0.02, "published FCN: AUC 0.949 (VTaC Table 4)", transform=ax.transAxes, fontsize=8.5,
            color="0.4", ha="right")
    save(fig, "fig_roc")


def fig_tradeoff(model_best: str, rep_seed: int, cert: pd.DataFrame):
    """x: % true alarms silenced, y: % false alarms quieted. Curve over lambda + certified points + Sentry."""
    fig, ax = plt.subplots(figsize=SINGLE)
    g = PL.seed_frame(model_best, rep_seed)
    gt = g[g.split == "test"]
    lams = np.quantile(gt.p, np.linspace(0, 0.95, 200))
    x = [((gt.p <= l) & (gt.y == 1)).sum() / (gt.y == 1).sum() * 100 for l in lams]
    y = [((gt.p <= l) & (gt.y == 0)).sum() / (gt.y == 0).sum() * 100 for l in lams]
    ax.plot(x, y, color=MCOL[model_best], lw=1.2, label=f"{LABEL[model_best]} (test, all thresholds)")
    for a in C.ALPHAS:
        c = cert[(cert.alpha == a) & cert.certified]
        if len(c):
            ax.scatter(c.true_silenced * 100, c.fa_suppressed * 100, s=14, color=ALPHA_COL[a], zorder=3,
                       label=f"certified α={a:.2f} ({len(c)}/{cert.seed.nunique()} seeds)", edgecolor="white", lw=0.4)
    ax.scatter([1.5], [74.8], marker="*", s=60, color=C.COL_PUBLISHED, edgecolor="0.3", lw=0.5, zorder=4,
               label="Sentry α=0.05 (preprint)")
    ax.set_xlim(0, max(20, np.nanmax(x[:150]) if len(x) else 20))
    ax.set_ylim(0, 100)
    ax.set_xlabel("% of real VT alarms quieted")
    ax.set_ylabel("% of false alarms quieted")
    ax.set_title("Quieting false alarms vs. missing real VTs", loc="left")
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    save(fig, "fig_tradeoff")


def fig_certify_alpha(cert: pd.DataFrame):
    fig, ax = plt.subplots(figsize=SINGLE)
    seeds = sorted(cert.seed.unique())
    for j, a in enumerate(C.ALPHAS):
        d = cert[cert.alpha == a].set_index("seed")
        for k, s in enumerate(seeds):
            xx = j + (k - (len(seeds) - 1) / 2) * 0.13
            r = d.loc[s]
            if bool(r.certified):
                ax.bar(xx, r.fa_suppressed * 100, width=0.12, color=ALPHA_COL[a])
            else:
                ax.text(xx, 2, "×", ha="center", va="bottom", color=C.COL_SOUND, fontsize=9, fontweight="bold")
        c = d[d.certified]
        lab = f"{len(c)}/{len(seeds)}"
        top = (c.fa_suppressed.max() * 100 + 4) if len(c) else 12
        ax.text(j, top, lab, ha="center", fontsize=8)
    ax.axhline(74.8, color="0.5", ls="--", lw=0.8)
    ax.text(2.5, 76.5, "Sentry α=0.05 (preprint)", fontsize=8, color="0.4", ha="center", va="bottom")
    ax.set_xticks(range(len(C.ALPHAS)))
    ax.set_xticklabels([f"α={a:.2f}" for a in C.ALPHAS])
    ax.set_ylabel("% of false alarms quieted (test)")
    ax.set_ylim(0, 100)
    ax.set_title("How strict can the promise be?", loc="left", pad=13)
    ax.text(0.0, 1.01, "bars = seeds · × = not certified", transform=ax.transAxes,
            fontsize=8.5, color="0.4", va="bottom")
    save(fig, "fig_certify_alpha")


def fig_samplesize(ss: pd.DataFrame):
    fig, ax = plt.subplots(figsize=SINGLE)
    for a, d in ss.groupby("alpha"):
        ax.plot(d.n, d.p_certified, "o-", color=ALPHA_COL.get(round(a, 2), "k"), ms=3, lw=1.1, label=f"α = {a:.2f}")
    ax.axhline(0.8, color="0.6", ls=":", lw=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("calibration alarms available")
    ax.set_ylabel("P(promise can be certified)")
    ax.set_ylim(-0.02, 1.02)
    ax.set_title("How many alarms do you need to promise α?", loc="left")
    ax.legend(frameon=False, loc="lower right")
    save(fig, "fig_samplesize")


def fig_validity(validity: dict):
    fig, ax = plt.subplots(figsize=SINGLE)
    for k in ("0.10", "0.05"):
        if k not in validity:
            continue
        r = np.array([x for x in validity[k]["risks"] if x is not None and np.isfinite(x)])
        a = float(k)
        ax.hist(r * 100, bins=25, alpha=0.6, color=ALPHA_COL[round(a, 2)],
                label=f"α={a:.2f}: violated in {round(validity[k]['violation_rate'] * validity[k]['n_splits'])} of "
                      f"{validity[k]['n_splits']} re-splits\n({validity[k]['n_certified']} certified)")
        ax.axvline(a * 100, color=ALPHA_COL[round(a, 2)], ls="--", lw=1)
    ax.set_xlabel("% of quieted alarms that were real VTs (held-out half)")
    ax.set_ylabel("re-splits")
    ax.set_title("Does the promise hold on fresh data?", loc="left")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.6)          # headroom so the legend never covers bars or the y axis
    leg = ax.legend(frameon=True, fontsize=8, loc="upper right", facecolor="white", edgecolor="none", framealpha=1)
    leg.set_zorder(5)                                # mask the dashed alpha lines behind the legend text
    save(fig, "fig_validity")


def fig_external(ext: pd.DataFrame, cert: pd.DataFrame, model_best: str, rep_seed: int, alpha: float):
    fig, axes = plt.subplots(1, 2, figsize=WIDE)
    vt = PL.seed_test_metrics(model_best).set_index("seed")
    e = ext[(ext.alpha == alpha)].set_index("seed")
    names = ["VTaC test\n(same hospitals)", "Challenge 2015\n(new source)"]
    ax = axes[0]
    ax.errorbar([0], [vt.auc.mean()], yerr=[[vt.auc.std(ddof=1)], [vt.auc.std(ddof=1)]], fmt="o", color=C.COL_QUIET, capsize=3)
    r = e.loc[rep_seed]
    ax.errorbar([1], [r.auc], yerr=[[r.auc - r.auc_lo], [r.auc_hi - r.auc]], fmt="o", color=C.COL_SOUND, capsize=3)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(names)
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylabel("AUC")
    ax.set_title("Accuracy at a new site", loc="left")
    ax = axes[1]
    c = cert[(cert.alpha == alpha) & (cert.seed == rep_seed)].iloc[0]
    pts = [(c.realized_risk, c.risk_lo, c.risk_hi, C.COL_QUIET), (r.realized_risk, r.risk_lo, r.risk_hi, C.COL_SOUND)]
    for j, (pt, lo, hi, col) in enumerate(pts):
        if pt is None or not np.isfinite(pt):
            ax.text(j, alpha * 50, "nothing\nquieted", ha="center", fontsize=8)
            continue
        ax.errorbar([j], [pt * 100], yerr=[[(pt - lo) * 100], [(hi - pt) * 100]], fmt="o", color=col, capsize=3)
    ax.axhline(alpha * 100, color="0.3", ls="--", lw=1)
    ax.text(-0.45, alpha * 100, f"promise: ≤ {alpha * 100:.0f}%", ha="left", va="bottom", fontsize=8)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(names)
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylabel("real VTs among quieted (%)")
    ax.set_title(f"Did the promise travel? (α = {alpha:.2f})", loc="left")
    fig.subplots_adjust(left=0.09, right=0.98, top=0.88, bottom=0.33, wspace=0.35)
    fig.text(0.01, 0.01, f"Left: VTaC mean ± SD over {len(vt)} seeds; Challenge seed {rep_seed}, 95% bootstrap CI.\n"
             f"Right: seed {rep_seed}, threshold λ frozen from VTaC validation, 95% Clopper–Pearson interval.",
             fontsize=8, color="0.4", ha="left", va="bottom")
    save(fig, "fig_external")


def fig_channel_attribution(exp: dict):
    if exp.get("channel_share_quieted_false") is None or exp.get("channel_share_sounded_true") is None:
        return
    fig, ax = plt.subplots(figsize=SINGLE)
    labels = ["ECG\nlead 1", "ECG\nlead 2", "ABP\n(arterial)", "PPG\n(pleth)"]
    x = np.arange(4)
    ax.bar(x - 0.18, np.array(exp["channel_share_quieted_false"]) * 100, 0.36, color=C.COL_QUIET,
           label=f"quieted false alarms (n={exp['n_quieted_false']})")
    ax.bar(x + 0.18, np.array(exp["channel_share_sounded_true"]) * 100, 0.36, color=C.COL_SOUND,
           label=f"sounded real VTs (n={exp['n_sounded_true']})")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("% of attribution (Integrated Gradients)")
    ax.set_title("Where does the model look?", loc="left")
    ax.legend(frameon=False)
    save(fig, "fig_channel_attribution")

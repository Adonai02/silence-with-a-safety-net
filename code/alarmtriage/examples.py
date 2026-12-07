"""The storytelling engine: select E1-E5, render example cards, per-100 waffle chart, night timeline.

Bed numbers are illustrative labels for de-identified alarm events.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch, Rectangle

from . import config as C

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
                     "pdf.fonttype": 42, "ps.fonttype": 42})

STORY = {"E1": "3 a.m., Bed 7", "E2": "Bed 9", "E3": "Bed 4, the gray zone", "E4": "Bed 12, the one that got away",
         "E5": "A new hospital"}
ROW_LABEL = ("ECG", "ECG", "ABP", "PPG")
ROW_COL = (C.COL_ECG, C.COL_ECG, C.COL_ABP, C.COL_PPG)
SAL_CMAP = LinearSegmentedColormap.from_list("sal", [(1, 0.55, 0, 0.0), (1, 0.55, 0, 0.75)])


def save(fig, stem: str):
    fig.savefig(C.FIG_PDF / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(C.FIG_PNG / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- selection
def _robust_amp(x: np.ndarray) -> float:
    """Median over 1-s blocks of the peak-to-trough range: one artifact spike cannot inflate it."""
    n = len(x) // C.FS
    if n < 3:
        return float("nan")
    b = x[: n * C.FS].reshape(n, C.FS)
    ok = np.isfinite(b).mean(axis=1) > 0.8
    if ok.sum() < 3:
        return float("nan")
    return float(np.median(np.nanmax(b[ok], axis=1) - np.nanmin(b[ok], axis=1)))


def _sec(a: float, b: float) -> slice:
    return slice(C.STORY_PRE + int(a * C.FS), C.STORY_PRE + int(b * C.FS))


def post_onset_drop(story_row: np.ndarray, mask: np.ndarray) -> float:
    """Pulse amplitude in [0, +6 s] / baseline in [-20, -10 s) (before any pre-alarm VT run), minimum over the
    recorded pulse channels (ABP, PPG). <1 = pulse collapsing after the alarm. NaN if unavailable."""
    out = []
    for c in (2, 3):
        if mask[c] == 0:
            continue
        base, post = _robust_amp(story_row[c][_sec(-20, -10)]), _robust_amp(story_row[c][_sec(0, 6)])
        if np.isfinite(base) and base > 0 and np.isfinite(post):
            out.append(post / base)
    return float(min(out)) if out else float("nan")


def ecg_burst(story_row: np.ndarray, mask: np.ndarray) -> float:
    """Visible ECG noise burst inside the model window [-10, 0 s): max over ECG leads of
    (largest 1-s peak-to-trough range / median 1-s range). ~1 for a regular rhythm; >= 4 is a clear burst."""
    best = float("nan")
    for c in (0, 1):
        if mask[c] == 0:
            continue
        x = story_row[c][_sec(-10, 0)]
        if np.isfinite(x).mean() < 0.8:
            continue
        b = np.nan_to_num(x).reshape(10, C.FS)
        ptp = b.max(1) - b.min(1)
        r = float(ptp.max() / max(np.median(ptp), 1e-9))
        best = r if not np.isfinite(best) else max(best, r)
    return best


def select(df: pd.DataFrame, lam: float | None, t_star: float, n_backup: int = 2) -> dict[str, list[str]]:
    """df columns: event, split, y, p, decision, pulse_present, steady_chaotic, pulse_trend, post_drop,
    and (optional) pulse_cv, ecg_burst. Deterministic; README §1 story criteria, plan §10.1 tie-breaks."""
    te = df[df.split == "test"]
    ex = df[df.split == "external"]
    out: dict[str, list[str]] = {}

    def take(d, key, asc, k=n_backup + 1):
        return d.sort_values(key, ascending=asc).event.head(k).tolist()

    # E1 "Bed 7": false alarm, QUIET, pulse present, poor ECG quality while the pulse stays steady.
    # Tier 0: a visible ECG burst in the model window (4 <= burst <= 30; above 30 one spike squashes the plot)
    # with a steady pulse; tier 1: steady pulse + chaotic-ECG flag; tier 2: any. Lowest p(true) within a tier.
    base = te[(te.y == 0) & (te.decision == "QUIET") & te.pulse_present].copy()
    cv = base.get("pulse_cv", pd.Series(np.nan, index=base.index))
    burst = base.get("ecg_burst", pd.Series(np.nan, index=base.index))
    steady = cv < 0.1
    base["tier"] = np.where(steady & (burst >= 4) & (burst <= 30), 0,
                            np.where(steady & (base.steady_chaotic == 1), 1, 2))
    out["E1"] = base.sort_values(["tier", "p"], ascending=[True, True]).event.head(n_backup + 1).tolist()
    # E2 "Bed 9": real VT whose pulse visibly collapses after the alarm. Tier 0: post_drop < 0.5, tier 1: < 0.7,
    # tier 2: pre-alarm falling pulse (pulse_trend < 0.7), tier 3: any sounded true alarm with a pulse; p desc.
    base = te[(te.y == 1) & (te.decision == "SOUND") & te.pulse_present].copy()
    base["tier"] = np.where(base.post_drop < 0.5, 0, np.where(base.post_drop < 0.7, 1,
                            np.where(base.pulse_trend < 0.7, 2, 3)))
    out["E2"] = base.sort_values(["tier", "p"], ascending=[True, False]).event.head(n_backup + 1).tolist()
    d3 = te[te.decision == "DEFER"].copy()
    lo = lam if lam is not None else 0.0
    d3["dist"] = (d3.p - (lo + t_star) / 2).abs()
    out["E3"] = take(d3, "dist", True)
    out["E4"] = take(te[te.y == 1], "p", True)
    wrong = ex[((ex.y == 1) & (ex.decision != "SOUND")) | ((ex.y == 0) & (ex.decision == "SOUND"))].copy()
    wrong["conf_wrong"] = np.where(wrong.y == 1, 1 - wrong.p, wrong.p)
    out["E5"] = take(wrong, "conf_wrong", False)
    return out


def slot_ok(slot: str, r) -> bool:
    """Does candidate row r still satisfy the slot's base rule (used to validate human picks)?"""
    test = r["split"] == "test"
    return {"E1": test and r["y"] == 0 and r["decision"] == "QUIET" and bool(r["pulse_present"]),
            "E2": test and r["y"] == 1 and r["decision"] == "SOUND" and bool(r["pulse_present"]),
            "E3": test and r["decision"] == "DEFER",
            "E4": test and r["y"] == 1,
            "E5": r["split"] == "external" and ((r["y"] == 1) != (r["decision"] == "SOUND"))}[slot]


def apply_picks(sel: dict, df: pd.DataFrame, picks: dict, n_backup: int = 2) -> list[str]:
    """Move human-eyeballed picks to the front of their slot if they still qualify. Returns warnings."""
    warn = []
    for slot, ev in (picks or {}).items():
        if not ev or slot not in sel:
            continue
        row = df[df.event == ev]
        if len(row) and slot_ok(slot, row.iloc[0]):
            sel[slot] = [ev] + [x for x in sel[slot] if x != ev][:n_backup]
        else:
            got = row.iloc[0]["decision"] if len(row) else "not found"
            warn.append(f"pick {ev} for {slot} no longer qualifies (decision {got}); using the rule's choice")
    return warn


# ---------------------------------------------------------------- example card
def render_card(eid: str, story: np.ndarray, mask: np.ndarray, names, units, decision: str, p: float, y: int,
                reason: str, event: str, dataset: str, saliency: np.ndarray | None, stem: str,
                extra_note: str = "") -> None:
    """story: (4, 7500) physical units, -20 s..+10 s (NaN where absent). saliency: (2500,) or (4,2500) in [0,1]."""
    t = np.arange(-C.STORY_PRE, C.STORY_POST) / C.FS
    has_post = np.isfinite(story[:, C.STORY_PRE:]).any()
    tmax = 10 if has_post else 0
    fig, axes = plt.subplots(4, 1, figsize=(10, 6), sharex=True, gridspec_kw={"hspace": 0.12})
    tw = np.arange(-C.WIN, 0) / C.FS
    for c, ax in enumerate(axes):
        ax.axvspan(-10, 0, color="0.92", zorder=0, lw=0)
        nm = names[c] if names[c] else ROW_LABEL[c]
        un = units[c] if units[c] else ""
        if mask[c] == 0 or not np.isfinite(story[c]).any():
            ax.text(-5, 0.5, f"{ROW_LABEL[c]}: not recorded", transform=ax.get_xaxis_transform(), ha="center", va="center",
                    color="0.5", fontsize=10, style="italic")
            ax.set_yticks([])
        else:
            s = story[c]
            lo, hi = np.nanpercentile(s, 0.5), np.nanpercentile(s, 99.5)
            pad = 0.15 * (hi - lo + 1e-6)
            if saliency is not None:
                sal = saliency[c] if saliency.ndim == 2 else saliency
                ax.imshow(sal[None, :], extent=[-10, 0, lo - pad, hi + pad], aspect="auto", cmap=SAL_CMAP,
                          vmin=0, vmax=1, zorder=1, interpolation="bilinear")
            ax.plot(t, s, color=ROW_COL[c], lw=0.6, zorder=2)
            ax.set_ylim(lo - pad, hi + pad)
            ax.tick_params(labelsize=8)
        ax.set_ylabel(f"{nm}\n[{un}]" if un else nm, fontsize=9, rotation=0, ha="right", va="center", labelpad=10)
        ax.axvline(0, color=C.COL_SOUND, lw=1.6, zorder=3)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].text(0, 1.13, "monitor alarm: VT", transform=axes[0].get_xaxis_transform(), color=C.COL_SOUND,
                 fontsize=9, ha="center" if has_post else "right", va="bottom", fontweight="bold")
    axes[0].text(-5, 1.02, "what the model sees (10 s)", transform=axes[0].get_xaxis_transform(), color="0.35",
                 fontsize=9, ha="center", va="bottom")
    if has_post:
        axes[0].text(5, 1.02, "what happened next (not used by the model)", transform=axes[0].get_xaxis_transform(),
                     color="0.45", fontsize=8, ha="center", va="bottom", style="italic")
    axes[-1].set_xlim(-20, tmax)
    axes[-1].set_xlabel("seconds from the monitor's VT alarm", fontsize=9)
    title = STORY.get(eid[:2], eid)
    fig.suptitle(title, x=0.125, y=0.99, ha="left", fontsize=15, fontweight="bold")
    fig.text(0.125, 0.935, f"illustrative label; de-identified {dataset} event {event}" + (f" · {extra_note}" if extra_note else ""),
             fontsize=8, color="0.4", ha="left")
    p_txt = "< 0.01" if p < 0.005 else ("> 0.99" if p > 0.995 else f"= {p:.2f}")
    badge = f"{decision} · p(real VT) {p_txt} · Expert label: {'TRUE VT' if y == 1 else 'FALSE'}"
    fig.text(0.9, 0.975, badge, ha="right", va="top", fontsize=10, color="white", fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.4", fc=C.DECISION_COLORS[decision], ec="none"))
    fig.text(0.125, 0.015, reason, ha="left", va="bottom", fontsize=10, style="italic", color="0.15")
    fig.subplots_adjust(top=0.9, bottom=0.12, left=0.125, right=0.9)
    save(fig, stem)


# ---------------------------------------------------------------- waffle
CELLS = ("true_sound", "true_defer", "true_quiet", "false_sound", "false_defer", "false_quiet")


def per100(counts: dict[str, float]) -> dict[str, int]:
    """Scale counts to 100 icons (largest remainder). Conservative: a nonzero true_quiet or true_defer (a real VT
    that does not sound) always gets >= 1 icon, taken from the non-true cell with the largest rounding surplus
    (icons - exact), so the other cells stay as close to their exact values as possible."""
    tot = sum(counts.values())
    exact = {k: 100 * counts.get(k, 0) / tot for k in CELLS}
    fl = {k: int(np.floor(v)) for k, v in exact.items()}
    rem = 100 - sum(fl.values())
    for k in sorted(CELLS, key=lambda k: exact[k] - fl[k], reverse=True)[:rem]:
        fl[k] += 1
    for k in ("true_quiet", "true_defer"):
        if counts.get(k, 0) > 0 and fl[k] == 0:
            donor = max((c for c in CELLS if c not in ("true_quiet", "true_defer") and fl[c] > 1),
                        key=lambda c: fl[c] - exact[c])
            fl[donor] -= 1
            fl[k] = 1
    return fl


def _draw_waffle(ax, icons: dict[str, int], title: str, subtitle: str):
    order = ["true_sound", "true_defer", "true_quiet", "false_quiet", "false_defer", "false_sound"]
    seq = [k for k in order for _ in range(icons.get(k, 0))]
    for i, k in enumerate(seq):
        r, c = divmod(i, 10)
        x, y = c, 9 - r
        dec = k.split("_")[1].upper()
        is_true = k.startswith("true")
        lw = 3.0 if k in ("true_quiet", "true_defer") else 0.0
        ax.add_patch(FancyBboxPatch((x + 0.08, y + 0.08), 0.84, 0.84, boxstyle="round,pad=0,rounding_size=0.15",
                                    fc=C.DECISION_COLORS[dec], ec=C.COL_TRUE if lw else "none", lw=lw))
        if is_true:
            ax.plot(x + 0.5, y + 0.5, "o", ms=6, mfc="white", mec=C.COL_TRUE, mew=1.5)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=12, fontweight="bold", loc="left")
    import textwrap
    ax.text(0, -0.4, textwrap.fill(subtitle, 62), fontsize=8.5, va="top", color="0.25", transform=ax.transData)


def waffle(counts: dict[str, int], alpha: float, sentry: bool = True, stem: str = "fig_per100_waffle") -> dict:
    icons = per100(counts)
    tot = sum(counts.values())
    exact = {k: 100 * counts[k] / tot for k in CELLS}
    n = 2 if sentry else 1
    fig, axes = plt.subplots(1, n, figsize=(5.0 * n, 5.9))
    axes = np.atleast_1d(axes)
    nq, nd = exact["false_quiet"] + exact["true_quiet"], exact["false_defer"] + exact["true_defer"]
    n_true = counts["true_quiet"] + counts["true_defer"] + counts["true_sound"]
    sub = (f"{nq + nd:.1f} of 100 alarms no longer blare ({nq:.1f} quiet, {nd:.1f} to the screen). "
           f"Real VTs in the test set: {counts['true_quiet']} of {n_true} quieted, "
           f"{counts['true_defer']} sent to the silent screen.")
    _draw_waffle(axes[0], icons, f"Ours: VTaC test set, α = {alpha:.2f}", sub)
    if sentry:
        s_counts = {"true_sound": 28.6 * (1 - 0.015), "true_defer": 0.0, "true_quiet": 28.6 * 0.015,
                    "false_sound": 71.4 * (1 - 0.748), "false_defer": 0.0, "false_quiet": 71.4 * 0.748}
        s_icons = per100(s_counts)
        _draw_waffle(axes[1], s_icons, "Published: Sentry, α = 0.05 (arXiv preprint)",
                     f"{71.4 * 0.748 + 28.6 * 0.015:.1f} of 100 alarms quieted ({71.4 * 0.748:.1f} false alarms, "
                     f"{28.6 * 0.015:.1f} real VTs); calculation from published rates: 71.4% false, 74.8% of false "
                     "and 1.5% of true quieted")
    handles = [Rectangle((0, 0), 1, 1, fc=C.COL_SOUND), Rectangle((0, 0), 1, 1, fc=C.COL_DEFER),
               Rectangle((0, 0), 1, 1, fc=C.COL_QUIET),
               plt.Line2D([], [], marker="o", ls="", mfc="white", mec=C.COL_TRUE, mew=1.5, ms=7),
               Rectangle((0, 0), 1, 1, fc=C.COL_QUIET, ec=C.COL_TRUE, lw=2.5)]
    fig.legend(handles, ["SOUND (alarm goes off)", "DEFER (silent screen note)", "QUIET (suppressed)",
                         "real VT (expert label)", "real VT that does not sound"],
               loc="lower center", ncol=3, fontsize=9, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.subplots_adjust(left=0.03, right=0.97, top=0.86, bottom=0.2, wspace=0.12)
    if stem == "fig_per100_waffle":   # slide variant: the slide headline replaces the figure title
        fig.savefig(C.FIG_PNG / f"{stem}_notitle.png", dpi=300, bbox_inches="tight")
    fig.suptitle("Out of every 100 VT alarms…", fontsize=15, fontweight="bold", x=0.02, y=0.98, ha="left")
    save(fig, stem)
    return {"icons": icons, "exact_per100": exact}


# ---------------------------------------------------------------- night timeline
def night_timeline(df_test: pd.DataFrame, seed: int = 7, n: int = 30, stem: str = "fig_night_timeline") -> dict:
    """df_test: columns y, decision. Illustrative: n alarms drawn at random; times simulated (19:00-07:00)."""
    rng = np.random.default_rng(seed)
    d = df_test.sample(n, random_state=seed).reset_index(drop=True)
    times = np.linspace(0.2, 11.8, n) + rng.uniform(-0.12, 0.12, n)   # simulated, spread so markers don't overlap
    fig, ax = plt.subplots(figsize=(10, 3.2))
    for row, (yy, label) in enumerate(((1.0, "Today:\nevery alarm blares"), (0.0, "With triage"))):
        ax.text(-0.3, yy, label, ha="right", va="center", fontsize=10, fontweight="bold")
    for t, (_, r) in zip(times, d.iterrows()):
        mk = "D" if r.y == 1 else "o"
        ax.plot(t, 1.0, mk, ms=9, mfc=C.COL_SOUND, mec=C.COL_TRUE if r.y == 1 else "white", mew=1.5)
        ax.plot(t, 0.0, mk, ms=9, mfc=C.DECISION_COLORS[r.decision], mec=C.COL_TRUE if r.y == 1 else "white", mew=1.5)
    cnt = d.decision.value_counts().to_dict()
    ax.text(12.2, 1.0, f"{n} blare", va="center", fontsize=9)
    ax.text(12.2, 0.0, f"{cnt.get('SOUND', 0)} sound · {cnt.get('DEFER', 0)} screen · {cnt.get('QUIET', 0)} quiet",
            va="center", fontsize=9)
    ax.set_xlim(-0.2, 15.5)
    ax.set_ylim(-0.6, 1.6)
    ax.set_xticks(range(0, 13, 2))
    ax.set_xticklabels(["19:00", "21:00", "23:00", "01:00", "03:00", "05:00", "07:00"], fontsize=9)
    ax.set_yticks([])
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    handles = [plt.Line2D([], [], marker="s", ls="", mfc=C.DECISION_COLORS[k], mec="none", ms=9)
               for k in ("SOUND", "DEFER", "QUIET")]
    handles += [plt.Line2D([], [], marker="D", ls="", mfc="white", mec=C.COL_TRUE, mew=1.5, ms=8),
                plt.Line2D([], [], marker="o", ls="", mfc="white", mec="0.45", mew=1.0, ms=8)]
    ax.legend(handles, ["sounds", "silent screen", "quiet", "real VT (diamond)", "false alarm (circle)"],
              loc="upper right", fontsize=8, frameon=False, ncol=5, bbox_to_anchor=(1.0, 1.25),
              handletextpad=0.3, columnspacing=1.0)
    ax.set_title("A night shift (illustrative)", loc="left", fontsize=13, fontweight="bold")
    fig.text(0.01, -0.04, "Illustrative: 30 alarms drawn at random from the VTaC test set; times are simulated.",
             fontsize=8, color="0.4")
    fig.tight_layout()
    save(fig, stem)
    return {"n": n, "counts": cnt, "n_true": int(d.y.sum())}

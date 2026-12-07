"""Certified alarm suppression with Learn-then-Test (Angelopoulos et al.) and exact binomial tests.

Decision rule for a calibrated score p = P(alarm is a true VT):
    QUIET  if p <= lam
    DEFER  if lam < p < t_star
    SOUND  if p >= t_star          (no defer band when lam >= t_star)

Risk controlled (same definition as the Sentry preprint):
    R(lam) = P(alarm is true | p <= lam)      fraction of quieted alarms that are real VTs

For each lam_j in a grid fixed before looking at labels, test H0_j: R(lam_j) > alpha with the
exact binomial tail  pval_j = BinomCDF(k_j; n_j, alpha)  (k_j true among n_j quieted calibration
alarms). Bonferroni over the grid gives family-wise error <= delta, so with probability >= 1-delta
every certified lam satisfies R(lam) <= alpha. We choose the certified lam that quiets the most.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.stats import beta, binom

DEFAULT_Q = tuple(np.round(np.arange(0.05, 0.801, 0.05), 2))  # 16 grid points


@dataclass
class LTTResult:
    alpha: float
    delta: float
    grid: np.ndarray                  # lam_j values
    n: np.ndarray                     # quieted count per lam_j
    k: np.ndarray                     # true among quieted per lam_j
    pval: np.ndarray
    ucb: np.ndarray                   # Clopper-Pearson upper bound at 1 - delta/|grid|
    certified_mask: np.ndarray
    lam: float | None                 # chosen lam (None = nothing certified)
    extra: dict = field(default_factory=dict)

    @property
    def certified(self) -> bool:
        return self.lam is not None


def make_grid(p_cal: np.ndarray, q: tuple[float, ...] = DEFAULT_Q) -> np.ndarray:
    """Label-free grid: quantiles of the calibration scores."""
    return np.unique(np.quantile(np.asarray(p_cal, dtype=float), q))


def cp_upper(k: int | np.ndarray, n: int | np.ndarray, level: float) -> np.ndarray:
    """One-sided Clopper-Pearson upper bound at confidence `level`."""
    k = np.asarray(k, dtype=float)
    n = np.asarray(n, dtype=float)
    out = np.where(k >= n, 1.0, beta.ppf(level, k + 1, np.maximum(n - k, 1e-12)))
    return np.where(n > 0, out, 1.0)


def cp_interval(k: int, n: int, conf: float = 0.95) -> tuple[float, float, float]:
    """Two-sided Clopper-Pearson interval; returns (point, lo, hi)."""
    if n == 0:
        return float("nan"), 0.0, 1.0
    a = 1 - conf
    lo = 0.0 if k == 0 else float(beta.ppf(a / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - a / 2, k + 1, n - k))
    return k / n, lo, hi


def ltt(p_cal: np.ndarray, y_cal: np.ndarray, alpha: float, delta: float = 0.05,
        grid: np.ndarray | None = None) -> LTTResult:
    p_cal = np.asarray(p_cal, dtype=float)
    y_cal = np.asarray(y_cal).astype(int)
    if grid is None:
        grid = make_grid(p_cal)
    grid = np.asarray(grid, dtype=float)
    m = len(grid)
    n = np.array([(p_cal <= g).sum() for g in grid])
    k = np.array([((p_cal <= g) & (y_cal == 1)).sum() for g in grid])
    pval = np.where(n > 0, binom.cdf(k, np.maximum(n, 1), alpha), 1.0)
    cert = (n > 0) & (pval <= delta / m)
    ucb = cp_upper(k, n, 1 - delta / m)
    lam = None
    if cert.any():
        idx = np.flatnonzero(cert)
        lam = float(grid[idx[np.argmax(n[idx])]])
    return LTTResult(alpha, delta, grid, n, k, pval, ucb, cert, lam)


def tiers(p: np.ndarray, lam: float | None, t_star: float) -> np.ndarray:
    """Return array of 'QUIET' / 'DEFER' / 'SOUND'."""
    p = np.asarray(p, dtype=float)
    out = np.where(p >= t_star, "SOUND", "DEFER").astype(object)
    if lam is not None:          # nothing certified -> nothing may be quieted; sub-t* alarms are deferred
        out[p <= lam] = "QUIET"
    return out


def evaluate_rule(p: np.ndarray, y: np.ndarray, lam: float | None, t_star: float) -> dict:
    """Test-set outcomes of the three-tier rule."""
    p = np.asarray(p, dtype=float)
    y = np.asarray(y).astype(int)
    d = tiers(p, lam, t_star)
    quiet = d == "QUIET"
    defer = d == "DEFER"
    n_true, n_false = int(y.sum()), int((1 - y).sum())
    k = int((quiet & (y == 1)).sum())
    nq = int(quiet.sum())
    risk = cp_interval(k, nq)
    true_sil = k / n_true if n_true else float("nan")
    return {
        "n": len(y),
        "n_quiet": nq,
        "n_defer": int(defer.sum()),
        "n_sound": int((d == "SOUND").sum()),
        "fa_suppressed": float((quiet & (y == 0)).sum() / n_false) if n_false else float("nan"),
        "true_silenced": true_sil,
        "true_silenced_count": k,
        "n_true": n_true,
        "rule_of_three": (3.0 / n_true) if (k == 0 and n_true) else None,
        "realized_risk": risk,          # (point, lo, hi)
        "defer_rate": float(defer.mean()),
        "alarm_reduction": float((d != "SOUND").mean()),   # alarms that no longer sound
        "quiet_rate": float(quiet.mean()),
        "per_cell": {
            f"{'true' if t else 'false'}_{dec.lower()}": int(((y == t) & (d == dec)).sum())
            for t in (1, 0) for dec in ("SOUND", "DEFER", "QUIET")
        },
    }


def validity_resplits(p: np.ndarray, y: np.ndarray, groups: np.ndarray, alpha: float,
                      delta: float = 0.05, n_splits: int = 200, seed: int = 0) -> dict:
    """Repeated 50/50 group-stratified splits: calibrate on one half, measure realized R on the other."""
    rng = np.random.default_rng(seed)
    p = np.asarray(p, dtype=float)
    y = np.asarray(y).astype(int)
    groups = np.asarray(groups)
    ug = np.unique(groups)
    # group label = any true alarm in the group (stratify groups by that)
    g_has_true = np.array([y[groups == g].max() for g in ug])
    risks, supp, certified = [], [], 0
    for _ in range(n_splits):
        cal_g = []
        for flag in (0, 1):
            gg = ug[g_has_true == flag]
            perm = rng.permutation(gg)
            cal_g.extend(perm[: len(gg) // 2])
        cal = np.isin(groups, cal_g)
        res = ltt(p[cal], y[cal], alpha, delta)
        if not res.certified:
            risks.append(np.nan)
            supp.append(0.0)
            continue
        certified += 1
        te = ~cal
        q = p[te] <= res.lam
        nq = q.sum()
        risks.append(float((y[te][q] == 1).sum() / nq) if nq else 0.0)
        supp.append(float((q & (y[te] == 0)).sum() / max(1, (y[te] == 0).sum())))
    r = np.array(risks, dtype=float)
    viol = np.nansum(r > alpha)
    return {
        "alpha": alpha,
        "n_splits": n_splits,
        "n_certified": int(certified),
        "violation_rate": float(viol / n_splits),               # violations / all splits (uncertified = no violation)
        "violation_rate_given_certified": float(viol / certified) if certified else float("nan"),
        "risks": r.tolist(),
        "fa_suppressed_mean": float(np.mean(supp)),
    }


def sample_size_curve(p: np.ndarray, y: np.ndarray, alphas, sizes, n_rep: int = 200,
                      delta: float = 0.05, seed: int = 0) -> list[dict]:
    """P(certified) and suppression vs calibration-set size, by random subsampling."""
    rng = np.random.default_rng(seed)
    p = np.asarray(p, dtype=float)
    y = np.asarray(y).astype(int)
    rows = []
    for a in alphas:
        for n in sizes:
            n_eff = min(n, len(p))
            cert, supp = 0, []
            for _ in range(n_rep):
                idx = rng.choice(len(p), n_eff, replace=False)
                res = ltt(p[idx], y[idx], a, delta)
                if res.certified:
                    cert += 1
                    q = p[idx] <= res.lam
                    supp.append(float((q & (y[idx] == 0)).sum() / max(1, (y[idx] == 0).sum())))
                else:
                    supp.append(0.0)
            rows.append({"alpha": a, "n": n_eff, "p_certified": cert / n_rep,
                         "fa_suppressed_mean": float(np.mean(supp))})
    return rows

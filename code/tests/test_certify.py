"""Certification behaves as claimed on synthetic data with known risk."""
import numpy as np

from alarmtriage.certify import cp_interval, evaluate_rule, ltt, tiers


def _simulate(n, rng, prev=0.3, sep=2.0):
    """Scores from two Gaussians pushed through a sigmoid; returns p, y."""
    y = (rng.random(n) < prev).astype(int)
    z = rng.normal(0, 1, n) + sep * y
    return 1 / (1 + np.exp(-(z - sep / 2))), y


def test_validity_violation_rate_below_delta():
    """With probability >= 1 - delta, the chosen lam has true risk <= alpha."""
    rng = np.random.default_rng(0)
    alpha, delta = 0.10, 0.05
    # huge reference sample to get the true R(lam)
    p_ref, y_ref = _simulate(400_000, rng)
    order = np.argsort(p_ref)
    cum_true = np.cumsum(y_ref[order])

    def true_risk(lam):
        n = np.searchsorted(p_ref[order], lam, side="right")
        return cum_true[n - 1] / n if n else 0.0

    viol, cert = 0, 0
    reps = 500
    for _ in range(reps):
        p, y = _simulate(2_000, rng)
        res = ltt(p, y, alpha, delta)
        if res.certified:
            cert += 1
            viol += true_risk(res.lam) > alpha
    assert cert > reps * 0.5, "should usually certify at alpha=0.10 with this separation"
    mc_tol = 2 * np.sqrt(delta * (1 - delta) / reps)
    assert viol / reps <= delta + mc_tol, f"violation rate {viol / reps:.3f} exceeds delta"


def test_all_false_calibration_certifies_small_alpha():
    rng = np.random.default_rng(1)
    p = rng.random(500)
    y = np.zeros(500, dtype=int)
    assert ltt(p, y, alpha=0.02).certified


def test_heavy_overlap_fails():
    rng = np.random.default_rng(2)
    p = rng.random(500)                       # scores carry no information
    y = (rng.random(500) < 0.3).astype(int)   # 30% true everywhere
    assert not ltt(p, y, alpha=0.05).certified


def test_tiers_and_rule():
    p = np.array([0.01, 0.2, 0.5, 0.9])
    assert list(tiers(p, 0.1, 0.6)) == ["QUIET", "DEFER", "DEFER", "SOUND"]
    assert list(tiers(p, None, 0.6)) == ["DEFER", "DEFER", "DEFER", "SOUND"]
    out = evaluate_rule(p, np.array([0, 0, 1, 1]), 0.1, 0.6)
    assert out["n_quiet"] == 1 and out["true_silenced_count"] == 0
    assert out["rule_of_three"] == 1.5
    assert out["alarm_reduction"] == 0.75


def test_cp_interval():
    pt, lo, hi = cp_interval(0, 137)
    assert pt == 0 and lo == 0 and 0.02 < hi < 0.03

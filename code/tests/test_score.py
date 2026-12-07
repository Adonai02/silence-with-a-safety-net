"""Challenge Score against a hand-worked example."""
import numpy as np

from alarmtriage.evaluate import best_threshold, challenge_score, metrics_at


def test_hand_example():
    # y: 1 = true alarm. keep: 1 = alarm kept.
    y = np.array([1, 1, 1, 0, 0, 0, 0, 0])
    keep = np.array([1, 1, 0, 1, 0, 0, 0, 0])
    # TP=2, FN=1, FP=1, TN=4  -> 100*(2+4)/(2+4+1+5*1) = 600/12 = 50.0
    assert challenge_score(y, keep) == 50.0


def test_monitor_as_is_baseline():
    # B0 keeps everything: VTaC test 137 true / 482 -> 100*137/482
    y = np.r_[np.ones(137), np.zeros(345)]
    assert abs(challenge_score(y, np.ones_like(y)) - 100 * 137 / 482) < 1e-9


def test_threshold_search():
    y = np.array([0, 0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.7, 0.8])
    t = best_threshold(y, p)
    assert 0.3 < t < 0.7
    assert metrics_at(y, p, t)["score"] == 100.0

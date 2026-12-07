"""Waffle icon scaling: sums to 100, real VTs that do not sound are always visible, donors keep other cells close."""
from alarmtriage.examples import per100


def test_forced_icons_and_closeness():
    # seed-0 option (b) test counts at alpha=0.05
    c = {"true_sound": 134, "true_defer": 2, "true_quiet": 1, "false_sound": 81, "false_defer": 84, "false_quiet": 180}
    ic = per100(c)
    tot = sum(c.values())
    assert sum(ic.values()) == 100
    assert ic["true_quiet"] >= 1 and ic["true_defer"] >= 1
    for k, v in ic.items():
        if k not in ("true_quiet", "true_defer"):
            assert abs(v - 100 * c[k] / tot) < 1.0, (k, v)


def test_zero_cells_stay_zero():
    c = {"true_sound": 30, "true_defer": 0, "true_quiet": 0, "false_sound": 20, "false_defer": 0, "false_quiet": 50}
    ic = per100(c)
    assert ic == {"true_sound": 30, "true_defer": 0, "true_quiet": 0, "false_sound": 20, "false_defer": 0, "false_quiet": 50}

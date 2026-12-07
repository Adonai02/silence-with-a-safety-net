"""Window shapes, onset index and the pre-alarm-only leakage guard."""
import numpy as np
import pytest

from alarmtriage import config as C
from alarmtriage.preprocess import map_channels, model_input


def test_constants():
    assert C.ONSET == 75_000 and C.WIN == 2_500 and C.WIN_AUG == 2_750
    assert C.ONSET - C.WIN == 72_500


def test_channel_mapping():
    m = map_channels(["II", "aVR", "V", "PLETH"])
    assert m == {"ecg1": 0, "ecg2": 2, "abp": None, "ppg": 3}   # preference II, I, III, V, aVR ...
    m = map_channels(["II", "V", "ABP", "RESP"])
    assert m["abp"] == 2 and m["ppg"] is None


def test_model_input_shape():
    x = np.random.default_rng(0).normal(size=(3, 4, C.WIN_AUG)).astype(np.float32)
    mask = np.array([[1, 1, 0, 1]] * 3, np.float32)
    out = model_input(x, mask)
    assert out.shape == (3, 8, C.WIN)
    assert np.allclose(out[:, 2], 0) and np.allclose(out[:, 6], 0) and np.allclose(out[:, 7], 1)


@pytest.mark.skipif(not (C.RAW_CINC / "v100s.hea").exists(), reason="Challenge 2015 not downloaded")
def test_no_post_alarm_leakage():
    """Changing samples AFTER the onset must not change the model window."""
    import wfdb

    from alarmtriage import preprocess as P

    path = str(C.RAW_CINC / "v101l")           # 'l' record has 30 s after the alarm
    rec = wfdb.rdrecord(path)
    assert rec.sig_len > C.ONSET
    a = P.process_record(path)
    orig = P.read_segment
    def tampered(p, s0, s1):
        sig, names, units = orig(p, s0, s1)
        sig = sig.copy()
        sig[C.ONSET - s0:] = 1e3               # garbage after the onset (if read)
        return sig, names, units
    P.read_segment = tampered
    try:
        b = P.process_record(path)
    finally:
        P.read_segment = orig
    assert np.allclose(a["X11"], b["X11"]) and np.allclose(np.nan_to_num(a["X10raw"]), np.nan_to_num(b["X10raw"]))

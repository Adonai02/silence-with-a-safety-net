"""SQI features on synthetic signals: clean rhythm vs noise vs flatline."""
import numpy as np

from alarmtriage import config as C
from alarmtriage.sqi import features

T = np.arange(C.WIN) / C.FS


def _ecg(hr=75, noise=0.02, seed=0):
    rng = np.random.default_rng(seed)
    x = np.zeros_like(T)
    for b in np.arange(0.3, 10, 60 / hr):
        x += 1.2 * np.exp(-((T - b) ** 2) / (2 * 0.012 ** 2))      # sharp R wave
    return x + noise * rng.normal(size=T.size)


def _pulse(rate=75, amp=40, base=80):
    return base + amp * np.clip(np.sin(2 * np.pi * rate / 60 * T), 0, None)


def test_clean_rhythm():
    x = np.stack([_ecg(), _ecg(seed=1), _pulse(), _pulse(amp=1, base=0)])
    f = features(x, np.ones(4))
    assert 65 < f["ecg1_hr"] < 85
    assert f["bsqi"] > 0.8
    assert 65 < f["abp_pulse_rate"] < 85
    assert f["abp_pulse_rate_cv"] < 0.1
    assert f["abp_hr_gap"] < 10
    assert f["steady_pulse_chaotic_ecg"] == 0.0
    assert f["ecg1_kurtosis"] > 5          # clean QRS complexes: Pearson kurtosis well above 5


def test_noisy_ecg_steady_pulse():
    rng = np.random.default_rng(3)
    noise1 = np.cumsum(rng.normal(size=T.size)) * 0.05 + rng.normal(size=T.size)
    noise2 = rng.normal(size=T.size)
    x = np.stack([noise1, noise2, _pulse(), _pulse(amp=1, base=0)])
    f = features(x, np.ones(4))
    assert f["abp_pulse_rate_cv"] < 0.1
    assert f["ecg2_kurtosis"] < 5          # Pearson kurtosis: Gaussian noise ~ 3 (kSQI "noisy" < 5)
    assert f["steady_pulse_chaotic_ecg"] == 1.0


def test_missing_and_flat():
    x = np.stack([_ecg(), np.zeros_like(T), np.full_like(T, np.nan), _pulse()])
    m = np.array([1, 1, 0, 1.0])
    f = features(x, m)
    assert f["abp_present"] == 0 and np.isnan(f["abp_pulse_rate"])
    assert f["ecg2_flat_frac"] == 1.0

import numpy as np

from eegxr.confirm import ClenchDetector, Sustained, alpha_ratio, band_rms
from eegxr.synth import SsvepSynth, emg_burst

HOP = 0.05


def feed(det, bursts, t_end=4.0, base=1.0, two_sided=None):
    """bursts: [(시작, 끝, 배수)]. 사건 목록을 돌려준다."""
    out = []
    for t in np.arange(HOP, t_end + 1e-9, HOP):
        lv = base
        for a, b, k in bursts:
            if a < t <= b + 1e-9:
                lv = base * k
        if two_sided is None:
            out += det.update(float(t), lv)
        else:
            out += det.update(float(t), lv, base * two_sided if lv > base else base)
    return out


def kinds(events):
    return [e[0] for e in events]


def test_clench_of_right_length_is_confirmed():
    ev = feed(ClenchDetector(), [(1.0, 1.3, 8.0)])
    assert kinds(ev) == ["onset", "confirm"]
    assert abs(ev[0][1] - 1.05) < 1e-6
    assert 0.25 <= ev[1][2] <= 0.35


def test_too_short_and_too_long_are_rejected():
    assert feed(ClenchDetector(), [(1.0, 1.05, 8.0)])[-1][0::2] == ("reject", "short")
    ev = feed(ClenchDetector(), [(1.0, 2.5, 8.0)])       # 말하기·씹기처럼 긴 수축
    assert kinds(ev) == ["onset", "reject"] and ev[1][2] == "long"


def test_weak_burst_releases_freeze_after_verify_time():
    ev = feed(ClenchDetector(verify_s=0.3), [(1.0, 1.5, 4.0)])   # 제1 임계값만 넘는다
    assert kinds(ev) == ["onset", "release"]
    assert 1.35 <= ev[1][1] <= 1.45


def test_one_sided_burst_is_not_a_clench():
    assert feed(ClenchDetector(), [(1.0, 1.3, 8.0)], two_sided=1.0) == []      # 한쪽 전극만 커짐
    assert kinds(feed(ClenchDetector(), [(1.0, 1.3, 8.0)], two_sided=8.0)) == ["onset", "confirm"]


def test_baseline_follows_slow_drift_but_not_the_burst():
    det = ClenchDetector()
    feed(det, [(1.0, 1.3, 8.0)], t_end=3.0)
    assert abs(det.baseline[0] - 1.0) < 0.05


def test_band_rms_rises_during_synthetic_emg():
    fs = 250.0
    rng = np.random.default_rng(0)
    x = SsvepSynth(fs=fs, seed=1).trial(10.0, 4.0, snr_db=-10.0)
    n0, n = int(2.0 * fs), int(0.3 * fs)
    x[:, n0:n0 + n] += 3 * x.std() * emg_burst(rng, x.shape[0], n, fs)
    t, rms = band_rms(x, fs, notch_hz=None)
    level = rms.mean(axis=1)
    inside = level[(t > 2.1) & (t <= 2.3)].mean()
    outside = np.median(level[(t > 0.5) & (t < 1.9)])
    assert inside > 5 * outside
    ev = []
    det = ClenchDetector()
    for ti, lv in zip(t, level):
        ev += det.update(float(ti), float(lv))
    assert "confirm" in kinds(ev)


def test_sustained_threshold_and_alpha_ratio():
    s = Sustained(threshold=0.5, hold_s=1.0)
    assert [s.update(t / 10, 0.8) for t in range(12)][-1] is True
    assert s.update(1.3, 0.2) is False and s.update(1.4, 0.8) is False
    fs = 250.0
    t = np.arange(int(2 * fs)) / fs
    rng = np.random.default_rng(0)
    noise = rng.standard_normal((3, t.size))
    eyes_closed = noise + 3 * np.sin(2 * np.pi * 10 * t)
    assert alpha_ratio(eyes_closed, fs) > 2 * alpha_ratio(noise, fs)

import numpy as np

from eegxr.clock import ClockMap, RollingClockMap
from eegxr.quality import FALLBACK, HOLD, OK, QualityGate, lead_off_channels, line_noise_ratio
from eegxr.synth import SsvepSynth


def _pairs(n=400, drift_ppm=40.0, offset=1234.5, seed=0):
    rng = np.random.default_rng(seed)
    t_m = np.arange(n) * 0.02                      # 보드 시계: 20ms마다 묶음 전송
    true = (1 + drift_ppm * 1e-6) * t_m + offset   # 같은 순간의 처리부 시계
    recv = true + 0.004 + rng.exponential(0.003, n)  # 무선 지연(최소 4ms + 흔들림)
    return t_m, true, recv


def test_clock_map_recovers_slope_and_reduces_jitter():
    t_m, true, recv = _pairs()
    m = ClockMap.fit(t_m, recv)
    assert abs(m.a - 1.00004) < 5e-5
    err_fit = m.to_host(t_m) - true
    err_raw = recv - true
    assert err_fit.std() < 0.2 * err_raw.std()     # 받은 시각을 그대로 쓰는 것보다 흔들림이 훨씬 작다
    assert abs(np.diff(m.to_host(t_m)) - 0.02).max() < 1e-5   # 표본 간격이 고르게 유지된다


def test_clock_map_keeps_precision_with_large_timestamps():
    t_m = 1.7e9 + np.arange(100) * 0.02
    m = ClockMap.fit(t_m, 2.0 * t_m + 5.0)
    assert np.allclose(m.to_host(t_m), 2.0 * t_m + 5.0, atol=1e-3)


def test_rolling_clock_map_becomes_ready_and_refits():
    t_m, true, recv = _pairs(n=300)
    r = RollingClockMap(max_pairs=200, refit_every=50)
    for a, b in zip(t_m, recv):
        r.add(a, b)
    assert r.ready
    assert abs(float(r.to_host(t_m[-1])) - true[-1]) < 0.01


def test_lead_off_bits_are_decoded():
    status = (0b1100 << 20) | (0b00000001 << 12) | (0b00001000 << 4)   # 1번 채널 P, 4번 채널 N
    off = lead_off_channels(status)
    assert off.tolist() == [True, False, False, True, False, False, False, False]
    assert not lead_off_channels(0b1100 << 20).any()


def test_quality_gate_holds_then_falls_back_then_recovers():
    fs = 250.0
    good = SsvepSynth(fs=fs, seed=3).trial(None, 2.0, snr_db=0.0)
    t = np.arange(good.shape[1]) / fs
    bad = good.copy()
    bad[:4] += 400 * np.sin(2 * np.pi * 50 * t)      # 4개 채널에 큰 전원 잡음
    assert (line_noise_ratio(bad, fs)[:4] > 5).all()
    gate = QualityGate(max_abs_uv=1e6)
    assert gate.update(0.0, good, fs) == OK
    assert gate.update(1.0, bad, fs) == HOLD
    assert gate.update(5.9, bad, fs) == HOLD
    assert gate.update(6.1, bad, fs) == FALLBACK     # 5초 넘게 나쁘면 대체 선택 방식
    assert gate.update(7.0, good, fs) == OK


def test_quality_gate_flags_flat_missing_and_lead_off_channels():
    fs = 250.0
    x = SsvepSynth(fs=fs, seed=4).trial(None, 2.0, snr_db=0.0)
    gate = QualityGate(max_abs_uv=1e6)
    flat = x.copy()
    flat[0] = 0.0
    assert gate.bad_channels(flat, fs)[0]
    nan = x.copy()
    nan[1, 10] = np.nan
    assert gate.bad_channels(nan, fs)[1]
    status = (0b1100 << 20) | (0b00000111 << 12)
    assert gate.bad_channels(x, fs, status)[:3].all()
    assert gate.update(0.0, x, fs, status) == HOLD   # 3개 채널 이탈 > 허용 2개

import numpy as np

from eegxr.stimulus import (FrameLog, IndicatorView, IntervalLog, bundle, central_field, limit_dose,
                            luminance, stimulus_dose)


def test_luminance_depth_matches_definition():
    t = np.linspace(0, 1, 9001)
    lum = luminance(t, 10.0, mean=100.0, depth=0.3)
    depth = (lum.max() - lum.min()) / (lum.max() + lum.min())
    assert abs(depth - 0.3) < 1e-3
    assert lum.min() > 0


def test_time_based_stimulus_keeps_phase_after_dropped_frames():
    fps, f = 90.0, 10.0
    times = np.arange(90) / fps
    shown = np.delete(times, [30, 31, 32])                 # 프레임 3장이 빠졌다
    by_time = luminance(shown, f)
    by_count = luminance(np.arange(shown.size) / fps, f)   # 프레임 번호로 계산하는 방식
    ideal = luminance(shown, f)
    assert np.allclose(by_time, ideal)
    assert np.abs(by_count[40:] - ideal[40:]).max() > 0.2  # 번호 기준은 위상이 밀린다


def test_dose_limit_reduces_far_indicators_first():
    views = [IndicatorView(201, 2.0, 20.0), IndicatorView(202, 15.0, 20.0), IndicatorView(203, 30.0, 20.0)]
    assert limit_dose(views, max_dose=100.0) == {201: 0.3, 202: 0.3, 203: 0.3}   # 상한 안이면 그대로
    d = limit_dose(views, max_dose=10.0)
    assert d[201] == 0.3 and d[203] == 0.0                 # 가까운 것은 그대로, 가장 먼 것은 멈춤
    assert 0.0 < d[202] < 0.3
    assert stimulus_dose(views, d) <= 10.0 + 1e-9


def test_dose_stays_under_limit_when_people_come_closer():
    rng = np.random.default_rng(0)
    for _ in range(200):
        n = rng.integers(1, 9)
        views = [IndicatorView(i, float(rng.uniform(0, 40)), float(rng.uniform(1, 400))) for i in range(n)]
        d = limit_dose(views, max_dose=30.0, max_depth=0.3)
        assert stimulus_dose(views, d) <= 30.0 + 1e-9
        assert all(0.0 <= v <= 0.3 for v in d.values())


def test_depth_and_area_caps():
    views = [IndicatorView(201, 0.0, 1000.0, depth=0.9)]
    d = limit_dose(views, max_dose=1e9, max_depth=0.3)
    assert d[201] == 0.3
    d = limit_dose(views, max_dose=30.0, max_depth=0.3, max_area_deg2=100.0)   # 면적 상한 100 -> 30 = 상한
    assert d[201] == 0.3


def test_central_field_only():
    views = [IndicatorView(201, 5.0, 10.0), IndicatorView(202, 25.0, 10.0)]
    assert central_field(views, 20.0) == {201}


def test_late_frames_are_logged_and_overlap_is_found():
    log = FrameLog(refresh_hz=90.0)
    assert log.record(1.0000, 1.0020) is False      # 2ms 어긋남: 허용 오차(약 5.6ms) 안
    assert log.record(2.0000, 2.0080) is True
    assert log.late.overlaps(1.5, 2.005) and not log.late.overlaps(0.0, 1.9)


def test_interval_log_prune():
    iv = IntervalLog()
    iv.add(1.0, 2.0)
    iv.add(5.0, 4.0)
    assert iv.overlaps(4.5, 4.6) and not iv.overlaps(2.0, 4.0)
    iv.prune(3.0)
    assert len(iv) == 1


def test_bundle_merges_close_indicators_with_hysteresis():
    far = {201: (0.0, 0.0), 202: (9.0, 0.0), 203: (30.0, 0.0)}
    assert bundle(far, merge_deg=5.0, split_deg=8.0) == [frozenset({201}), frozenset({202}), frozenset({203})]
    close = {201: (0.0, 0.0), 202: (4.0, 0.0), 203: (30.0, 0.0)}
    g = bundle(close, merge_deg=5.0, split_deg=8.0)
    assert frozenset({201, 202}) in g
    mid = {201: (0.0, 0.0), 202: (6.0, 0.0), 203: (30.0, 0.0)}
    assert frozenset({201, 202}) in bundle(mid, 5.0, 8.0, previous=g)      # 5~8도: 합친 채로 둔다
    assert frozenset({201, 202}) not in bundle(mid, 5.0, 8.0)             # 처음부터 6도면 합치지 않는다
    assert frozenset({201, 202}) not in bundle(far, 5.0, 8.0, previous=g)  # 8도를 넘으면 나눈다

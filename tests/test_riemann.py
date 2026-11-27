import numpy as np
import pytest

from eegxr.riemann import MDM, StreamCov, band_filters, covariance, distance, margin_scores, mean, regularize, stack_bands
from eegxr.synth import SsvepSynth

FS = 250.0
FREQS = (13.0, 17.0, 21.0)


def spd(rng, d):
    a = rng.standard_normal((d, 3 * d))
    return a @ a.T / (3 * d)


def test_distance_is_zero_symmetric_and_invariant():
    rng = np.random.default_rng(0)
    a, b = spd(rng, 5), spd(rng, 5)
    w = rng.standard_normal((5, 5))
    assert distance(a, a) == pytest.approx(0.0, abs=1e-6)
    assert distance(a, b) == pytest.approx(distance(b, a))
    # 같은 변환(전극 섞기, 크기 조절)을 양쪽에 해도 거리가 같다
    assert distance(w @ a @ w.T, w @ b @ w.T) == pytest.approx(distance(a, b), rel=1e-6)


def test_mean_of_diagonal_matrices_is_geometric_mean():
    a = np.diag([1.0, 4.0, 9.0])
    b = np.diag([4.0, 1.0, 1.0])
    m = mean(np.stack([a, b]))
    assert np.allclose(np.diag(m), np.sqrt(np.diag(a) * np.diag(b)), rtol=1e-6)
    assert np.allclose(m - np.diag(np.diag(m)), 0.0, atol=1e-8)


def test_mean_is_midpoint_and_minimizes_distance():
    rng = np.random.default_rng(1)
    a, b = spd(rng, 4), spd(rng, 4)
    m = mean(np.stack([a, b]))
    assert distance(a, m) == pytest.approx(distance(b, m), rel=1e-5)
    assert distance(a, m) == pytest.approx(distance(a, b) / 2, rel=1e-5)
    mats = np.stack([spd(rng, 4) for _ in range(6)])
    m = mean(mats)
    cost = sum(distance(c, m) ** 2 for c in mats)
    arith = mats.mean(axis=0)
    assert cost <= sum(distance(c, arith) ** 2 for c in mats) + 1e-9


def test_covariance_is_positive_definite_and_scale_free():
    rng = np.random.default_rng(2)
    z = rng.standard_normal((6, 40))
    z[5] = z[4]  # 같은 줄이 둘이면 그대로는 역행렬이 없다
    c = covariance(z, shrink=0.1)
    assert np.linalg.eigvalsh(c).min() > 0
    assert np.trace(c) == pytest.approx(6.0)
    assert np.allclose(covariance(1000.0 * z, shrink=0.1), c)
    raw = z @ z.T / z.shape[1]
    assert np.allclose(regularize(np.stack([raw, raw]), 0.1)[1], regularize(raw, 0.1))


def trial_covs(synth, freq, n, filters, seconds=2.0, snr_db=-8.0):
    out = []
    for _ in range(n):
        x = synth.trial(freq, seconds + 2.0, snr_db)
        z = stack_bands(x, filters)[:, int(FS):int(FS) + int(seconds * FS)]
        out.append(covariance(z))
    return out


def test_mdm_separates_frequencies_and_rest_on_synthetic_eeg():
    synth = SsvepSynth(fs=FS, seed=3)
    filters = band_filters(FREQS, FS)
    classes = (None,) + FREQS
    train_c, train_y, test_c, test_y = [], [], [], []
    for k, f in enumerate(classes):
        train_c += trial_covs(synth, f, 8, filters)
        train_y += [k] * 8
        test_c += trial_covs(synth, f, 12, filters)
        test_y += [k] * 12
    model = MDM().fit(np.stack(train_c), train_y)
    pred = model.predict(np.stack(test_c))
    assert np.mean(np.array(pred) == np.array(test_y)) > 0.9
    # 13Hz를 후보에서 빼면 13Hz 시행은 다른 상태로만 판별된다
    only = model.predict(np.stack(test_c[12:24]), allowed={0, 2, 3})
    assert 1 not in only
    # 점수: 휴식보다 가까운 주파수만 0보다 크고, 가장 큰 것이 판별 결과다
    d = model.distances(np.stack(test_c))
    s = margin_scores(d, rest_index=0)
    assert s.shape == (len(test_y), 3)
    decided = np.where(s.max(axis=1) > 0, 1 + s.argmax(axis=1), 0)
    assert np.array_equal(decided, np.array(pred))
    assert np.allclose(model.distances(test_c[0]), d[0])


def test_stream_cov_matches_causal_filtering_and_marks_gaps():
    from scipy.signal import sosfilt

    rng = np.random.default_rng(4)
    x = rng.standard_normal((4, 1500))
    sc = StreamCov(FS, 4, FREQS, window_s=2.0)
    assert sc.raw_cov() is None
    for a in range(0, 1500, 100):  # 조각으로 넣어도 한 번에 넣은 것과 같아야 한다
        sc.push(x[:, a:a + 100])
    z = np.concatenate([sosfilt(s, x, axis=1) for s in band_filters(FREQS, FS)], axis=0)
    w = z[:, 700:1200]
    w = w - w.mean(axis=1, keepdims=True)
    assert np.allclose(sc.raw_cov(1200), w @ w.T / 500)
    assert sc.cov(1200).shape == (12, 12)
    assert np.trace(sc.cov(1200)) == pytest.approx(12.0)
    assert sc.window_clean(1200)

    y = x.copy()
    y[:, 900] = np.nan
    sg = StreamCov(FS, 4, FREQS, window_s=2.0)
    sg.push(y)
    assert not sg.window_clean(1200)
    assert sg.window_clean(800)
    assert np.isfinite(sg.raw_cov(1200)).all()

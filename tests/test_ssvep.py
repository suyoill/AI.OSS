import numpy as np
import pytest

from eegxr.itr import bits_per_selection, itr_bits_per_min
from eegxr.ssvep import (CCAClassifier, FBCCAClassifier, SelectionRule, canonical_correlation,
                         reference_signals, relative_margin)
from eegxr.synth import SsvepSynth

FREQS = (9.0, 10.0, 11.25, 90 / 7)
FS = 250.0


def test_canonical_correlation_perfect_and_independent():
    rng = np.random.default_rng(0)
    Y = reference_signals(10.0, FS, 500, 2)
    X = Y @ rng.normal(size=(4, 3))
    assert canonical_correlation(X, Y) == pytest.approx(1.0, abs=1e-9)
    Z = rng.normal(size=(5000, 3))
    assert canonical_correlation(Z, reference_signals(10.0, FS, 5000, 2)) < 0.1


@pytest.mark.parametrize("cls", [CCAClassifier, FBCCAClassifier])
@pytest.mark.parametrize("target", range(4))
def test_clean_sine_is_recognized(cls, target):
    t = np.arange(500) / FS
    rng = np.random.default_rng(target)
    x = np.sin(2 * np.pi * FREQS[target] * t + 0.3)
    X = np.tile(x, (8, 1)) + 0.5 * rng.normal(size=(8, 500))
    assert cls(FREQS, FS).predict(X) == target


def test_fbcca_beats_chance_on_synthetic_noise():
    synth = SsvepSynth(fs=FS, seed=1)
    clf = FBCCAClassifier(FREQS, FS)
    correct = sum(clf.predict(synth.trial(FREQS[k % 4], 2.0, snr_db=-12)) == k % 4 for k in range(40))
    assert correct >= 30  # 우연 수준은 10/40


def test_fbcca_filter_bank_can_start_above_low_frequencies():
    # 자극이 30Hz보다 높을 때: 알파 대역의 큰 배경 활동을 필터 뱅크에서 빼고도 맞혀야 한다
    fs, freqs = 500.0, (32.0, 36.0, 40.0, 44.0)
    t = np.arange(1000) / fs
    rng = np.random.default_rng(5)
    alpha = 4.0 * np.sin(2 * np.pi * 10.0 * t + rng.uniform(0, 6.28, size=(8, 1)))
    clf = FBCCAClassifier(freqs, fs, n_harmonics=2, n_bands=3, band_start=28.0, upper_hz=125.0)
    assert clf.n_bands == 3
    for k, f in enumerate(freqs):
        X = 0.3 * np.sin(2 * np.pi * f * t + 0.4) + alpha + rng.normal(size=(8, 1000))
        assert clf.predict(X) == k
    # 기본값은 지금까지와 같다(8, 16, 24, 32, 40Hz에서 시작)
    assert FBCCAClassifier(FREQS, FS).n_bands == FBCCAClassifier(FREQS, FS, band_start=8.0).n_bands == 5


def test_selection_rule_needs_consecutive_agreement():
    rule = SelectionRule(margin=0.2, n_consecutive=2)
    clear = np.array([0.1, 0.9, 0.1, 0.1])
    other = np.array([0.9, 0.1, 0.1, 0.1])
    unsure = np.array([0.5, 0.48, 0.1, 0.1])
    assert rule.update(clear) is None
    assert rule.update(other) is None  # 표적이 바뀌면 다시 센다
    assert rule.update(other) == 0
    assert rule.update(clear) is None
    assert rule.update(unsure) is None  # 차이가 작으면 다시 센다
    assert rule.update(clear) is None
    assert rule.update(clear) == 1


def test_selection_rule_min_score_blocks_weak_responses():
    rule = SelectionRule(margin=0.0, n_consecutive=1, min_score=0.5)
    assert rule.update(np.array([0.3, 0.1, 0.1])) is None  # 1위가 뚜렷해도 점수가 낮으면 고르지 않는다
    assert rule.update(np.array([0.6, 0.1, 0.1])) == 0


def test_relative_margin():
    assert relative_margin(np.array([1.0, 0.5])) == pytest.approx(0.5)
    assert relative_margin(np.array([0.0, 0.0])) == 0.0


def test_itr_known_values():
    assert bits_per_selection(4, 1.0) == pytest.approx(2.0)
    assert bits_per_selection(4, 0.25) == 0.0
    assert itr_bits_per_min(4, 1.0, 2.0) == pytest.approx(60.0)
    # Wolpaw 식을 손으로 계산한 값: N=4, P=0.9 → 1.3725 bits
    assert bits_per_selection(4, 0.9) == pytest.approx(1.3725, abs=1e-3)

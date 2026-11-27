"""연속 판별기와, 사람 선택 전체 흐름(합성 뇌파 재생) 시험."""
import numpy as np

from eegxr.confirm import ClenchDetector, band_rms
from eegxr.replay import Scene, run_replay
from eegxr.selector import PersonSelector, SelectorConfig
from eegxr.ssvep import FBCCAClassifier
from eegxr.streaming import StreamScorer
from eegxr.synth import SsvepSynth, emg_burst
from eegxr.tracking import TargetTable

FS = 250.0
FREQS = (9.0, 10.0, 11.25, 90 / 7)


def test_stream_scores_pick_the_stimulus_frequency():
    x = SsvepSynth(fs=FS, seed=5).trial(11.25, 6.0, snr_db=-5.0)
    sc = StreamScorer(FS, x.shape[0])
    sc.push(x)
    s = sc.scores(FREQS, end=int(5.0 * FS))
    assert int(np.argmax(s)) == 2
    assert int(np.argmax(FBCCAClassifier(FREQS, FS).scores(x[:, int(3 * FS):int(5 * FS)]))) == 2


def test_chunked_push_equals_single_push_and_subsets_are_consistent():
    x = SsvepSynth(fs=FS, seed=6).trial(10.0, 5.0, snr_db=-5.0)
    one = StreamScorer(FS, x.shape[0])
    one.push(x)
    many = StreamScorer(FS, x.shape[0])
    for a in range(0, x.shape[1], 5):          # 보드처럼 5표본씩
        many.push(x[:, a:a + 5])
    full = one.scores(FREQS)
    assert np.allclose(full, many.scores(FREQS))
    assert np.allclose(one.scores((10.0, 90 / 7)), full[[1, 3]])   # 후보만 골라 계산해도 같은 값
    assert one.scores(FREQS, end=100).tolist() == [0.0] * 4       # 표본이 모자라면 0


def test_gaps_are_filled_and_marked():
    x = SsvepSynth(fs=FS, seed=7).trial(10.0, 4.0, snr_db=-5.0)
    x[:, 700:705] = np.nan                     # 무선에서 한 묶음이 빠졌다
    sc = StreamScorer(FS, x.shape[0])
    sc.push(x)
    assert np.isfinite(sc.scores(FREQS)).all()
    assert not sc.window_clean(end=1000)       # 창 [500, 1000)에 결측이 있다
    assert sc.window_clean(end=600) and not sc.window_clean(end=200)


def _session(hidden=None, ssvep_until=10.0, seed=11):
    """합성 뇌파: 2초부터 ssvep_until초까지 201번(9Hz)을 바라본다. 6초에 턱 힘주기 0.3초."""
    synth = SsvepSynth(fs=FS, seed=seed)
    x = np.concatenate([synth.trial(None, 2.0, -5.0), synth.trial(9.0, ssvep_until - 2.0, -5.0),
                        synth.trial(None, 12.0 - ssvep_until, -5.0)], axis=1)
    rng = np.random.default_rng(seed)
    n0, n = int(6.0 * FS), int(0.3 * FS)
    x[:, n0:n0 + n] += 4 * x.std() * emg_burst(rng, x.shape[0], n, FS)
    scorer = StreamScorer(FS, x.shape[0])
    scorer.push(x)
    emg_t, rms = band_rms(x, FS, notch_hz=None)
    table = TargetTable(FREQS, stale_s=0.5)
    sel = PersonSelector(100, table, SelectorConfig(min_score=0.35, margin=0.3, n_consecutive=3))
    scene = Scene(peers=(201, 202, 203), hidden=hidden or {})

    def score_fn(t, freqs):
        end = int(round(t * FS))
        return scorer.scores(freqs, end) if end >= scorer.n_win and freqs else None

    return run_replay(scene, sel, score_fn, emg_t, rms.mean(axis=1, keepdims=True), ClenchDetector()), table


def test_end_to_end_look_then_clench_sends_to_that_person():
    res, table = _session()
    assert table.peers[201].freq == 9.0
    assert [c.target for c in res.commands] == [201]
    assert 6.2 < res.commands[0].t < 6.6
    assert (res.selected[(res.times > 4.5) & (res.times < 5.9)] == 201).all()


def test_end_to_end_hidden_person_gets_no_command():
    # 5초부터 201번의 위치 정보가 끊긴다(가려짐). 5.5초에 표시자가 내려가 자극도 사라지고 선택이 취소된다.
    res, table = _session(hidden={201: [(5.0, 99.0)]}, ssvep_until=5.5)
    assert res.commands == []
    assert (res.selected[res.times > 5.6] != 201).all()
    assert not table.is_visible(201)


def test_end_to_end_without_tracking_rule_command_reaches_hidden_person():
    # 같은 뇌파인데 시스템이 가림을 모른다(기준 방식): 남아 있던 선택 때문에 사라진 사람에게 명령이 간다.
    res, _ = _session(ssvep_until=5.5)
    assert [c.target for c in res.commands] == [201]

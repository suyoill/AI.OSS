import numpy as np

from eegxr.selector import Command, MutualMatcher, PersonSelector, SelectorConfig
from eegxr.tracking import TargetTable

FREQS = (13.0, 17.0, 21.0)


def make(**cfg):
    table = TargetTable(FREQS, stale_s=0.5)
    for dev in (201, 202, 203):
        table.update_position(dev, -10.0)
    sel = PersonSelector(100, table, SelectorConfig(min_score=0.5, margin=0.2, n_consecutive=3, **cfg))
    return table, sel


def step(table, sel, t, looking=None, visible=(201, 202, 203)):
    """0.1초 한 걸음: 위치 갱신 -> 시간 진행 -> 판별 결과 입력."""
    for dev in visible:
        table.update_position(dev, t)
    sel.tick(t)
    el = sel.eligible(t)
    # 바라보는 사람의 주파수만 점수가 높다. 아무도 안 보면 모두 비슷하게 낮다.
    sel.on_scores(t, [f for f, _ in el], [0.9 if dev == looking else 0.2 + 0.001 * i for i, (_, dev) in enumerate(el)])


def run(table, sel, t0, t1, **kw):
    for t in np.arange(t0, t1 - 1e-9, 0.1):
        step(table, sel, round(float(t), 3), **kw)


def test_selection_needs_consecutive_confident_results():
    table, sel = make()
    step(table, sel, 0.0, 201)
    step(table, sel, 0.1, 201)
    assert sel.selected is None
    step(table, sel, 0.2, 201)
    assert sel.selected == 201


def test_looking_alone_never_sends_a_command():
    table, sel = make()
    run(table, sel, 0.0, 2.0, looking=201)
    assert sel.selected == 201 and sel.commands == []


def test_confirm_sends_command_to_selected_device():
    table, sel = make()
    run(table, sel, 0.0, 1.0, looking=201)
    sel.on_clench("onset", 1.0)
    cmd = sel.on_clench("confirm", 1.3, 0.3)
    assert cmd == Command(1.3, 100, 201)
    assert sel.selected is None            # 보낸 뒤에는 선택을 푼다


def test_freeze_takes_result_from_before_the_margin():
    # 수축 직전 창(0.9~1.0초)이 근전도에 오염돼 202로 바뀌었다고 하자.
    table, sel = make(freeze_margin_s=0.2)
    run(table, sel, 0.0, 0.7, looking=201)
    run(table, sel, 0.7, 1.05, looking=202)
    assert sel.selected == 202
    sel.on_clench("onset", 1.05)
    assert sel.on_clench("confirm", 1.35, 0.3).target == 201   # 0.85초 이전 창의 결과

    table, sel = make(use_freeze=False)
    run(table, sel, 0.0, 0.7, looking=201)
    run(table, sel, 0.7, 1.05, looking=202)
    sel.on_clench("onset", 1.05)
    assert sel.on_clench("confirm", 1.35, 0.3).target == 202


def test_results_do_not_update_while_frozen():
    table, sel = make()
    run(table, sel, 0.0, 1.0, looking=201)
    sel.on_clench("onset", 1.0)
    run(table, sel, 1.0, 1.5, looking=202)   # 판정 구간 동안 다른 사람 쪽 결과가 나와도
    assert sel.selected == 201
    assert sel.on_clench("confirm", 1.5, 0.5).target == 201


def test_weak_contraction_releases_freeze_early():
    table, sel = make()
    run(table, sel, 0.0, 1.0, looking=201)
    sel.on_clench("onset", 1.0)
    assert sel.frozen
    assert sel.on_clench("release", 1.3, "weak") is None
    assert not sel.frozen and sel.commands == []


def test_tracking_loss_cancels_selection_and_blocks_command():
    table, sel = make()
    run(table, sel, 0.0, 1.0, looking=201)
    run(table, sel, 1.0, 1.7, visible=(202, 203))   # 201이 기둥 뒤로 들어갔다
    assert sel.selected is None and not table.is_visible(201)
    sel.on_clench("onset", 1.7)
    assert sel.on_clench("confirm", 2.0, 0.3) is None
    assert sel.commands == []


def test_without_the_rule_command_goes_to_hidden_person():
    # 기준 방식: 추적이 끊겨도 선택을 그대로 둔다(장면에서 가림을 무시).
    table, sel = make()
    run(table, sel, 0.0, 1.0, looking=201)
    run(table, sel, 1.0, 1.7)                        # 시스템은 201이 계속 보인다고 믿는다
    sel.on_clench("onset", 1.7)
    assert sel.on_clench("confirm", 2.0, 0.3).target == 201


def test_loss_during_judgement_cancels_frozen_target():
    table, sel = make()
    run(table, sel, 0.0, 1.0, looking=201)
    sel.on_clench("onset", 1.0)
    run(table, sel, 1.0, 1.7, visible=(202, 203))
    assert sel.on_clench("confirm", 1.7, 0.6) is None


def test_redisplayed_indicator_waits_for_fresh_eeg():
    table, sel = make()
    run(table, sel, 0.0, 1.0, visible=(202, 203))
    table.update_position(201, 1.0)                  # 다시 나타남
    assert 201 not in [d for _, d in sel.eligible(2.9)]
    assert 201 in [d for _, d in sel.eligible(3.0)]  # 다시 표시한 뒤 창 길이(2초)만큼 지나야 한다
    table2, sel2 = make(redisplay_rule=False)
    table2.update_position(201, 1.0)
    assert 201 in [d for _, d in sel2.eligible(1.0)]


def test_selection_times_out_without_confirm():
    table, sel = make(select_timeout_s=3.0)
    run(table, sel, 0.0, 1.0, looking=201)
    run(table, sel, 1.0, 3.9)
    assert sel.selected == 201
    run(table, sel, 3.9, 4.2)
    assert sel.selected is None


def test_single_candidate_uses_reference_frequency():
    table = TargetTable((13.0,), stale_s=0.5)
    table.update_position(201, -10.0)
    sel = PersonSelector(100, table, SelectorConfig(min_score=0.0, n_consecutive=1, reference_ratio=1.5))
    sel.on_scores(0.0, [13.0], [0.5], reference_score=0.45)   # 기준 주파수와 비슷하면 보지 않는 것
    assert sel.selected is None
    sel.on_scores(0.1, [13.0], [0.9], reference_score=0.45)
    assert sel.selected == 201


def test_windows_overlapping_a_contraction_are_skipped():
    table, sel = make()
    run(table, sel, 0.0, 1.0, looking=201)
    sel.on_clench("onset", 1.0)
    sel.on_clench("reject", 1.1, "short")
    assert not sel.window_usable(2.0)     # 창 [0, 2]는 수축 구간과 겹친다
    assert sel.window_usable(3.3)


def test_user_cancel_releases_selection():
    table, sel = make()
    run(table, sel, 0.0, 1.0, looking=201)
    sel.cancel(1.0, "eyes-closed")
    assert sel.selected is None


def test_mutual_selection_makes_joint_command():
    m = MutualMatcher(window_s=2.0)
    assert m.submit(Command(10.0, 100, 201)) is None
    joint = m.submit(Command(11.2, 201, 100))
    assert joint is not None and (joint.a, joint.b) == (100, 201) and joint.t == 11.2
    assert m.expire(20.0) == []


def test_one_sided_selection_runs_alone_after_window():
    m = MutualMatcher(window_s=2.0)
    first = Command(10.0, 100, 201)
    m.submit(first)
    assert m.submit(Command(12.5, 201, 100)) is None   # 2초를 넘겼다
    assert m.expire(12.1) == [first]
    assert m.submit(Command(13.0, 100, 202)) is None   # 다른 사람을 향한 명령은 짝이 아니다

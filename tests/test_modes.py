import numpy as np

from eegxr.confirm import ClenchDetector
from eegxr.modes import AR, FPV, VR, ClenchPattern, GazeDwell, ModeSwitch, dispatch_clench
from eegxr.selector import PersonSelector, SelectorConfig
from eegxr.tracking import TargetTable

HOP = 0.05


def clench_events(bursts, t_end=6.0, pattern=None):
    """bursts: [(시작, 끝, 배수)] 세기를 턱 검출기에 넣고, 한 번·두 번을 가른 사건을 돌려준다."""
    det, pat = ClenchDetector(), pattern or ClenchPattern()
    out = []
    for t in np.arange(HOP, t_end + 1e-9, HOP):
        lv = 1.0
        for a, b, k in bursts:
            if a < t <= b + 1e-9:
                lv = k
        out += pat.update(float(t), det.update(float(t), lv))
    return out


def kinds(events):
    return [e[0] for e in events]


# ---- 턱 한 번과 두 번
def test_one_clench_becomes_single_after_the_gap():
    ev = clench_events([(1.0, 1.3, 8.0)])
    assert kinds(ev) == ["onset", "single"]
    assert 1.9 <= ev[1][1] <= 2.05          # 끝난 뒤 0.6초를 기다린 다음에 정해진다
    assert 0.25 <= ev[1][2] <= 0.35


def test_two_clenches_in_a_row_become_double_and_no_single():
    ev = clench_events([(1.0, 1.3, 8.0), (1.6, 1.9, 8.0)])
    assert kinds(ev) == ["onset", "double"]
    assert 1.9 <= ev[1][1] <= 2.0


def test_second_clench_after_the_gap_is_two_singles():
    ev = clench_events([(1.0, 1.3, 8.0), (2.4, 2.7, 8.0)])
    assert kinds(ev) == ["onset", "single", "onset", "single"]


def test_third_clench_right_after_a_double_is_swallowed():
    ev = clench_events([(1.0, 1.3, 8.0), (1.6, 1.9, 8.0), (2.2, 2.5, 8.0)])
    assert kinds(ev) == ["onset", "double"]


def test_weak_first_burst_is_rejected_and_weak_second_leaves_a_single():
    assert kinds(clench_events([(1.0, 1.5, 4.0)])) == ["onset", "reject"]       # 제1 임계값만 넘는 잡음
    ev = clench_events([(1.0, 1.3, 8.0), (1.6, 2.1, 4.0)])                      # 제대로 한 번 + 약한 잡음
    assert kinds(ev) == ["onset", "single"]


def test_pattern_is_busy_until_resolved():
    det, pat = ClenchDetector(), ClenchPattern()
    busy = []
    for t in np.arange(HOP, 3.0, HOP):
        pat.update(float(t), det.update(float(t), 8.0 if 1.0 < t <= 1.3 else 1.0))
        busy.append((round(float(t), 2), pat.busy))
    assert dict(busy)[0.9] is False and dict(busy)[1.2] is True and dict(busy)[1.7] is True
    assert dict(busy)[2.5] is False


# ---- 사람 선택과 함께 쓰기
def selected_person():
    table = TargetTable((13.0, 17.0, 21.0), stale_s=0.5)
    for dev in (201, 202, 203):
        table.update_position(dev, -10.0)
    sel = PersonSelector(100, table, SelectorConfig(min_score=0.5, margin=0.2, n_consecutive=3))
    for t in np.arange(0.0, 0.95, 0.1):
        t = round(float(t), 3)
        for dev in (201, 202, 203):
            table.update_position(dev, t)
        sel.tick(t)
        el = sel.eligible(t)
        sel.on_scores(t, [f for f, _ in el], [0.9 if dev == 202 else 0.2 for _, dev in el])
    assert sel.selected == 202
    return table, sel


def run_clenches(sel, table, switch, bursts, t_end=4.0):
    det, pat, out = ClenchDetector(), ClenchPattern(), []
    for t in np.arange(1.0 + HOP, t_end + 1e-9, HOP):
        t = float(t)
        for dev in (201, 202, 203):
            table.update_position(dev, t)
        sel.tick(t)
        lv = 1.0
        for a, b, k in bursts:
            if a < t <= b + 1e-9:
                lv = k
        out += dispatch_clench(pat.update(t, det.update(t, lv)), sel, switch)
    return out


def test_single_clench_sends_the_command_to_the_selected_person():
    table, sel = selected_person()
    sw = ModeSwitch()
    out = run_clenches(sel, table, sw, [(1.5, 1.8, 8.0)])
    assert kinds(out) == ["command"] and out[0][2].target == 202
    assert sw.mode == AR


def test_double_clench_switches_the_view_and_sends_no_command():
    table, sel = selected_person()
    sw = ModeSwitch()
    out = run_clenches(sel, table, sw, [(1.5, 1.8, 8.0), (2.1, 2.4, 8.0)])
    assert kinds(out) == ["switch"] and sw.mode == VR
    assert sel.commands == [] and not sel.frozen


# ---- 화면 상태 기계
def test_entering_needs_an_enter_input_but_any_input_exits():
    sw = ModeSwitch()
    ev = sw.on_input(1.0, "tilt")[0]
    assert ev[0] == "ignored" and ev[3] == "not-an-enter-input"      # 고개 기울이기로는 들어가지 못한다
    assert sw.on_input(2.0, "double_clench")[0] == ("switch", 2.0, AR, VR, "double_clench")
    assert sw.on_input(5.0, "tilt")[0] == ("switch", 5.0, VR, AR, "tilt")


def test_inputs_right_after_a_switch_are_ignored():
    sw = ModeSwitch(refractory_s=1.5)
    sw.on_input(1.0, "double_clench")
    assert sw.on_input(2.0, "double_clench")[0][3] == "refractory" and sw.mode == VR
    assert sw.on_input(2.6, "double_clench")[0][0] == "switch" and sw.mode == AR


def test_bad_contact_blocks_electrode_inputs_but_not_head_or_button():
    sw = ModeSwitch()
    sw.on_quality(0.0, "hold")
    assert sw.on_input(1.0, "double_clench")[0][3] == "contact" and sw.mode == AR
    sw.on_quality(2.0, "ok")
    sw.on_input(3.0, "double_clench")
    sw.on_quality(4.0, "fallback")
    assert sw.on_input(6.0, "double_clench")[0][3] == "contact" and sw.mode == VR
    assert sw.on_input(6.0, "tilt")[0][0] == "switch" and sw.mode == AR


def test_fpv_needs_a_live_feed_and_returns_when_it_stalls():
    sw = ModeSwitch(immersive=FPV, stale_feed_s=0.5)
    assert sw.on_input(1.0, "double_clench")[0][3] == "no-feed"          # 영상이 온 적이 없다
    for t in np.arange(2.0, 4.0, 1 / 30):
        sw.on_frame(float(t))
        assert sw.tick(float(t)) == []
    assert sw.on_input(3.9, "double_clench")[0][0] == "switch" and sw.mode == FPV
    assert sw.tick(4.3) == []                                             # 0.5초까지는 기다린다
    out = sw.tick(4.6)
    assert out == [("switch", 4.6, FPV, AR, "feed-lost"), ("request", 4.6, "hold")]
    assert sw.on_input(7.0, "double_clench")[0][3] == "no-feed"          # 영상이 돌아오기 전에는 못 들어간다
    sw.on_frame(7.1)
    assert sw.on_input(7.2, "double_clench")[0][0] == "switch"


def test_leaving_fpv_asks_the_drone_to_hold():
    sw = ModeSwitch(immersive=FPV)
    sw.on_frame(1.0)
    sw.on_input(1.1, "double_clench")
    sw.on_frame(3.0)
    assert sw.on_input(3.1, "tilt") == [("switch", 3.1, FPV, AR, "tilt"), ("request", 3.1, "hold")]


def test_closed_eyes_exit_vr_but_only_warn_in_fpv():
    vr = ModeSwitch(exit_inputs=("double_clench", "tilt", "button", "eyes_closed"))   # 눈 감기는 골라서 켠다
    vr.on_input(1.0, "double_clench")
    assert vr.on_input(4.0, "eyes_closed")[0][0] == "switch" and vr.mode == AR
    assert vr.on_input(8.0, "eyes_closed")[0][3] == "not-an-enter-input"   # 눈 감기로는 들어가지 못한다
    assert ModeSwitch().exit_inputs == ("double_clench", "tilt", "button")              # 기본값에는 없다
    fpv = ModeSwitch(immersive=FPV)
    fpv.on_frame(1.0)
    fpv.on_input(1.1, "double_clench")
    assert fpv.on_input(1.3, "eyes_closed") == [("warning", 1.3, "eyes-closed"), ("request", 1.3, "hold")]
    assert fpv.mode == FPV


def test_gaze_dwell_fires_once_and_rearms():
    gd = GazeDwell(target=900, dwell_s=1.0)
    fired = [t for t in np.arange(0.0, 3.0, 0.1) if gd.update(float(t), 900 if t >= 0.5 else None)]
    assert len(fired) == 1 and 1.45 <= fired[0] <= 1.55
    assert gd.update(3.0, 201) is False                                   # 다른 것을 보면 다시 준비된다
    assert [gd.update(float(t), 900) for t in (3.1, 3.6, 4.2)] == [False, False, True]


def test_gaze_dwell_needs_unbroken_decisions_not_a_latched_selection():
    # 선택 상태는 근거가 끊겨도 몇 초 유지된다. 응시 전환은 창마다의 판별이 끊기지 않을 때만 켜져야 한다
    table = TargetTable((13.0, 17.0, 21.0), stale_s=0.5)
    for dev in (201, 202, 203):
        table.update_position(dev, -10.0)
    sel = PersonSelector(100, table, SelectorConfig(min_score=0.5, margin=0.2, n_consecutive=3))
    by_decision, by_selection = GazeDwell(202, dwell_s=1.5), GazeDwell(202, dwell_s=1.5)
    fired = {"decision": [], "selection": []}
    for t in np.arange(0.0, 4.0, 0.1):
        t = round(float(t), 3)
        for dev in (201, 202, 203):
            table.update_position(dev, t)
        sel.tick(t)
        el = sel.eligible(t)
        looking = t < 0.5                                      # 0.5초만 보다가 눈을 뗀다
        sel.on_scores(t, [f for f, _ in el], [0.9 if (dev == 202 and looking) else 0.2 for _, dev in el])
        assert sel.last_decision == (202 if looking else None)
        if by_decision.update(t, sel.last_decision):
            fired["decision"].append(t)
        if by_selection.update(t, sel.selected):
            fired["selection"].append(t)
    assert fired["decision"] == []                             # 잠깐 본 것으로는 전환되지 않는다
    assert len(fired["selection"]) == 1                        # 선택 상태에 얹으면 잘못 전환된다

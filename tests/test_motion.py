import math

import numpy as np

from eegxr.motion import (AIRPODS_CSV_HEADER, HeadGestureDetector, detect_gestures, estimate_pitch_axis,
                          head_frame_rates, read_airpods_csv, to_confirm_events)
from eegxr.selector import PersonSelector, SelectorConfig
from eegxr.tracking import TargetTable

FS = 100.0
PITCH, ROLL, YAW = 0, 1, 2


def moves(spec, duration=6.0):
    """spec: [(축, 시작, 길이, 최대 각속도)] 반 사인파 모양의 움직임들. 결과 (t, gyro)."""
    t = np.arange(0, duration, 1 / FS)
    g = np.zeros((t.size, 3))
    for axis, t0, d, amp in spec:
        m = (t >= t0) & (t < t0 + d)
        g[m, axis] += amp * np.sin(np.pi * (t[m] - t0) / d)
    return t, g


def kinds(gestures):
    return [g.kind for g in gestures]


def test_nod_shake_and_tilt_are_recognised():
    t, g = moves([(PITCH, 1.0, 0.3, 1.5), (PITCH, 1.3, 0.3, -1.5),
                  (YAW, 3.0, 0.3, 2.0), (YAW, 3.3, 0.3, -2.0), (YAW, 3.6, 0.3, 2.0),
                  (ROLL, 5.0, 0.3, 1.5), (ROLL, 5.3, 0.3, -1.5)])
    out = detect_gestures(t, g)
    assert kinds(out) == ["nod", "shake", "tilt"]
    assert 0.9 < out[0].t_start < 1.2 and out[0].n_moves == 2 and out[1].n_moves == 3
    assert 10 < out[0].angle_deg < 25


def test_single_look_is_not_a_gesture():
    t, g = moves([(YAW, 1.0, 0.4, 2.0), (PITCH, 3.0, 0.4, 1.5)])
    assert detect_gestures(t, g) == []


def test_look_away_and_back_later_is_not_a_gesture():
    t, g = moves([(PITCH, 1.0, 0.3, 1.5), (PITCH, 2.2, 0.3, -1.5)])   # 내려다봤다가 0.9초 뒤에 올림
    assert detect_gestures(t, g) == []


def test_slow_turn_and_same_direction_twice_are_not_gestures():
    t, g = moves([(YAW, 1.0, 1.6, 1.0), (YAW, 2.6, 0.3, -1.5)])      # 천천히 돌아본 뒤 되돌아옴
    assert detect_gestures(t, g) == []
    t, g = moves([(PITCH, 1.0, 0.3, 1.5), (PITCH, 1.45, 0.3, 1.5)])  # 같은 방향으로 두 번
    assert detect_gestures(t, g) == []


def test_two_yaw_moves_are_not_a_shake_but_report_a_reject():
    t, g = moves([(YAW, 1.0, 0.3, 2.0), (YAW, 1.3, 0.3, -2.0)])
    det = HeadGestureDetector()
    ev = []
    for ti, row in zip(t, g):
        ev += det.update(float(ti), *row)
    assert [e[0] for e in ev] == ["onset", "reject"]
    assert abs(ev[0][1] - 1.05) < 0.06            # 시작 시각은 첫 움직임이 시작된 때


def test_onset_carries_the_time_of_the_first_move():
    t, g = moves([(PITCH, 1.0, 0.3, 1.5), (PITCH, 1.3, 0.3, -1.5)])
    det = HeadGestureDetector()
    seen = []
    for ti, row in zip(t, g):
        for e in det.update(float(ti), *row):
            seen.append((round(float(ti), 2), e))
    emitted_at, onset = seen[0]
    assert onset[0] == "onset" and onset[1] < 1.1 and emitted_at > 1.3   # 두 번째 움직임에서 알리되, 첫 움직임 시각을 준다
    assert seen[-1][1][0] == "gesture" and seen[-1][1][2].kind == "nod"


def test_gap_in_the_recording_resets_the_detector():
    t, g = moves([(PITCH, 1.0, 0.3, 1.5), (PITCH, 1.3, 0.3, -1.5)])
    keep = (t < 1.25) | (t > 1.3)
    t2 = t[keep].copy()
    t2[t2 > 1.3] += 5.0                              # 첫 움직임 뒤에 5초가 빠졌다
    assert detect_gestures(t2, g[keep]) == []


def test_short_dropouts_are_bridged_like_real_airpods():
    # 실제 에어팟 기록처럼 표본이 0.1~0.3초씩 빠져도 끄덕임과 가로젓기를 잡는다
    t, g = moves([(PITCH, 1.0, 0.3, 1.5), (PITCH, 1.3, 0.3, -1.5),
                  (YAW, 3.0, 0.3, 2.0), (YAW, 3.3, 0.3, -2.0), (YAW, 3.6, 0.3, 2.0)])
    keep = np.ones(t.size, dtype=bool)
    for a, b in ((1.12, 1.24), (1.42, 1.52), (3.2, 3.42)):
        keep &= ~((t > a) & (t < b))
    assert kinds(detect_gestures(t[keep], g[keep])) == ["nod", "shake"]


def test_headtrack_recorder_csv_is_read(tmp_path):
    p = tmp_path / "airpods.csv"
    rows = ["arrival_ns,timestamp_ns,qx,qy,qz,qw,rot_x,rot_y,rot_z,grav_x,grav_y,grav_z,acc_x,acc_y,acc_z,sensor_location"]
    for i in range(20):
        ts = 17036659130958 + i * 20_000_000
        rows.append(f"{ts + 43_000_000},{ts},0,0,0,1,0.5,-0.4,0.3,0,0,-1,0.01,0.02,0.03,1")
    p.write_text("\n".join(rows) + "\n", encoding="utf-8")
    d = read_airpods_csv(p)
    assert d["gyro"][0].tolist() == [0.5, -0.4, 0.3] and math.isclose(d["t"][1], 0.02, rel_tol=1e-9)
    assert math.isclose(d["arrival"][0], 0.043, rel_tol=1e-6) and d["gravity"][0].tolist() == [0, 0, -1]


def test_small_noise_does_not_trigger():
    rng = np.random.default_rng(0)
    t = np.arange(0, 30, 1 / FS)
    assert detect_gestures(t, 0.08 * rng.standard_normal((t.size, 3))) == []


def test_sensor_axes_are_mapped_to_head_axes():
    # 센서가 머리 축에서 임의로 돌아가 있다. 끄덕임 기록으로 회전축을 구해 되돌린다.
    rng = np.random.default_rng(1)
    q, _ = np.linalg.qr(rng.standard_normal((3, 3)))          # 머리 축 -> 센서 축
    t, head = moves([(PITCH, 1.0, 0.3, 1.5), (PITCH, 1.3, 0.3, -1.5),
                     (YAW, 3.0, 0.3, 2.0), (YAW, 3.3, 0.3, -2.0), (YAW, 3.6, 0.3, 2.0)])
    # 머리 축 순서(pitch=오른쪽 축, roll=앞 축, yaw=위 축)의 벡터를 센서 축으로 옮긴다
    gyro = head @ q.T
    accel = np.tile(q[:, 2], (t.size, 1))                      # 위 방향(중력의 반대)이 가속도로 잡힌다
    axis = estimate_pitch_axis(gyro[(t > 0.9) & (t < 1.7)])
    assert abs(abs(axis @ q[:, 0]) - 1) < 1e-6
    rates = head_frame_rates(gyro, accel, axis, FS)
    assert kinds(detect_gestures(t, rates)) == ["nod", "shake"]


def test_airpods_sampler_csv_is_read(tmp_path):
    p = tmp_path / "20261127_120000_motion.csv"
    rows = [AIRPODS_CSV_HEADER]
    for i in range(50):
        rows.append(",".join(str(v) for v in [1795000000.0 + i * 0.04, 0, 0, 0, 1, 0.1, 0.2, 0.3,
                                               0, 0, -1, 0.01, 0.02, 0.03, 0.5, -0.4, 0.3]))
    p.write_text("\n".join(rows) + "\n", encoding="utf-8")
    d = read_airpods_csv(p)
    assert d["gyro"].shape == (50, 3) and d["gyro"][0].tolist() == [0.5, -0.4, 0.3]
    assert math.isclose(d["t"][-1], 49 * 0.04, rel_tol=1e-6)
    assert d["attitude"][0].tolist() == [0.1, 0.2, 0.3] and d["gravity"][0].tolist() == [0, 0, -1]


def _selected(target=201):
    table = TargetTable((13.0, 17.0, 21.0), stale_s=0.5)
    for dev in (201, 202, 203):
        table.update_position(dev, -10.0)        # 표시자는 오래전부터 보이고 있었다
    sel = PersonSelector(100, table, SelectorConfig(min_score=0.5, margin=0.2, n_consecutive=3))
    for i in range(10):
        t = i * 0.1
        for dev in (201, 202, 203):
            table.update_position(dev, t)
        sel.tick(t)
        el = sel.eligible(t)
        sel.on_scores(t, [f for f, _ in el], [0.9 if d == target else 0.2 for _, d in el])
    assert sel.selected == target
    return sel


def _feed(sel, spec):
    t, g = moves(spec, duration=3.0)
    det = HeadGestureDetector()
    raw = []
    for ti, row in zip(t, g):
        raw += det.update(1.0 + float(ti), *row)        # 선택이 끝난 1초 뒤부터의 동작
    return [sel.on_clench(e[0], e[1], *e[2:]) for e in to_confirm_events(raw)]


def test_nod_confirms_the_selected_person():
    sel = _selected()
    out = _feed(sel, [(PITCH, 0.5, 0.3, 1.5), (PITCH, 0.8, 0.3, -1.5)])
    assert [c.target for c in out if c] == [201]


def test_shake_cancels_the_selection_without_a_command():
    sel = _selected()
    out = _feed(sel, [(YAW, 0.5, 0.3, 2.0), (YAW, 0.8, 0.3, -2.0), (YAW, 1.1, 0.3, 2.0)])
    assert not any(out) and sel.selected is None and sel.commands == []


def test_tilt_neither_confirms_nor_cancels():
    sel = _selected()
    out = _feed(sel, [(ROLL, 0.5, 0.3, 1.5), (ROLL, 0.8, 0.3, -1.5)])
    assert not any(out) and sel.selected == 201 and not sel.frozen

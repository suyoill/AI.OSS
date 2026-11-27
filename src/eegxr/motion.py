"""이어폰·헤드셋의 관성 센서(IMU)로 고개 동작을 알아낸다: 끄덕임, 가로젓기, 기울이기.

뇌파 입력과 함께 쓰는 '몸동작' 입력이다.
- 끄덕임: 선택을 확정하거나, 받은 요청을 수락한다.
- 가로젓기: 선택을 취소하거나, 받은 요청을 거절한다.

실제 에어팟 기록에는 표본이 자주 빠진다(공개 기록 12회에서 평균 4.7%, 많게는 12%. 0.1초 넘게 끊긴 곳이 1분에 14번쯤이고
그 가운데 97%는 0.4초 이하). 그래서 0.4초까지 빠진 구간은 건너뛰고 이어서 본다.

학습이 필요 없는 규칙 방식이다. 각속도(자이로)에서 한 축이 뚜렷하게 움직인 구간을 '한 번의 움직임'으로 보고,
같은 축에서 방향이 번갈아 바뀌는 움직임이 짧은 간격으로 이어지면 고개 동작으로 본다.
한 번 돌아보고 마는 동작(움직임 하나)이나, 돌아봤다가 한참 뒤에 돌아오는 동작(간격이 김)은 고개 동작이 아니다.

입력 축은 머리 기준이다: pitch(끄덕이는 방향), roll(기울이는 방향), yaw(가로젓는 방향). 단위는 rad/s.
에어팟(애플 CMHeadphoneMotionManager)은 rotationRate x, y, z가 이 순서와 같다.
"""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field

import numpy as np
from scipy.signal import lfilter

AXES = ("pitch", "roll", "yaw")
GESTURE_OF_AXIS = {"pitch": "nod", "yaw": "shake", "roll": "tilt"}


@dataclass(frozen=True)
class Gesture:
    kind: str            # "nod" | "shake" | "tilt"
    t_start: float
    t_end: float
    n_moves: int         # 방향이 번갈아 바뀐 움직임의 수
    angle_deg: float     # 가장 큰 움직임의 각도


@dataclass
class _Move:
    axis: int
    sign: int
    t0: float
    t1: float
    angle: float = 0.0   # 적분한 각도(rad, 부호 없음)


@dataclass
class HeadGestureDetector:
    """표본을 하나씩 넣으면 사건 목록을 돌려준다.

    사건
    - ("onset", t0): 고개 동작일 수 있는 움직임이 두 번째로 이어졌다. t0는 첫 움직임이 시작된 시각이다.
      사람 선택에서는 이때 판별 결과를 고정한다(selector.on_clench와 같은 형식).
    - ("gesture", t, Gesture): 고개 동작이 끝났다.
    - ("reject", t, 이유): 시작했지만 고개 동작이 아니었다.
    """

    rate_threshold: float = 0.5      # 이보다 빨리 돌 때만 움직임으로 본다 (rad/s, 약 29도/초)
    min_angle_deg: float = 3.0       # 한 번의 움직임이 이 각도는 돼야 한다
    dominance: float = 1.3           # 그 축이 다른 축보다 이 배수 이상 커야 한다
    max_gap_s: float = 0.35          # 움직임 사이가 이보다 길면 이어진 동작이 아니다
    max_move_s: float = 0.8          # 한 번의 움직임이 이보다 길면 고개 동작이 아니다(천천히 돌아봄)
    max_duration_s: float = 3.0
    min_moves: dict = field(default_factory=lambda: {"nod": 2, "shake": 3, "tilt": 2})
    smooth_s: float = 0.04
    max_dt_s: float = 0.4            # 표본 사이가 이보다 벌어지면 기록이 끊긴 것으로 보고 처음부터 다시 본다
    bridge_dt_s: float = 0.1         # 그보다 짧게 빠진 구간은 건너뛴다. 각도는 이 시간까지만 더한다
    _last_t: float | None = field(default=None, init=False)
    _w: list = field(default_factory=lambda: [0.0, 0.0, 0.0], init=False)
    _move: _Move | None = field(default=None, init=False)
    _moves: list = field(default_factory=list, init=False)
    _onset_sent: bool = field(default=False, init=False)
    _blocked: bool = field(default=False, init=False)

    def update(self, t: float, pitch_rate: float, roll_rate: float, yaw_rate: float) -> list[tuple]:
        dt = 0.0 if self._last_t is None else max(0.0, t - self._last_t)
        if dt > self.max_dt_s:  # 끊긴 기록: 진행 중이던 동작을 마무리하고 새로 시작한다
            events = self.flush(self._last_t)
            self._w = [0.0, 0.0, 0.0]
            self._last_t, self._blocked = t, False
            return events + self.update(t, pitch_rate, roll_rate, yaw_rate)
        self._last_t = t
        a = 1.0 if dt == 0.0 else min(1.0, dt / self.smooth_s)
        w = self._w  # 짧은 시간 평균으로 잡음을 줄인 각속도
        w[0] += a * (pitch_rate - w[0])
        w[1] += a * (roll_rate - w[1])
        w[2] += a * (yaw_rate - w[2])
        m0, m1, m2 = abs(w[0]), abs(w[1]), abs(w[2])
        if m0 >= m1 and m0 >= m2:
            axis, top, others = 0, m0, max(m1, m2)
        elif m1 >= m2:
            axis, top, others = 1, m1, max(m0, m2)
        else:
            axis, top, others = 2, m2, max(m0, m1)
        mag = (m0, m1, m2)
        active = top > self.rate_threshold and top >= self.dominance * others
        sign = 1 if w[axis] > 0 else -1
        events: list[tuple] = []
        if self._blocked:  # 길게 이어지는 움직임은 멈출 때까지 무시한다
            if active:
                return events
            self._blocked = False

        if self._move is not None:
            same = active and axis == self._move.axis and sign == self._move.sign
            if same:
                self._move.t1 = t
                # 무선 이어폰은 표본이 0.1초 넘게 빠질 때가 있다. 빠진 구간의 각도는 조심스럽게 조금만 더한다
                self._move.angle += mag[axis] * min(dt, self.bridge_dt_s)
                if t - self._move.t0 > self.max_move_s:  # 너무 긴 움직임: 처음부터 다시
                    events += self._finish(t, "slow")
                    self._move, self._blocked = None, True
                return events
            self._close_move()
        if self._moves and (t - self._moves[-1].t1 > self.max_gap_s
                            or (active and axis != self._moves[-1].axis)
                            or t - self._moves[0].t0 > self.max_duration_s):
            events += self._finish(t, "gap" if not active else "other-axis")
        if active:
            if self._moves and sign == self._moves[-1].sign:
                # 같은 방향으로 다시 움직임: 이어진 동작이 아니다
                events += self._finish(t, "same-direction")
            self._move = _Move(axis, sign, t, t)
            if len(self._moves) == 1 and not self._onset_sent:
                self._onset_sent = True
                events.append(("onset", self._moves[0].t0))
        return events

    def flush(self, t: float) -> list[tuple]:
        """입력이 끝났을 때 남은 동작을 마무리한다."""
        if self._move is not None:
            self._close_move()
        return self._finish(t, "end") if self._moves else []

    def _close_move(self) -> None:
        m, self._move = self._move, None
        if math.degrees(m.angle) >= self.min_angle_deg:
            self._moves.append(m)

    def _finish(self, t: float, why: str) -> list[tuple]:
        moves, self._moves = self._moves, []
        sent, self._onset_sent = self._onset_sent, False
        if not moves:
            return []
        kind = GESTURE_OF_AXIS[AXES[moves[0].axis]]
        if len(moves) >= self.min_moves[kind]:
            g = Gesture(kind, moves[0].t0, moves[-1].t1, len(moves),
                        round(math.degrees(max(m.angle for m in moves)), 1))
            return ([] if sent else [("onset", moves[0].t0)]) + [("gesture", t, g)]
        return [("reject", t, why)] if sent else []


def detect_gestures(t, gyro, **kwargs) -> list[Gesture]:
    """기록 전체에서 고개 동작을 찾는다. gyro: (n, 3) = pitch, roll, yaw 각속도(rad/s)."""
    det = HeadGestureDetector(**kwargs)
    out = []
    for ti, (p, r, y) in zip(t, gyro):
        out += [e[2] for e in det.update(float(ti), float(p), float(r), float(y)) if e[0] == "gesture"]
    out += [e[2] for e in det.flush(float(t[-1])) if e[0] == "gesture"]
    return out


def to_confirm_events(events, confirm: str = "nod", cancel: str = "shake") -> list[tuple]:
    """고개 동작 사건을 사람 선택의 확정 사건으로 바꾼다.

    끄덕임 -> ("confirm", t, 길이), 가로젓기 -> ("cancel", t), 그 밖 -> ("reject", t, 이유).
    "onset"은 그대로 둔다(판별 결과 고정의 시작).
    """
    out = []
    for e in events:
        if e[0] == "gesture":
            g = e[2]
            if g.kind == confirm:
                out.append(("confirm", e[1], g.t_end - g.t_start))
            elif g.kind == cancel:
                out.append(("cancel", e[1]))
            else:
                out.append(("reject", e[1], g.kind))
        else:
            out.append(e)
    return out


def head_frame_rates(gyro: np.ndarray, accel: np.ndarray, pitch_axis: np.ndarray, fs: float,
                     tau_s: float = 1.0) -> np.ndarray:
    """센서 축이 머리 축과 맞지 않을 때, 머리 기준 각속도를 만든다.

    gyro, accel: (n, 3) 센서 기준. pitch_axis: 센서 기준으로 본 끄덕임의 회전축(두 귀를 잇는 방향).
    착용한 뒤 몇 번 끄덕여 한 번 구하면 된다(estimate_pitch_axis). 부호는 상관없다.
    가속도의 느린 평균을 중력 방향(위)으로 삼는다. 위 방향 회전이 yaw, 귀 방향 회전이 pitch, 앞뒤 방향 회전이 roll이다.
    결과 (n, 3) = pitch, roll, yaw 각속도.
    """
    a = min(1.0, 1.0 / (tau_s * fs))
    zi = (1 - a) * accel[:1].astype(float)
    g, _ = lfilter([a], [1.0, -(1 - a)], accel.astype(float), axis=0, zi=zi)
    up = g / (np.linalg.norm(g, axis=1, keepdims=True) + 1e-12)
    right = pitch_axis[None, :] - (up @ pitch_axis)[:, None] * up
    right /= np.linalg.norm(right, axis=1, keepdims=True) + 1e-12
    fwd = np.cross(up, right)
    return np.stack([(gyro * right).sum(axis=1), (gyro * fwd).sum(axis=1), (gyro * up).sum(axis=1)], axis=1)


def body_motion_rms(accel: np.ndarray, fs: float, tau_s: float = 1.0) -> np.ndarray:
    """몸 전체가 움직이는 정도: 가속도 크기에서 느린 평균을 뺀 흔들림의 세기(g). 인과 필터만 쓴다.

    걷거나 뛰면 이 값이 계속 크다. 고개 동작도 잠깐 값을 올리므로, 동작이 시작되기 '직전'의 값으로 판단한다
    (was_moving_before). 걷는 중에는 고개 동작을 받지 않기 위한 것이다.
    """
    a = min(1.0, 1.0 / (tau_s * fs))
    mag = np.linalg.norm(accel, axis=1)
    mean, _ = lfilter([a], [1.0, -(1 - a)], mag, zi=[(1 - a) * mag[0]])
    power, _ = lfilter([a], [1.0, -(1 - a)], (mag - mean) ** 2, zi=[0.0])
    return np.sqrt(power)


def was_moving_before(t: np.ndarray, rms: np.ndarray, t_start: float, threshold_g: float,
                      lead_s: float = 0.3) -> bool:
    """고개 동작이 시작되기 lead_s초 전에 이미 몸이 움직이고 있었는가."""
    i = int(np.searchsorted(t, t_start - lead_s)) - 1
    return bool(i >= 0 and rms[i] > threshold_g)


def estimate_pitch_axis(gyro_while_nodding: np.ndarray) -> np.ndarray:
    """끄덕이는 동안의 각속도에서 회전축(가장 많이 도는 방향)을 구한다."""
    w = gyro_while_nodding - gyro_while_nodding.mean(axis=0)
    _, _, vt = np.linalg.svd(w, full_matrices=False)
    return vt[0]


AIRPODS_CSV_HEADER = ("Timestamp,QuaternionX,QuaternionY,QuaternionZ,QuaternionW,"
                      "AttitudePitch,AttitudeRoll,AttitudeYaw,"
                      "GravitationalAccelerationX,GravitationalAccelerationY,GravitationalAccelerationZ,"
                      "AccelerationX,AccelerationY,AccelerationZ,RotationX,RotationY,RotationZ")


def read_airpods_csv(path) -> dict:
    """에어팟 동작 기록 CSV를 읽는다. 애플 CMHeadphoneMotionManager의 값을 적은 두 가지 형식을 알아본다.

    1) AirPodsPro-Motion-Sampler(MIT)의 형식: Timestamp, Quaternion*, Attitude*, GravitationalAcceleration*,
       Acceleration*, Rotation*. Timestamp는 기록한 순간의 시각(초)이라 간격이 고르지 않다.
    2) headtrack-desktop(MIT) 기록기의 형식: arrival_ns, timestamp_ns, q*, rot_*, grav_*, acc_*.
       timestamp_ns는 센서 시각이다.

    결과: t(첫 표본 기준 초), gyro(pitch, roll, yaw 각속도 rad/s), accel(중력을 뺀 가속도, g), gravity(g),
    그리고 형식에 따라 attitude(pitch, roll, yaw rad) 또는 arrival(도착 시각, 초).
    에어팟의 회전 속도 x, y, z는 차례로 끄덕이는 방향, 기울이는 방향, 가로젓는 방향이다(공개 기록으로 확인).
    """
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError("빈 파일이다")

    def col(*names):
        return np.array([[float(r[n]) for n in names] for r in rows])

    if "rot_x" in rows[0]:
        t = col("timestamp_ns")[:, 0] / 1e9
        return {"t": t - t[0], "gyro": col("rot_x", "rot_y", "rot_z"), "accel": col("acc_x", "acc_y", "acc_z"),
                "gravity": col("grav_x", "grav_y", "grav_z"), "arrival": col("arrival_ns")[:, 0] / 1e9 - t[0],
                "t0": float(t[0])}
    t = col("Timestamp")[:, 0]
    return {"t": t - t[0],
            "gyro": col("RotationX", "RotationY", "RotationZ"),
            "attitude": col("AttitudePitch", "AttitudeRoll", "AttitudeYaw"),
            "accel": col("AccelerationX", "AccelerationY", "AccelerationZ"),
            "gravity": col("GravitationalAccelerationX", "GravitationalAccelerationY", "GravitationalAccelerationZ"),
            "t0": float(t[0])}

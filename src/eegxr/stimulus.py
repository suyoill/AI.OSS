"""표시자의 시각 자극: 휘도 계산, 깜빡임 총량 제한, 늦은 프레임 기록, 묶음 표시자.

안전을 위한 규칙
- 켜짐/꺼짐 사각파 대신 정현파로 휘도를 바꾸고, 변조 깊이에 상한을 둔다.
- 자극량 = Σ(표시자의 시야각 면적 × 변조 깊이). 상한을 넘으면 시야 중심에서 먼 표시자부터 줄인다.
  사람이 늘거나 가까이 와도 깜빡임 총량은 상한 안에 머문다.
- 시야 중심에서 일정 각도 안의 표시자만 변조할 수 있다.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


def luminance(t, freq: float, mean: float = 1.0, depth: float = 0.3, phase: float = 0.0):
    """L(t) = L0 x (1 + m x sin(2*pi*f*t + phase)).

    t는 프레임 번호가 아니라 그 프레임이 화면에 나타날 예상 시각(초)이다.
    그래서 프레임이 늦거나 빠져도 다음 프레임은 제 위상을 유지한다.
    """
    return mean * (1.0 + depth * np.sin(2 * np.pi * freq * np.asarray(t, dtype=float) + phase))


@dataclass(frozen=True)
class IndicatorView:
    key: int                  # 상대 장치
    eccentricity_deg: float   # 시야 중심에서 떨어진 각도
    area_deg2: float          # 차지하는 시야각 면적
    depth: float = 0.3        # 요청 변조 깊이


def stimulus_dose(views, depths: dict | None = None) -> float:
    """자극량 = Σ 면적 x 변조 깊이."""
    return float(sum(v.area_deg2 * (v.depth if depths is None else depths[v.key]) for v in views))


def limit_dose(views, max_dose: float, max_depth: float = 0.3, max_area_deg2: float | None = None,
               min_depth: float = 0.05) -> dict:
    """표시자별 변조 깊이를 정한다. 깊이 0은 '변조 중단'이고 그 표시자는 판별 후보에서 빼야 한다.

    1) 깊이는 max_depth 이하로, 면적은 max_area_deg2 이하로 본다.
    2) 자극량이 max_dose를 넘으면 시야 중심에서 먼 표시자부터 깊이를 낮춘다.
       min_depth보다 얕아지면 쓸모가 없으므로 아예 멈춘다.
    """
    area = {v.key: (v.area_deg2 if max_area_deg2 is None else min(v.area_deg2, max_area_deg2)) for v in views}
    depth = {v.key: min(v.depth, max_depth) for v in views}
    total = sum(area[k] * depth[k] for k in depth)
    for v in sorted(views, key=lambda v: -v.eccentricity_deg):
        excess = total - max_dose
        if excess <= 1e-12:
            break
        cut = min(depth[v.key], excess / area[v.key]) if area[v.key] > 0 else depth[v.key]
        new = depth[v.key] - cut
        if new < min_depth:
            new = 0.0
        total -= area[v.key] * (depth[v.key] - new)
        depth[v.key] = new
    return depth


def central_field(views, max_angle_deg: float) -> set:
    """시야 중심에서 max_angle_deg 안에 있어 변조해도 되는 표시자."""
    return {v.key for v in views if v.eccentricity_deg <= max_angle_deg}


class IntervalLog:
    """판별에서 빼야 할 시간 구간(늦은 프레임, 근육 수축)을 모아 둔다."""

    def __init__(self) -> None:
        self._iv: list[tuple[float, float]] = []

    def add(self, t0: float, t1: float) -> None:
        self._iv.append((min(t0, t1), max(t0, t1)))

    def overlaps(self, t0: float, t1: float) -> bool:
        return any(a < t1 and b > t0 for a, b in self._iv)

    def prune(self, before: float) -> None:
        self._iv = [(a, b) for a, b in self._iv if b >= before]

    def __len__(self) -> int:
        return len(self._iv)


@dataclass
class FrameLog:
    """실제 표시 시각이 예상과 많이 어긋난 프레임을 기록한다. 그 프레임과 겹치는 뇌파는 판별에서 뺀다."""

    refresh_hz: float = 90.0
    tolerance_s: float | None = None  # 기본값: 프레임 주기의 절반(90Hz에서 약 5.6ms)
    late: IntervalLog = field(default_factory=IntervalLog)

    def __post_init__(self) -> None:
        if self.tolerance_s is None:
            self.tolerance_s = 0.5 / self.refresh_hz

    def record(self, expected_t: float, actual_t: float) -> bool:
        if abs(actual_t - expected_t) >= self.tolerance_s:
            self.late.add(min(expected_t, actual_t), max(expected_t, actual_t) + 1.0 / self.refresh_hz)
            return True
        return False


def bundle(pos_deg: dict, merge_deg: float, split_deg: float | None = None,
           previous: list[frozenset] | None = None) -> list[frozenset]:
    """가까이 붙은 표시자를 하나의 묶음 표시자로 합친다.

    두 표시자 사이 각도가 merge_deg보다 작아지면 합치고, split_deg(더 큰 값)를 넘어야 다시 나눈다.
    경계 근처에서 표시가 자주 바뀌지 않게 하기 위해서다. 결과는 묶음(원소 1개면 단독)들의 목록.
    """
    split_deg = merge_deg if split_deg is None else split_deg
    keys = sorted(pos_deg)
    was = {frozenset((a, b)) for g in (previous or []) for a in g for b in g if a != b}
    parent = {k: k for k in keys}

    def find(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            d = math.dist(pos_deg[a], pos_deg[b])
            if d < merge_deg or (frozenset((a, b)) in was and d <= split_deg):
                parent[find(a)] = find(b)
    groups: dict = {}
    for k in keys:
        groups.setdefault(find(k), set()).add(k)
    return sorted((frozenset(g) for g in groups.values()), key=lambda g: min(g))

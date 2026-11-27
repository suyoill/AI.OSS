"""시간 정렬: 뇌파 측정 회로의 시계를 처리부(노트북·헤드셋)의 시계로 바꾼다.

t_p = a x t_m + b
- t_m: 측정 회로가 표본에 붙인 시각, t_p: 처리부 시계로 바꾼 시각
- a(기울기)와 b(절편)는 (보낸 시각, 받은 시각) 쌍을 모아 최소제곱법으로 구하고, 주기적으로 다시 구한다.
화면 프레임의 표시 시각도 처리부 시계로 기록하면, 무선 지연이 변해도 뇌파와 자극의 시간 관계가 유지된다.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass
class ClockMap:
    a: float = 1.0
    b: float = 0.0

    @classmethod
    def fit(cls, t_m, t_p) -> "ClockMap":
        t_m = np.asarray(t_m, dtype=float)
        t_p = np.asarray(t_p, dtype=float)
        m0, p0 = t_m.mean(), t_p.mean()  # 큰 시각 값에서도 정밀도를 지키려고 평균을 뺀다
        dm = t_m - m0
        a = float((dm * (t_p - p0)).sum() / (dm ** 2).sum())
        return cls(a, float(p0 - a * m0))

    def to_host(self, t_m):
        return self.a * np.asarray(t_m, dtype=float) + self.b


class RollingClockMap:
    """최근 n쌍으로 주기적으로 다시 맞추는 시계 변환."""

    def __init__(self, max_pairs: int = 500, refit_every: int = 50) -> None:
        self._pairs: deque = deque(maxlen=max_pairs)
        self._refit_every = refit_every
        self._since = 0
        self.map = ClockMap()
        self.ready = False

    def add(self, t_m: float, t_p: float) -> None:
        self._pairs.append((t_m, t_p))
        self._since += 1
        if len(self._pairs) >= 10 and (not self.ready or self._since >= self._refit_every):
            tm, tp = zip(*self._pairs)
            self.map = ClockMap.fit(tm, tp)
            self.ready, self._since = True, 0

    def to_host(self, t_m):
        return self.map.to_host(t_m)

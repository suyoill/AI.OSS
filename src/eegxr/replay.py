"""장면(누가 언제 보이는가)과 뇌파 흐름을 같은 시간축으로 재생한다.

실제 장치에서는 카메라가 상대의 위치를, 보드가 뇌파를 준다. 헤드셋과 보드가 없을 때는
기록된(또는 합성한) 뇌파와 장면 대본을 재생해 tracking·selector·confirm이 함께 맞게 도는지 확인한다.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .confirm import ClenchDetector
from .selector import Command, PersonSelector


@dataclass
class Scene:
    peers: tuple[int, ...]  # 상대 장치(나타나는 순서대로 자극 주파수를 받는다)
    hidden: dict = field(default_factory=dict)  # 장치 -> [(시작, 끝)] 위치 정보가 갱신되지 않는 구간

    def visible(self, dev: int, t: float) -> bool:
        return not any(a <= t < b for a, b in self.hidden.get(dev, ()))


class ScheduledDetector:
    """미리 구해 둔 확정 사건을 제때 내보낸다(예: 이어폰 동작 기록에서 찾은 고개 동작).

    events: [(내보낼 시각, 사건)] 사건은 ("onset", t0), ("confirm", t, 길이), ("cancel", t) 같은 꼴이다.
    """

    def __init__(self, events) -> None:
        self._events = sorted(events, key=lambda e: e[0])
        self._i = 0

    def update(self, t: float, *levels) -> list[tuple]:
        out = []
        while self._i < len(self._events) and self._events[self._i][0] <= t:
            out.append(self._events[self._i][1])
            self._i += 1
        return out


@dataclass
class ReplayResult:
    times: np.ndarray
    selected: np.ndarray       # 시각별 선택 상태(0 = 없음)
    commands: list[Command]
    clench: list[tuple]


def run_replay(scene: Scene, selector: PersonSelector, score_fn, emg_t: np.ndarray, emg_levels: np.ndarray,
               detector: ClenchDetector | None = None, classify_every: int = 2) -> ReplayResult:
    """emg_t: 근전도 세기를 잰 구간의 끝 시각들, emg_levels: (n, 입력 수).

    score_fn(t, freqs) -> 점수 배열(끝이 t인 창) 또는 None(아직 표본이 모자람).
    판별은 근전도 구간 classify_every번에 한 번 한다(기본 0.05초 x 2 = 0.1초마다).
    """
    detector = detector or ClenchDetector()
    table = selector.table
    times, states, clench = [], [], []
    for i, t in enumerate(emg_t):
        t = float(t)
        for dev in scene.peers:
            if scene.visible(dev, t):
                table.update_position(dev, t)
        selector.tick(t)
        for ev in detector.update(t, *np.atleast_1d(emg_levels[i])):
            clench.append(ev)
            selector.on_clench(ev[0], ev[1], *ev[2:])
        if i % classify_every == classify_every - 1 and selector.window_usable(t):
            el = selector.eligible(t)
            freqs = [f for f, _ in el]
            sc = score_fn(t, freqs)
            if sc is not None:
                selector.on_scores(t, freqs, sc)
        times.append(t)
        states.append(selector.selected or 0)
    return ReplayResult(np.array(times), np.array(states, dtype=int), list(selector.commands), clench)

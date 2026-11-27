"""뇌파로 '사람'을 선택하는 상태 기계.

흐름
1. 상대의 위치가 갱신되는 동안에만 표시자를 띄우고 자극 주파수를 준다(tracking.TargetTable).
2. 지금 표시되어 변하고 있는 표시자의 주파수만 후보로 삼아 뇌파를 판별한다.
3. 확실한 판별이 연속으로 같은 사람을 가리키면 그 사람을 '선택 상태'로 둔다. 선택만으로는 명령이 나가지 않는다.
4. 턱 힘주기(근육 수축)가 시작되면 판별 결과를 고정한다. 고정하는 값은 시작 검출보다 여유 시간 이상
   앞서 끝난 창의 결과다(검출 직전 창은 이미 근전도가 섞였을 수 있다).
5. 확정 입력으로 판정되면 고정된 대상의 장치로 명령을 보낸다.
6. 어느 상대의 추적이 끊기면 표시자·후보에서 빼고, 그 사람에 대한 선택·고정을 취소한다.
   다시 나타난 표시자의 주파수는 다시 표시한 뒤의 뇌파만으로 판별한다.

비교 실험을 위해 각 장치를 끌 수 있는 스위치를 SelectorConfig에 두었다. 모두 켠 것이 본 방법이다.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from .ssvep import relative_margin
from .stimulus import IntervalLog
from .tracking import TargetTable


@dataclass(frozen=True)
class Command:
    t: float
    source: int   # 보낸 장치
    target: int   # 받을 장치
    kind: str = "select"


@dataclass(frozen=True)
class JointCommand:
    t: float
    a: int
    b: int
    kinds: tuple[str, str]


@dataclass
class SelectorConfig:
    window_s: float = 2.0
    min_score: float = 0.0            # 최고 점수 하한
    margin: float = 0.1               # 1·2위 상대 차이 하한
    n_consecutive: int = 5            # 같은 결과가 이어져야 하는 횟수
    reference_ratio: float | None = None  # 후보가 하나일 때: 기준 주파수 점수의 몇 배 이상이어야 하는가
    select_timeout_s: float = 3.0     # 확정 없이 이 시간이 지나면 선택 해제
    freeze_margin_s: float = 0.2      # 고정할 결과는 수축 시작보다 이만큼 앞서 끝난 창의 것
    history_s: float = 5.0
    clench_pad_s: float = 0.1
    # ---- 비교 실험용 스위치
    cancel_on_loss: bool = True       # 추적이 끊기면 선택·고정 취소
    redisplay_rule: bool = True       # (다시) 표시한 뒤의 뇌파만 사용
    use_freeze: bool = True           # 수축 시작부터 판정이 끝날 때까지 판별 결과 고정
    exclude_clench: bool = True       # 수축 구간과 겹치는 창은 판별에서 제외
    latch: bool = True                # 선택 상태를 유지(False면 매 창의 판별 결과가 곧 선택)


class PersonSelector:
    def __init__(self, device_id: int, table: TargetTable, config: SelectorConfig | None = None) -> None:
        self.device_id = device_id
        self.table = table
        self.cfg = config or SelectorConfig()
        self.selected: int | None = None
        self.last_decision: int | None = None   # 가장 최근 창이 확실하게 가리킨 장치(없으면 None)
        self.frozen = False
        self.commands: list[Command] = []
        self.log: list[tuple] = []
        self.exclusions = IntervalLog()
        self._frozen_target: int | None = None
        self._last_support = 0.0
        self._last_tick: float | None = None
        self._streak_dev: int | None = None
        self._streak_n = 0
        self._history: deque = deque()
        self._onset: float | None = None

    # ---- 판별에 넘길 후보
    def eligible(self, t: float) -> list[tuple[float, int]]:
        """지금 판별에 쓸 수 있는 (자극 주파수, 장치)."""
        out = []
        for f, dev, since in self.table.candidates():
            if self.cfg.redisplay_rule and t - since < self.cfg.window_s:
                continue  # 창 안에 표시자가 변하기 전의 뇌파가 섞인다
            out.append((f, dev))
        return out

    def window_usable(self, t: float) -> bool:
        """끝이 t인 창이 근육 수축 구간과 겹치지 않는가."""
        return not (self.cfg.exclude_clench and self.exclusions.overlaps(t - self.cfg.window_s, t))

    # ---- 시간 진행
    def tick(self, t: float) -> None:
        for ev in self.table.tick(t):
            if ev[0] == "lost" and self.cfg.cancel_on_loss:
                self._cancel_device(ev[1], t)
        dt = 0.0 if self._last_tick is None else t - self._last_tick
        self._last_tick = t
        if self.selected is None or self.frozen:
            return
        if not self.window_usable(t):
            self._last_support += dt  # 판별을 쉬는 동안에는 제한 시간을 세지 않는다
        elif t - self._last_support > self.cfg.select_timeout_s:
            self._release(t, "timeout")

    # ---- 판별 결과 입력
    def on_scores(self, t: float, freqs, scores, reference_score: float | None = None) -> None:
        """t: 창의 끝 시각. freqs/scores: eligible()의 주파수와 그 점수."""
        if self.frozen:
            self.last_decision = None
            return  # 판정 구간에는 갱신하지 않는다
        dev = None
        scores = np.asarray(scores, dtype=float)
        if scores.size:
            i = int(np.argmax(scores))
            ok = scores[i] >= self.cfg.min_score
            if scores.size >= 2:
                ok = ok and relative_margin(scores) >= self.cfg.margin
            elif self.cfg.reference_ratio is not None and reference_score is not None:
                ok = ok and scores[i] >= self.cfg.reference_ratio * reference_score
            if ok:
                dev = self.table.device_for(float(freqs[i]))
        self.last_decision = dev
        if dev is None:
            self._streak_dev, self._streak_n = None, 0
        else:
            self._streak_n = self._streak_n + 1 if dev == self._streak_dev else 1
            self._streak_dev = dev
        confirmed = dev if (dev is not None and self._streak_n >= self.cfg.n_consecutive) else None
        if not self.cfg.latch:
            self.selected = confirmed
            self._last_support = t
        elif dev is not None:
            if dev == self.selected:
                self._last_support = t
            elif confirmed is not None:
                self.selected, self._last_support = dev, t
                self.log.append(("selected", t, dev))
        self._history.append((t, self.selected))
        while self._history and self._history[0][0] < t - self.cfg.history_s:
            self._history.popleft()

    def selected_at(self, t_limit: float) -> int | None:
        """끝 시각이 t_limit 이하인 창 가운데 가장 최근 창 시점의 선택."""
        for t, dev in reversed(self._history):
            if t <= t_limit:
                return dev
        return None

    # ---- 확정 입력 사건: 턱 힘주기(confirm.ClenchDetector)나 고개 동작(motion.to_confirm_events)
    def on_clench(self, kind: str, t: float, *info) -> Command | None:
        """kind: "onset" 시작(고정) / "confirm" 확정 / "release"·"reject" 확정 아님 / "cancel" 선택 취소."""
        if kind == "onset":
            self._onset = t
            if self.cfg.use_freeze:
                self.frozen = True
                self._frozen_target = self.selected_at(t - self.cfg.freeze_margin_s)
                self.log.append(("frozen", t, self._frozen_target))
            return None
        target = self._frozen_target if self.cfg.use_freeze else self.selected
        if self._onset is not None:
            self.exclusions.add(self._onset - self.cfg.clench_pad_s, t + self.cfg.clench_pad_s)
            self.exclusions.prune(t - 2 * self.cfg.window_s - self.cfg.history_s)
        self._onset = None
        self.frozen, self._frozen_target = False, None
        if kind == "cancel":  # 예: 고개를 가로저음
            self._release(t, "cancelled")
            return None
        if kind != "confirm":
            self.log.append(("unfrozen", t, kind))
            return None
        if target is None or not (self.table.is_visible(target) or not self.cfg.cancel_on_loss):
            self.log.append(("no-target", t, target))
            return None
        cmd = Command(t, self.device_id, target)
        self.commands.append(cmd)
        self.log.append(("sent", t, target))
        self._release(t, "sent")
        return cmd

    def cancel(self, t: float, reason: str = "user") -> None:
        """사용자가 취소(예: 눈 감기)."""
        self._release(t, reason)

    # ---- 내부
    def _release(self, t: float, reason: str) -> None:
        if self.selected is not None:
            self.log.append(("released", t, self.selected, reason))
        self.selected = None
        self._streak_dev, self._streak_n = None, 0

    def _cancel_device(self, dev: int, t: float) -> None:
        """추적이 끊긴 사람에 대한 선택·고정·기록을 모두 지운다."""
        if self.selected == dev:
            self._release(t, "tracking-lost")
        if self._frozen_target == dev:
            self._frozen_target = None
            self.log.append(("freeze-cancelled", t, dev))
        if self._streak_dev == dev:
            self._streak_dev, self._streak_n = None, 0
        self._history = deque((ht, None if hd == dev else hd) for ht, hd in self._history)


class MutualMatcher:
    """상호 선택: A가 B에게 보낸 명령과 B가 A에게 보낸 명령이 window_s 안에 있으면 공동 명령.

    시각은 같은 시계로 맞춘 확정 시각을 쓴다(clock.ClockMap). 짝이 없으면 expire()에서 단독 명령으로 나온다.
    """

    def __init__(self, window_s: float = 2.0) -> None:
        self.window_s = window_s
        self._pending: list[Command] = []

    def submit(self, cmd: Command) -> JointCommand | None:
        for i, other in enumerate(self._pending):
            if (other.source == cmd.target and other.target == cmd.source
                    and abs(other.t - cmd.t) <= self.window_s):
                del self._pending[i]
                first, second = sorted((other, cmd), key=lambda c: c.source)
                return JointCommand(max(cmd.t, other.t), first.source, second.source, (first.kind, second.kind))
        self._pending.append(cmd)
        return None

    def expire(self, t: float) -> list[Command]:
        """기준 시간이 지나도록 짝이 없는 명령: 한쪽만 선택한 명령으로 실행한다."""
        done = [c for c in self._pending if t - c.t > self.window_s]
        self._pending = [c for c in self._pending if t - c.t <= self.window_s]
        return done

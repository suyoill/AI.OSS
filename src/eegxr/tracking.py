"""상대 사용자 표(대응 정보)와 자극 주파수 배정.

다중 사용자 XR에서 "누가 지금 보이는가"와 "누구에게 어느 자극 주파수를 줬는가"를 한곳에서 관리한다.

규칙
- 위치 정보가 stale_s 안에 갱신된 상대에게만 표시자를 띄운다.
- 한 화면에 함께 보이는 상대끼리는 서로 다른 자극 주파수를 준다. 이미 표시 중인 주파수는 바꾸지 않는다.
- 위치 정보가 stale_s보다 오래 끊기면 표시자를 내리고, 후보에서 뺀다(잘못된 사람에게 명령이 가지 않게).
- 잠깐 가려졌다 돌아온 상대는 reserve_s 안이면 전과 같은 주파수를 다시 받는다.
- 표시자가 (다시) 변하기 시작한 시각을 기록한다. 판별기는 그 뒤의 뇌파만 써야 한다.

표는 보는 사람의 장치마다 따로 둔다. 같은 상대가 다른 사람의 화면에서는 다른 주파수로 보여도 된다.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass
class Peer:
    """화면에 표시될 수 있는 상대 사용자 한 명."""

    device_id: int
    last_update: float = -math.inf
    freq: float | None = None
    visible: bool = False            # 표시자를 띄우고 있는가
    modulating: bool = False         # 시각 자극이 변하고 있는가(판별 후보 자격)
    modulating_since: float = math.nan
    pos_deg: tuple[float, float] = (0.0, 0.0)  # 시야 중심 기준 (좌우, 상하) 각도
    area_deg2: float = 1.0           # 표시자가 차지하는 시야각 면적
    reserved_until: float = -math.inf
    holds: set = field(default_factory=set)  # 변조를 멈춘 이유들

    @property
    def eccentricity_deg(self) -> float:
        return math.hypot(*self.pos_deg)


class TargetTable:
    def __init__(self, freqs, stale_s: float = 0.5, pre_stale_s: float | None = None,
                 reserve_s: float = 2.0) -> None:
        self.freqs = tuple(float(f) for f in freqs)
        self.stale_s = stale_s
        self.pre_stale_s = pre_stale_s  # 두 단계 처리: 이 시간이 지나면 먼저 변조만 멈춘다
        self.reserve_s = reserve_s
        self.peers: dict[int, Peer] = {}

    # ---- 위치 정보 갱신
    def update_position(self, device_id: int, t: float, pos_deg: tuple[float, float] = (0.0, 0.0),
                        area_deg2: float = 1.0, valid: bool = True) -> list[tuple]:
        """valid=False(마커가 너무 작거나 식별 부호를 잘못 읽음)이면 갱신으로 치지 않는다."""
        if not valid:
            return []
        p = self.peers.setdefault(device_id, Peer(device_id))
        p.last_update, p.pos_deg, p.area_deg2 = t, pos_deg, area_deg2
        events = []
        if not p.visible:
            p.visible = True
            if p.freq is None:  # 보존해 둔 주파수가 없으면 새로 고른다
                p.freq = self._pick_free(p)
            p.reserved_until = -math.inf
            events.append(("shown", device_id, t))
        p.holds.discard("stale")
        self._sync(p, t)
        return events

    def tick(self, t: float) -> list[tuple]:
        """시간이 흐른 것을 반영한다. 추적이 끊긴 상대를 내리고 ('lost', 장치, 시각)을 돌려준다."""
        events = []
        for p in self.peers.values():
            age = t - p.last_update
            if p.visible:
                if age > self.stale_s:
                    p.visible = p.modulating = False
                    p.holds.discard("stale")
                    p.reserved_until = t + self.reserve_s
                    events.append(("lost", p.device_id, t))
                elif self.pre_stale_s is not None and age > self.pre_stale_s and "stale" not in p.holds:
                    p.holds.add("stale")
                    self._sync(p, t)
                    events.append(("paused", p.device_id, t))
            elif p.freq is not None and t >= p.reserved_until:
                p.freq = None  # 보존 시간이 지났다
        for p in self.peers.values():  # 주파수가 없어 기다리던 표시자에게 빈 주파수를 준다
            if p.visible and p.freq is None:
                p.freq = self._pick_free(p)
                if p.freq is not None:
                    self._sync(p, t)
                    events.append(("assigned", p.device_id, t))
        return events

    # ---- 변조 멈춤/재개(시야 중심 밖, 자극량 초과, 접촉 불량 등)
    def hold(self, device_id: int, reason: str, t: float) -> None:
        p = self.peers[device_id]
        p.holds.add(reason)
        self._sync(p, t)

    def release(self, device_id: int, reason: str, t: float) -> None:
        p = self.peers[device_id]
        p.holds.discard(reason)
        self._sync(p, t)

    def hold_all(self, reason: str, t: float) -> None:
        for d in list(self.peers):
            self.hold(d, reason, t)

    def release_all(self, reason: str, t: float) -> None:
        for d in list(self.peers):
            self.release(d, reason, t)

    # ---- 조회
    def candidates(self) -> list[tuple[float, int, float]]:
        """지금 표시되어 변하고 있는 표시자만: (자극 주파수, 장치, 변하기 시작한 시각)."""
        return [(p.freq, p.device_id, p.modulating_since) for p in self.peers.values() if p.modulating]

    def device_for(self, freq: float) -> int | None:
        for p in self.peers.values():
            if p.modulating and p.freq == freq:
                return p.device_id
        return None

    def is_visible(self, device_id: int) -> bool:
        p = self.peers.get(device_id)
        return bool(p and p.visible)

    def mapping(self) -> list[dict]:
        """대응 정보: 상대 장치와 자극 주파수."""
        return [{"device_id": p.device_id, "freq": p.freq, "visible": p.visible, "modulating": p.modulating}
                for p in self.peers.values() if p.freq is not None]

    # ---- 내부
    def _sync(self, p: Peer, t: float) -> None:
        want = p.visible and p.freq is not None and not p.holds
        if want and not p.modulating:
            p.modulating, p.modulating_since = True, t  # (다시) 변하기 시작한 시각
        elif not want and p.modulating:
            p.modulating = False

    def _pick_free(self, p: Peer) -> float | None:
        used = {q.freq for q in self.peers.values() if q is not p and q.freq is not None}
        free = [f for f in self.freqs if f not in used]
        if not free:
            return None
        near = [q for q in self.peers.values() if q is not p and q.visible and q.freq is not None]
        if not near:
            return free[0]
        # 화면에서 가장 가까운 표시자의 주파수와 가장 멀리 떨어진 것을 고른다
        q = min(near, key=lambda r: math.dist(r.pos_deg, p.pos_deg))
        return max(free, key=lambda f: abs(f - q.freq))


@dataclass
class DwellSelector:
    """대체 선택 방식: 머리 방향 중심선 가까이에 일정 시간 머문 상대를 고른다.

    광과민성 위험이 있거나 전극 접촉이 오래 나쁠 때 깜빡임 없이 쓴다.
    """

    max_angle_deg: float = 10.0
    dwell_s: float = 1.0
    _dev: int | None = field(default=None, init=False)
    _since: float = field(default=0.0, init=False)

    def update(self, t: float, table: TargetTable) -> int | None:
        near = [(p.eccentricity_deg, p.device_id) for p in table.peers.values()
                if p.visible and p.eccentricity_deg <= self.max_angle_deg]
        dev = min(near)[1] if near else None
        if dev != self._dev:
            self._dev, self._since = dev, t
            return None
        if dev is not None and t - self._since >= self.dwell_s:
            return dev
        return None

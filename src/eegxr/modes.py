"""화면 전환: 손을 쓰지 않고 바깥이 보이는 화면(AR)과 몰입 화면(VR, 드론 FPV)을 오간다.

두 손이 조종기나 컨트롤러에 묶여 있을 때를 위한 것이다. 전환 입력은 세 가지이고, 모두 이 저장소의 다른 모듈이 만든다.
- 턱: 두 번 연달아 힘주기(ClenchPattern). 한 번 힘주기는 사람 선택의 확정에 그대로 쓴다.
- 고개: 좌우로 갸웃 기울이기(motion의 "tilt"). FPV에서 머리의 좌우·상하 회전은 카메라를 움직이는 데 쓰이므로
  전환에 쓰지 않는다. 기울이는 축은 2축 카메라 받침대에 쓰이지 않는다.
- 뇌파: 화면 구석의 전환 표시자를 일정 시간 바라보기(GazeDwell), 눈 감기(confirm.Sustained + alpha_ratio).

실제 기록으로 잰 결과(docs/results/README.md 3절)에 따라 기본값을 정했다.
- 턱 두 번: 295번 중 99.3% 전환, 의도하지 않은 전환은 141.6분에 2번. 들어가기와 나가기에 모두 쓴다.
- 고개 기울이기: 80.8% 인식, VR 영상을 보는 8시간 동안 14번 잘못 인식(끄덕임 96번, 가로젓기 281번). 나가기에만 쓴다.
- 표시자 응시(2초): 72.4% 전환, 1시간에 3.8번 잘못 전환. 눈 감기: 5초 안 인식 43%. 둘은 골라서 켜는 입력이다.

규칙(ModeSwitch)
1. 나가기(몰입 -> 바깥)는 여러 입력으로 되고, 들어가기(바깥 -> 몰입)는 가장 믿을 만한 입력으로만 된다.
   바깥을 보게 되는 전환은 잘못 일어나도 덜 위험하고, 바깥이 가려지는 전환은 잘못 일어나면 위험하기 때문이다.
2. 들어가기는 전극 접촉이 좋고, FPV라면 영상이 제때 오고 있을 때만 된다.
3. FPV 영상이 끊기면 입력이 없어도 바깥 화면으로 돌아간다. 영상이 돌아오기 전에는 다시 들어갈 수 없다.
4. FPV에서 나갈 때는 드론에 '제자리 유지'를 요청하는 사건을 함께 낸다. 실제 조종 명령은 이 모듈이 만들지 않는다.
5. 전환 직후 잠깐은 입력을 받지 않는다(한 번의 동작이 두 번 전환되지 않게).
6. 접촉이 나쁜 동안에는 전극에서 나온 입력(턱, 뇌파)을 받지 않는다. 고개 입력과 버튼은 받는다.
7. FPV로 비행하는 중의 눈 감기는 전환 입력이 아니다. 조종자가 화면을 보지 않는 것으로 보고 경고와 정지 요청만 낸다.
"""
from __future__ import annotations

from dataclasses import dataclass, field

AR, VR, FPV = "ar", "vr", "fpv"   # AR = 바깥이 보이는 화면(기본 상태)
ELECTRODE_INPUTS = ("double_clench", "gaze_dwell", "eyes_closed")  # 뇌파 전극에서 나오는 입력


@dataclass
class ClenchPattern:
    """턱 힘주기 '한 번'과 '두 번'을 가른다. confirm.ClenchDetector의 사건을 받아 다시 사건을 낸다.

    매 구간마다 update(t, 그 구간의 검출기 사건들)를 부른다. 사건이 없어도 불러야 시간이 흐른다.
    내는 사건
    - ("onset", t): 첫 수축이 시작됐다. 사람 선택에서는 이때 판별 결과를 고정한다.
    - ("single", t, 길이): 한 번으로 정해졌다. 첫 수축이 끝나고 pair_gap_s가 지나도록 두 번째가 시작되지 않았다.
    - ("double", t, 길이): 두 번째 수축도 확정으로 판정됐다. 화면 전환 입력이다.
    - ("reject", t, 이유): 확정으로 볼 수축이 없었다.
    한 번인지 두 번인지 정해질 때까지 사람 선택의 명령은 미뤄진다(최대 pair_gap_s).
    """

    pair_gap_s: float = 0.6   # 첫 수축이 끝난 뒤 이 시간 안에 두 번째 수축이 '시작'돼야 두 번으로 본다
    _state: str = field(default="idle", init=False)   # idle / first / gap / second / cool
    _t_mark: float = field(default=0.0, init=False)
    _dur: float = field(default=0.0, init=False)

    @property
    def busy(self) -> bool:
        """수축을 판정하는 중인가(이 동안에는 판별 결과가 고정돼 있어야 한다)."""
        return self._state in ("first", "gap", "second")

    def update(self, t: float, events=()) -> list[tuple]:
        out: list[tuple] = []
        for ev in events:
            kind = ev[0]
            if self._state == "idle":
                if kind == "onset":
                    self._state = "first"
                    out.append(("onset", ev[1]))
            elif self._state == "first":
                if kind == "confirm":
                    self._state, self._t_mark, self._dur = "gap", ev[1], ev[2]
                elif kind in ("release", "reject"):
                    self._state = "idle"
                    out.append(("reject", ev[1], ev[2]))
            elif self._state == "gap":
                if kind == "onset":
                    self._state = "second"
            elif self._state == "second":
                if kind == "confirm":
                    self._state, self._t_mark = "cool", ev[1]
                    out.append(("double", ev[1], ev[2]))
                elif kind in ("release", "reject"):  # 확정으로 볼 수축은 첫 번째 하나뿐이다
                    self._state = "idle"
                    out.append(("single", ev[1], self._dur))
        if self._state == "gap" and t - self._t_mark > self.pair_gap_s:
            self._state = "idle"
            out.append(("single", t, self._dur))
        elif self._state == "cool" and t - self._t_mark > self.pair_gap_s:
            self._state = "idle"   # 두 번 직후에 이어진 수축은 받지 않는다
        return out


@dataclass
class GazeDwell:
    """판별 결과가 전환 표시자를 가리키는 창이 dwell_s 동안 끊기지 않고 이어지면 한 번 True.

    근육을 쓰지 않는 전환 입력이다. 전환 표시자는 추적표(TargetTable)에 '항상 보이는 가짜 장치'로 올려
    사람 표시자와 같이 판별한다. 넣는 값은 selector.last_decision(가장 최근 창의 확실한 판별 결과)이다.
    선택 상태(selector.selected)를 넣으면 안 된다. 선택 상태는 근거가 끊겨도 몇 초 유지되므로,
    한 번 잘못 켜지면 머무름 시간을 그대로 채워 버린다(실제 뇌파 재생에서 확인하고 고쳤다).
    """

    target: int
    dwell_s: float = 2.0
    _since: float | None = field(default=None, init=False)
    _fired: bool = field(default=False, init=False)

    def update(self, t: float, decided: int | None) -> bool:
        if decided != self.target:
            self._since, self._fired = None, False
            return False
        if self._since is None:
            self._since = t
        if not self._fired and t - self._since >= self.dwell_s:
            self._fired = True
            return True
        return False


@dataclass
class ModeSwitch:
    """화면 상태 기계. on_input()과 tick()이 사건 목록을 돌려준다.

    사건
    - ("switch", t, 이전, 이후, 이유): 화면이 바뀌었다. 이유는 입력 이름이거나 "feed-lost"다.
    - ("request", t, "hold"): 드론에 제자리 유지를 요청한다.
    - ("warning", t, 내용): 화면에 알릴 것.
    - ("ignored", t, 입력, 이유): 받지 않은 입력.
    """

    immersive: str = VR                          # 들어갈 몰입 화면: VR 또는 FPV
    mode: str = AR
    enter_inputs: tuple = ("double_clench",)
    exit_inputs: tuple = ("double_clench", "tilt", "button")   # 골라서 더할 수 있는 것: "gaze_dwell", "eyes_closed"
    refractory_s: float = 1.5                    # 전환 직후 입력을 받지 않는 시간
    stale_feed_s: float = 0.5                    # FPV 영상이 이 시간 넘게 새로 오지 않으면 끊긴 것으로 본다
    log: list = field(default_factory=list)
    _last_switch: float = field(default=float("-inf"), init=False)
    _last_frame: float | None = field(default=None, init=False)
    _contact_ok: bool = field(default=True, init=False)

    # ---- 바깥에서 알려 주는 상태
    def on_quality(self, t: float, state: str) -> None:
        """전극 접촉 품질(quality.QualityGate의 결과). "ok"가 아니면 전극 입력을 받지 않는다."""
        self._contact_ok = state == "ok"

    def on_frame(self, t: float) -> None:
        """FPV 영상의 새 프레임이 도착했다."""
        self._last_frame = t

    def feed_fresh(self, t: float) -> bool:
        return self._last_frame is not None and t - self._last_frame <= self.stale_feed_s

    # ---- 시간 진행: 끊긴 영상에서 돌아오기
    def tick(self, t: float) -> list[tuple]:
        if self.mode == FPV and not self.feed_fresh(t):
            return self._switch(t, AR, "feed-lost")
        return []

    # ---- 전환 입력
    def on_input(self, t: float, kind: str) -> list[tuple]:
        if kind in ELECTRODE_INPUTS and not self._contact_ok:
            return self._ignore(t, kind, "contact")
        if self.mode == FPV and kind == "eyes_closed":  # 비행 중 눈 감기는 전환이 아니라 경고다
            out = [("warning", t, "eyes-closed"), ("request", t, "hold")]
            self.log += out
            return out
        if t - self._last_switch < self.refractory_s:
            return self._ignore(t, kind, "refractory")
        if self.mode == AR:
            if kind not in self.enter_inputs:
                return self._ignore(t, kind, "not-an-enter-input")
            if self.immersive == FPV and not self.feed_fresh(t):
                return self._ignore(t, kind, "no-feed")
            return self._switch(t, self.immersive, kind)
        if kind not in self.exit_inputs:
            return self._ignore(t, kind, "not-an-exit-input")
        return self._switch(t, AR, kind)

    # ---- 내부
    def _switch(self, t: float, to: str, reason: str) -> list[tuple]:
        out = [("switch", t, self.mode, to, reason)]
        if self.mode == FPV:
            out.append(("request", t, "hold"))
        self.mode, self._last_switch = to, t
        self.log += out
        return out

    def _ignore(self, t: float, kind: str, why: str) -> list[tuple]:
        out = [("ignored", t, kind, why)]
        self.log += out
        return out


def dispatch_clench(events, selector=None, switch: ModeSwitch | None = None) -> list[tuple]:
    """ClenchPattern의 사건을 사람 선택과 화면 전환으로 나눠 보낸다.

    한 번 = 선택된 사람에게 명령(selector.on_clench("confirm")), 두 번 = 화면 전환(명령은 보내지 않는다).
    돌려주는 것: ("command", t, Command)와 화면 전환 쪽 사건들.
    """
    out: list[tuple] = []
    for e in events:
        if e[0] == "onset":
            if selector is not None:
                selector.on_clench("onset", e[1])
        elif e[0] == "single":
            if selector is not None:
                cmd = selector.on_clench("confirm", e[1], e[2])
                if cmd is not None:
                    out.append(("command", e[1], cmd))
        elif e[0] == "double":
            if selector is not None:
                selector.on_clench("reject", e[1], "double")
            if switch is not None:
                out += switch.on_input(e[1], "double_clench")
        elif selector is not None:
            selector.on_clench("reject", e[1], *e[2:])
    return out

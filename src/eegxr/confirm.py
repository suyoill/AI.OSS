"""턱 힘주기로 선택을 확정하기: 뇌파 전극의 높은 주파수 대역으로 근육 수축을 검출한다.

별도 근전도 센서 없이, 뇌파를 재는 그 전극의 30~90Hz 신호 세기를 본다.
- 세기가 제1 임계값을 넘으면 '수축 시작'이다. 이때 판별 결과를 고정해야 한다(selector 참고).
- 확인 시간 안에 더 높은 제2 임계값을 넘지 못하면 작은 잡음으로 보고 고정을 바로 푼다.
- 세기가 임계값을 넘은 지속 시간이 하한~상한 안일 때만 확정 입력이다.
  너무 짧으면 순간 잡음, 너무 길면 말하기·씹기로 본다.
- 좌우 전극을 따로 넣으면 양쪽 모두 넘어야 한다(한쪽만 크면 전극 흔들림).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.signal import butter, iirnotch, sosfilt, tf2sos


def band_rms(x: np.ndarray, fs: float, band: tuple[float, float] = (30.0, 90.0),
             notch_hz: float | None = 50.0, hop_s: float = 0.05, notch_q: float = 5.0
             ) -> tuple[np.ndarray, np.ndarray]:
    """짧은 구간마다 대역 신호 세기(RMS). 인과 필터만 쓴다.

    x: (channels, samples). 결과: (구간 끝 시각 (n,), 세기 (n, channels))
    전원 주파수는 넓은 노치(notch_q=5, 폭 약 10Hz)로 뺀다. 좁은 노치는 센 수축 뒤에 오래 울려서
    지속 시간이 실제보다 길게 재진다(재생 실험에서 확인하고 고쳤다).
    """
    hi = min(band[1], 0.45 * fs)
    y = sosfilt(butter(4, [band[0], hi], btype="bandpass", fs=fs, output="sos"), x, axis=1)
    if notch_hz and notch_hz < fs / 2:
        y = sosfilt(tf2sos(*iirnotch(notch_hz, notch_q, fs=fs)), y, axis=1)
    hop = max(1, int(round(hop_s * fs)))
    n = y.shape[1] // hop
    seg = y[:, :n * hop].reshape(y.shape[0], n, hop)
    rms = np.sqrt((seg ** 2).mean(axis=2)).T
    return (np.arange(1, n + 1) * hop) / fs, rms


@dataclass
class ClenchDetector:
    """근육 수축 검출기. update()에 시각과 세기를 차례로 넣으면 사건 목록을 돌려준다.

    사건: ("onset", t) 수축 시작 / ("release", t, "weak") 확인 시간 안에 제2 임계값 미달
          ("confirm", t, 지속시간) 확정 입력 / ("reject", t, 이유) 확정 아님
    """

    k_on: float = 3.0        # 제1 임계값: 평소 세기의 몇 배
    k_confirm: float = 5.0   # 제2 임계값
    verify_s: float = 0.3    # 확인 시간
    min_s: float = 0.15
    max_s: float = 0.6
    k_off_ratio: float = 0.6  # 끝 판정은 제1 임계값의 이 비율 아래로 내려갈 때(떨림 방지)
    baseline_tau_s: float = 5.0
    baseline: np.ndarray | None = None  # 평소 세기. 비워 두면 처음 값에서 시작해 계속 갱신한다
    _state: str = field(default="idle", init=False)
    _t_on: float = field(default=0.0, init=False)
    _strong: bool = field(default=False, init=False)
    _last_t: float | None = field(default=None, init=False)

    def update(self, t: float, *levels: float) -> list[tuple]:
        lv = np.asarray(levels, dtype=float)
        if self.baseline is None:
            self.baseline = lv.copy()
        dt = 0.0 if self._last_t is None else t - self._last_t
        self._last_t = t
        r = float(np.min(lv / np.maximum(self.baseline, 1e-12)))  # 모든 입력이 넘어야 한다
        events: list[tuple] = []
        if self._state == "idle":
            if r > self.k_on:
                self._state, self._t_on, self._strong = "active", t, r > self.k_confirm
                events.append(("onset", t))
            else:  # 수축이 없는 구간에서만 평소 세기를 갱신한다
                a = min(1.0, dt / self.baseline_tau_s)
                self.baseline = (1 - a) * self.baseline + a * lv
        elif self._state == "active":
            dur = t - self._t_on
            if r > self.k_confirm:
                self._strong = True
            if not self._strong and dur > self.verify_s:
                events.append(("release", t, "weak"))
                self._state = "wait"
            elif r <= self.k_on * self.k_off_ratio:
                if self._strong and self.min_s <= dur <= self.max_s:
                    events.append(("confirm", t, dur))
                else:
                    why = "weak" if not self._strong else ("short" if dur < self.min_s else "long")
                    events.append(("reject", t, why))
                self._state = "idle"
            elif dur > self.max_s:
                events.append(("reject", t, "long"))
                self._state = "wait"
        elif r <= self.k_on * self.k_off_ratio:  # wait: 세기가 내려갈 때까지 기다린다
            self._state = "idle"
        return events


@dataclass
class Sustained:
    """값이 임계값 이상인 상태가 hold_s 동안 이어지면 True (예: 눈 감기 알파파로 선택 취소)."""

    threshold: float
    hold_s: float = 1.0
    _since: float | None = field(default=None, init=False)

    def update(self, t: float, value: float) -> bool:
        if value < self.threshold:
            self._since = None
            return False
        if self._since is None:
            self._since = t
        return t - self._since >= self.hold_s


def alpha_ratio(x: np.ndarray, fs: float) -> float:
    """후두부 창에서 알파 대역(8~13Hz) 세기 / 4~30Hz 세기. 눈을 감으면 커진다."""
    spec = np.abs(np.fft.rfft(x - x.mean(axis=1, keepdims=True), axis=1)) ** 2
    f = np.fft.rfftfreq(x.shape[1], 1 / fs)
    alpha = spec[:, (f >= 8) & (f <= 13)].sum()
    total = spec[:, (f >= 4) & (f <= 30)].sum()
    return float(alpha / (total + 1e-12))

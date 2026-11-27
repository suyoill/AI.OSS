"""전극 접촉 품질: 뇌파를 믿을 수 없을 때는 판별을 보류하고 깜빡임도 멈춘다.

지표(하나 이상 사용)
- 전극 이탈 검출 신호: ADS1299 상태 워드의 LOFF_STATP / LOFF_STATN 비트
- 전원 주파수(50Hz 또는 60Hz) 잡음의 세기
- 신호 진폭(너무 크거나, 아예 변하지 않거나)

접촉이 나쁘면 HOLD(판별 보류 + 표시자 변조 중단, 표시자는 그대로 보임),
나쁜 상태가 fallback_s 이상 이어지면 FALLBACK(머리 방향과 머무름 시간으로 고르는 대체 선택 방식)이다.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

OK, HOLD, FALLBACK = "ok", "hold", "fallback"


def lead_off_channels(status_word: int, n_channels: int = 8) -> np.ndarray:
    """ADS1299 24비트 상태 워드에서 전극이 떨어진 채널을 찾는다.

    상태 워드 = 1100 + LOFF_STATP[8] + LOFF_STATN[8] + GPIO[4]
    """
    statp = (status_word >> 12) & 0xFF
    statn = (status_word >> 4) & 0xFF
    bits = statp | statn
    return np.array([(bits >> ch) & 1 for ch in range(n_channels)], dtype=bool)


def line_noise_ratio(x: np.ndarray, fs: float, line_hz: float = 50.0) -> np.ndarray:
    """채널별 (전원 주파수 +-1Hz 세기) / (1~40Hz 세기). 접촉이 나쁘면 커진다."""
    spec = np.abs(np.fft.rfft(x - x.mean(axis=1, keepdims=True), axis=1)) ** 2
    f = np.fft.rfftfreq(x.shape[1], 1 / fs)
    line = spec[:, (f >= line_hz - 1) & (f <= line_hz + 1)].sum(axis=1)
    eeg = spec[:, (f >= 1) & (f <= 40)].sum(axis=1)
    return line / (eeg + 1e-12)


@dataclass
class QualityGate:
    max_line_ratio: float = 5.0
    max_abs_uv: float = 200.0
    min_std_uv: float = 0.1       # 이보다 작으면 신호가 죽은 것으로 본다
    max_bad_channels: int = 2     # 이보다 많은 채널이 나쁘면 접촉 불량
    fallback_s: float = 5.0
    line_hz: float = 50.0
    _bad_since: float | None = field(default=None, init=False)

    def bad_channels(self, x: np.ndarray, fs: float, status_word: int | None = None) -> np.ndarray:
        """x: (channels, samples) µV. 나쁜 채널 표시."""
        bad = ~np.isfinite(x).all(axis=1)
        x = np.nan_to_num(x)
        bad |= np.abs(x - x.mean(axis=1, keepdims=True)).max(axis=1) > self.max_abs_uv
        bad |= x.std(axis=1) < self.min_std_uv
        bad |= line_noise_ratio(x, fs, self.line_hz) > self.max_line_ratio
        if status_word is not None:
            bad |= lead_off_channels(status_word, x.shape[0])
        return bad

    def update(self, t: float, x: np.ndarray, fs: float, status_word: int | None = None) -> str:
        if self.bad_channels(x, fs, status_word).sum() <= self.max_bad_channels:
            self._bad_since = None
            return OK
        if self._bad_since is None:
            self._bad_since = t
        return FALLBACK if t - self._bad_since >= self.fallback_s else HOLD

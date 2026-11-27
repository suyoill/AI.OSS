"""시험용 SSVEP 합성 뇌파.

실제 뇌파를 흉내 낸 것이 아니라, 파이프라인이 맞게 도는지 확인하려고 만든 신호다.
성능 수치는 실제 공개 데이터로만 판단한다(docs/results 참고).

구성
- 배경: 채널마다 1/f(핑크) 잡음 + 모든 채널에 공통으로 섞이는 핑크 잡음
- 알파파: 8~12Hz 대역 잡음, 후두부에 크게 실림(휴식 상태 오선택의 원인)
- SSVEP: 자극 주파수와 고조파의 사인파, 후두부 채널에 크게 실림
- SNR: Oz 채널에서 SSVEP 분산 / 배경(핑크+알파) 분산을 dB로 나타낸 값
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.signal import butter, sosfiltfilt

DEFAULT_CHANNELS = ("Fp1", "Fp2", "Fz", "PO3", "PO4", "O1", "Oz", "O2")

# 채널별 SSVEP·알파 세기(후두부일수록 크다)
_OCCIPITAL_WEIGHT = {
    "Oz": 1.0, "O1": 0.9, "O2": 0.9, "POz": 0.85, "PO3": 0.7, "PO4": 0.7,
    "PO7": 0.6, "PO8": 0.6, "Pz": 0.4, "Fz": 0.15, "Fp1": 0.05, "Fp2": 0.05,
}


def pink_noise(rng: np.random.Generator, n_channels: int, n_samples: int) -> np.ndarray:
    """분산 1로 맞춘 1/f 잡음. 결과 (n_channels, n_samples)."""
    white = rng.standard_normal((n_channels, n_samples))
    spec = np.fft.rfft(white, axis=1)
    f = np.arange(spec.shape[1], dtype=float)
    f[0] = 1.0
    spec /= np.sqrt(f)
    x = np.fft.irfft(spec, n=n_samples, axis=1)
    x -= x.mean(axis=1, keepdims=True)
    x /= x.std(axis=1, keepdims=True) + 1e-12
    return x


@dataclass
class SsvepSynth:
    fs: float = 250.0
    channels: tuple[str, ...] = DEFAULT_CHANNELS
    harmonic_amplitudes: tuple[float, ...] = (1.0, 0.5, 0.25)
    latency_s: float = 0.14
    alpha_ratio: float = 0.6  # Oz에서 알파 분산 / 핑크 분산
    common_ratio: float = 0.5  # 공통 잡음 비율
    seed: int | None = None
    _rng: np.random.Generator = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._rng = np.random.default_rng(self.seed)
        self._weights = np.array([_OCCIPITAL_WEIGHT.get(c, 0.3) for c in self.channels])
        self._alpha_sos = butter(4, [8.0, 12.0], btype="bandpass", fs=self.fs, output="sos")

    @property
    def n_channels(self) -> int:
        return len(self.channels)

    def background(self, n_samples: int) -> np.ndarray:
        rng = self._rng
        indiv = pink_noise(rng, self.n_channels, n_samples)
        common = pink_noise(rng, 1, n_samples)
        bg = np.sqrt(1 - self.common_ratio) * indiv + np.sqrt(self.common_ratio) * common
        alpha = sosfiltfilt(self._alpha_sos, rng.standard_normal(n_samples))
        alpha /= alpha.std() + 1e-12
        bg = bg + np.sqrt(self.alpha_ratio) * self._weights[:, None] * alpha[None, :]
        return bg

    def ssvep(self, freq: float, n_samples: int, phase: float | None = None) -> np.ndarray:
        t = np.arange(n_samples) / self.fs
        phi0 = self._rng.uniform(0, 2 * np.pi) if phase is None else phase
        s = np.zeros(n_samples)
        for h, amp in enumerate(self.harmonic_amplitudes, start=1):
            s += amp * np.sin(2 * np.pi * h * freq * (t - self.latency_s) + h * phi0)
        return self._weights[:, None] * s[None, :]

    def trial(self, freq: float | None, duration_s: float, snr_db: float,
              scale_uv: float = 10.0) -> np.ndarray:
        """한 시행. freq가 None이면 휴식(자극 없음). 결과 (n_channels, n_samples) µV."""
        n = int(round(duration_s * self.fs))
        bg = self.background(n)
        ref = self.channels.index("Oz") if "Oz" in self.channels else int(np.argmax(self._weights))
        x = bg
        if freq is not None:
            s = self.ssvep(freq, n)
            gain = np.sqrt(bg[ref].var() * 10 ** (snr_db / 10) / (s[ref].var() + 1e-12))
            x = bg + gain * s
        return scale_uv * x


def emg_burst(rng: np.random.Generator, n_channels: int, n_samples: int, fs: float,
              ramp_s: float = 0.04, common_ratio: float = 0.5) -> np.ndarray:
    """합성 근전도(턱 힘주기 흉내): 20Hz 이상 광대역 잡음에 부드러운 시작·끝을 준 것. 평탄부 RMS 1.

    실제 근전도를 잰 것이 아니다. 근육 수축이 판별에 주는 영향을 '크기를 바꿔 가며' 보려고 만든 신호다.
    """
    hi = min(110.0, 0.45 * fs)
    sos = butter(4, [20.0, hi], btype="bandpass", fs=fs, output="sos")
    pad = int(fs)
    raw = rng.standard_normal((n_channels + 1, n_samples + 2 * pad))
    y = sosfiltfilt(sos, raw, axis=1)[:, pad:pad + n_samples]
    y /= y.std(axis=1, keepdims=True) + 1e-12
    x = np.sqrt(1 - common_ratio) * y[:n_channels] + np.sqrt(common_ratio) * y[n_channels:]
    env = np.ones(n_samples)
    r = max(1, min(int(ramp_s * fs), n_samples // 2))
    ramp = 0.5 * (1 - np.cos(np.pi * np.arange(r) / r))
    env[:r], env[-r:] = ramp, ramp[::-1]
    return x * env


def motion_artifact(rng: np.random.Generator, n_channels: int, n_samples: int, fs: float,
                    tau_s: float = 0.3) -> np.ndarray:
    """합성 전극 흔들림: 갑자기 어긋났다가 천천히 돌아오는 느린 파형 + 감쇠 진동. 최대 크기 약 1."""
    t = np.arange(n_samples) / fs
    f = rng.uniform(3.0, 8.0)
    shape = np.exp(-t / tau_s) * (0.6 + 0.4 * np.cos(2 * np.pi * f * t))
    r = max(1, int(0.02 * fs))
    shape[:r] *= np.linspace(0, 1, r)
    gains = rng.uniform(0.3, 1.0, n_channels) * rng.choice([-1.0, 1.0], n_channels)
    return gains[:, None] * shape[None, :]

"""SSVEP 판별: CCA, FBCCA, 그리고 선택 규칙.

참고
- CCA: Lin, Z. et al. (2006). Frequency recognition based on canonical correlation
  analysis for SSVEP-based BCIs. IEEE TBME 53(12).
- FBCCA: Chen, X. et al. (2015). Filter bank canonical correlation analysis for
  implementing a high-speed SSVEP-based brain-computer interface. J. Neural Eng. 12(4).
논문을 보고 직접 구현했다. 다른 저장소의 코드를 복사하지 않았다.

입력 X의 모양은 (n_channels, n_samples)다.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from scipy.signal import cheb1ord, cheby1, iirnotch, sosfiltfilt, tf2sos


def reference_signals(freq: float, fs: float, n_samples: int, n_harmonics: int) -> np.ndarray:
    """사인·코사인 기준 신호. 결과 (n_samples, 2 * n_harmonics)."""
    t = np.arange(n_samples) / fs
    cols = []
    for h in range(1, n_harmonics + 1):
        cols.append(np.sin(2 * np.pi * h * freq * t))
        cols.append(np.cos(2 * np.pi * h * freq * t))
    return np.stack(cols, axis=1)


def canonical_correlation(X: np.ndarray, Y: np.ndarray) -> float:
    """두 행렬(행=시점)의 첫 번째 정준 상관계수."""
    Xc = X - X.mean(axis=0)
    Yc = Y - Y.mean(axis=0)
    qx, _ = np.linalg.qr(Xc)
    qy, _ = np.linalg.qr(Yc)
    s = np.linalg.svd(qx.T @ qy, compute_uv=False)
    return float(np.clip(s[0], 0.0, 1.0)) if s.size else 0.0


@lru_cache(maxsize=256)
def _refs(freqs: tuple[float, ...], fs: float, n_samples: int, n_harmonics: int) -> tuple[np.ndarray, ...]:
    return tuple(reference_signals(f, fs, n_samples, n_harmonics) for f in freqs)


@dataclass
class CCAClassifier:
    freqs: tuple[float, ...]
    fs: float
    n_harmonics: int = 4

    def __post_init__(self) -> None:
        self.freqs = tuple(float(f) for f in self.freqs)
        nyq = self.fs / 2
        # 나이퀴스트를 넘는 고조파는 쓰지 않는다
        self.n_harmonics = max(1, min(self.n_harmonics, int((nyq - 1) // max(self.freqs))))

    def scores(self, X: np.ndarray) -> np.ndarray:
        refs = _refs(self.freqs, self.fs, X.shape[1], self.n_harmonics)
        return np.array([canonical_correlation(X.T, Y) for Y in refs])

    def predict(self, X: np.ndarray) -> int:
        return int(np.argmax(self.scores(X)))


@dataclass
class FBCCAClassifier:
    """필터 뱅크 CCA. 하위 대역 m의 통과 대역은 [band_start + (m-1) x band_step, upper_hz].

    band_start를 주지 않으면 band_step과 같다(8, 16, 24, ... Hz에서 시작).
    자극 주파수가 높으면(예: 30Hz 이상) band_start를 가장 낮은 자극 주파수 바로 아래로 둔다.
    """

    freqs: tuple[float, ...]
    fs: float
    n_harmonics: int = 4
    n_bands: int = 5
    band_step: float = 8.0
    band_start: float | None = None
    upper_hz: float = 88.0
    a: float = 1.25
    b: float = 0.25
    notch_hz: float | None = None
    _sos: list = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.freqs = tuple(float(f) for f in self.freqs)
        nyq = self.fs / 2
        upper = min(self.upper_hz, nyq * 0.7)
        stop_hi = min(upper + 10.0, nyq * 0.95)
        self.n_harmonics = max(1, min(self.n_harmonics, int((nyq - 1) // max(self.freqs))))
        self._sos = []
        start = self.band_step if self.band_start is None else self.band_start
        for m in range(self.n_bands):
            lo = start + m * self.band_step
            if lo >= upper - 4:
                break
            wp = [lo, upper]
            ws = [max(lo - 2.0, 0.5), stop_hi]
            order, wn = cheb1ord(wp, ws, gpass=3, gstop=40, fs=self.fs)
            self._sos.append(cheby1(order, 0.5, wn, btype="bandpass", fs=self.fs, output="sos"))
        self.n_bands = len(self._sos)
        m = np.arange(1, self.n_bands + 1)
        self.weights = m ** (-self.a) + self.b
        self._notch = None
        if self.notch_hz:
            bn, an = iirnotch(self.notch_hz, 30.0, fs=self.fs)
            self._notch = tf2sos(bn, an)
        self._cca = CCAClassifier(self.freqs, self.fs, self.n_harmonics)

    def band_scores(self, X: np.ndarray) -> np.ndarray:
        """하위 대역별 상관계수. 결과 (n_bands, n_freqs)."""
        if self._notch is not None:
            X = sosfiltfilt(self._notch, X, axis=1)
        out = np.empty((self.n_bands, len(self.freqs)))
        for i, sos in enumerate(self._sos):
            Xf = sosfiltfilt(sos, X, axis=1)
            out[i] = self._cca.scores(Xf)
        return out

    def scores(self, X: np.ndarray) -> np.ndarray:
        rho = self.band_scores(X)
        return (self.weights[:, None] * rho ** 2).sum(axis=0)

    def predict(self, X: np.ndarray) -> int:
        return int(np.argmax(self.scores(X)))


def relative_margin(scores: np.ndarray) -> float:
    """(1위 - 2위) / 1위. 1위가 확실할수록 1에 가깝다."""
    s = np.sort(np.asarray(scores, dtype=float))[::-1]
    if s.size < 2 or s[0] <= 0:
        return 0.0
    return float((s[0] - s[1]) / s[0])


def confident(scores: np.ndarray, margin: float = 0.0, min_score: float = 0.0) -> bool:
    """최고 점수가 min_score 이상이고 1·2위 상대 차이가 margin 이상인가."""
    s = np.asarray(scores, dtype=float)
    return bool(s.max() >= min_score and relative_margin(s) >= margin)


@dataclass
class SelectionRule:
    """확실한 판별이 연속 n번 같은 표적일 때만 선택한다.

    확실하다 = 최고 점수가 min_score 이상이고, 1·2위 상대 차이가 margin 이상.
    기준을 못 넘거나 표적이 바뀌면 세던 횟수를 처음부터 다시 센다.
    선택한 뒤에도 처음부터 다시 센다.
    """

    margin: float = 0.1
    n_consecutive: int = 2
    min_score: float = 0.0
    _candidate: int | None = field(default=None, init=False)
    _count: int = field(default=0, init=False)

    def reset(self) -> None:
        self._candidate, self._count = None, 0

    def update(self, scores: np.ndarray) -> int | None:
        top = int(np.argmax(scores))
        if not confident(scores, self.margin, self.min_score):
            self.reset()
            return None
        if top == self._candidate:
            self._count += 1
        else:
            self._candidate, self._count = top, 1
        if self._count >= self.n_consecutive:
            self.reset()
            return top
        return None

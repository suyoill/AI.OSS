"""보정 기록으로 학습하는 SSVEP 판별: 공분산 행렬과 리만 거리(MDM).

FBCCA(ssvep.py)는 학습이 필요 없지만, '아무것도 보지 않는 상태'를 점수 임계값으로만 가려낸다.
여기서는 사용자가 한 번 보정한 기록으로 상태(휴식, 각 자극 주파수)마다 대표 공분산 행렬을 구해 두고,
새 창의 공분산이 어느 대표에 가장 가까운지로 판별한다. 휴식도 하나의 상태로 학습한다.

방법
1. 뇌파를 자극 주파수마다 좁은 대역(f ± half_band)으로 거른 뒤 이어 붙인다(채널 수 x 주파수 수 줄).
2. 창마다 그 신호의 공분산 행렬을 구한다. 대각 쪽으로 조금 줄여 양의 정부호를 보장하고,
   대각합으로 나눠 전체 크기(전극 접촉에 따라 달라지는 값)를 없앤다.
3. 상태별 리만 평균을 구해 두고, 새 행렬은 리만 거리가 가장 가까운 상태로 판별한다.

참고
- Kalunga, E. K. et al. (2016). Online SSVEP-based BCI using Riemannian geometry. Neurocomputing 191.
- Barachant, A. et al. (2012). Multiclass brain-computer interface classification by Riemannian geometry.
  IEEE TBME 59(4).
- Moakher, M. (2005). A differential geometric approach to the geometric mean of symmetric
  positive-definite matrices. SIAM J. Matrix Anal. Appl. 26(3).
논문을 보고 직접 구현했다. 다른 저장소의 코드를 복사하지 않았다.

행렬의 모양은 (d, d), 여러 개면 (n, d, d)다.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.signal import butter, sosfilt, sosfiltfilt


def band_filters(freqs, fs: float, half_band: float = 1.0, order: int = 4) -> list[np.ndarray]:
    """자극 주파수마다 f ± half_band를 통과시키는 필터."""
    return [butter(order, [f - half_band, f + half_band], btype="bandpass", fs=fs, output="sos") for f in freqs]


def stack_bands(x: np.ndarray, filters) -> np.ndarray:
    """x: (채널, 표본) -> (채널 x 주파수 수, 표본). 앞뒤로 거르므로(zero-phase) 기록 분석용이다."""
    return np.concatenate([sosfiltfilt(s, x, axis=1) for s in filters], axis=0)


def covariance(z: np.ndarray, shrink: float = 0.1, normalize: bool = True) -> np.ndarray:
    """z: (줄, 표본)의 공분산. shrink만큼 대각 행렬 쪽으로 줄이고, normalize면 대각합을 줄 수로 맞춘다."""
    z = z - z.mean(axis=1, keepdims=True)
    return regularize(z @ z.T / z.shape[1], shrink, normalize)


def regularize(c: np.ndarray, shrink: float = 0.1, normalize: bool = True) -> np.ndarray:
    """공분산 행렬(들)을 대각 쪽으로 줄이고 크기를 맞춘다."""
    c = np.asarray(c, dtype=float)
    d = c.shape[-1]
    mu = np.trace(c, axis1=-2, axis2=-1)[..., None, None] / d
    out = (1.0 - shrink) * c + shrink * mu * np.eye(d)
    return out / mu if normalize else out


def _apply(c: np.ndarray, fn) -> np.ndarray:
    """대칭 행렬(들)의 고윳값에 함수를 적용한다."""
    w, v = np.linalg.eigh(c)
    return (v * fn(w)[..., None, :]) @ np.swapaxes(v, -1, -2)


def _whitener(m: np.ndarray) -> np.ndarray:
    return _apply(m, lambda w: 1.0 / np.sqrt(w))


def distance(a: np.ndarray, b: np.ndarray) -> float:
    """두 양의 정부호 행렬 사이의 리만 거리. 같은 변환을 양쪽에 해도 값이 변하지 않는다."""
    wa = _whitener(a)
    w = np.linalg.eigvalsh(wa @ b @ wa)
    return float(np.sqrt(np.sum(np.log(w) ** 2)))


def mean(mats: np.ndarray, tol: float = 1e-9, max_iter: int = 100) -> np.ndarray:
    """리만 평균(거리 제곱의 합이 가장 작은 행렬). 산술 평균에서 시작해 되풀이로 구한다."""
    mats = np.asarray(mats, dtype=float)
    m = mats.mean(axis=0)
    for _ in range(max_iter):
        s = _apply(m, np.sqrt)
        si = _whitener(m)
        t = _apply(si @ mats @ si, np.log).mean(axis=0)
        m = s @ _apply(t, np.exp) @ s
        if np.linalg.norm(t) < tol:
            break
    return m


@dataclass
class MDM:
    """상태별 리만 평균까지의 거리로 판별한다(minimum distance to mean)."""

    classes_: list = field(default_factory=list)
    means_: np.ndarray | None = None
    _white: np.ndarray | None = field(default=None, repr=False)

    def fit(self, covs: np.ndarray, labels) -> "MDM":
        covs = np.asarray(covs, dtype=float)
        labels = np.asarray(labels)
        self.classes_ = sorted(set(labels.tolist()))
        self.means_ = np.stack([mean(covs[labels == c]) for c in self.classes_])
        self._white = _whitener(self.means_)
        return self

    def distances(self, covs: np.ndarray) -> np.ndarray:
        """각 상태의 평균까지의 거리. covs가 (d, d)면 (상태 수,), (n, d, d)면 (n, 상태 수)."""
        covs = np.asarray(covs, dtype=float)
        single = covs.ndim == 2
        c = covs[None] if single else covs
        out = np.empty((c.shape[0], len(self.classes_)))
        for k, w in enumerate(self._white):
            ev = np.linalg.eigvalsh(w @ c @ w)
            out[:, k] = np.sqrt(np.sum(np.log(ev) ** 2, axis=1))
        return out[0] if single else out

    def predict(self, covs: np.ndarray, allowed=None):
        """가장 가까운 상태. allowed를 주면 그 상태들 가운데서만 고른다(가려진 사람의 주파수를 뺄 때)."""
        d = self.distances(covs)
        keep = [i for i, c in enumerate(self.classes_) if allowed is None or c in allowed]
        idx = np.asarray(keep)[np.argmin(d[..., keep], axis=-1)]
        return self.classes_[int(idx)] if np.ndim(idx) == 0 else [self.classes_[int(i)] for i in idx]


def margin_scores(d: np.ndarray, rest_index: int = 0) -> np.ndarray:
    """거리 -> 선택기에 넘길 점수: (휴식까지의 거리)² - (그 주파수까지의 거리)².

    0보다 크면 휴식보다 그 주파수에 가깝다는 뜻이고, 가장 큰 것이 가장 가까운 주파수다.
    후보에서 빠진 주파수의 점수는 선택기가 쓰지 않으므로, 남은 후보와 휴식만으로 판별하게 된다.
    """
    d2 = np.asarray(d, dtype=float) ** 2
    return np.delete(d2[..., [rest_index]] - d2, rest_index, axis=-1)


class StreamCov:
    """연속 뇌파에서 창마다 공분산을 낸다. 실시간에서는 미래 표본을 쓸 수 없으므로 인과 필터를 이어서 쓴다."""

    def __init__(self, fs: float, n_channels: int, freqs, window_s: float = 2.0, half_band: float = 1.0,
                 order: int = 4) -> None:
        self.fs = fs
        self.n_win = int(round(window_s * fs))
        self._sos = band_filters(freqs, fs, half_band, order)
        self._zi = [np.zeros((s.shape[0], n_channels, 2)) for s in self._sos]
        self._chunks: list[np.ndarray] = []
        self._gap_chunks: list[np.ndarray] = []
        self._z: np.ndarray | None = None
        self._gap_cum: np.ndarray | None = None
        self._last = np.zeros(n_channels)
        self.n_samples = 0

    def push(self, chunk: np.ndarray) -> None:
        """chunk: (채널, n). 결측(NaN)은 직전 값으로 메우고 그 자리를 기억한다."""
        x = np.array(chunk, dtype=float)
        gap = ~np.isfinite(x).all(axis=0)
        if gap.any():
            for i in np.flatnonzero(gap):
                x[:, i] = self._last if i == 0 else x[:, i - 1]
        self._last = x[:, -1].copy()
        bands = []
        for b, sos in enumerate(self._sos):
            y, self._zi[b] = sosfilt(sos, x, axis=1, zi=self._zi[b])
            bands.append(y)
        self._chunks.append(np.concatenate(bands, axis=0))
        self._gap_chunks.append(gap)
        self.n_samples += x.shape[1]
        self._z = None

    def _cat(self) -> None:
        if self._z is None:
            self._z = np.concatenate(self._chunks, axis=1)
            self._chunks = [self._z]
            g = np.concatenate(self._gap_chunks)
            self._gap_chunks = [g]
            self._gap_cum = np.concatenate([[0], np.cumsum(g)])

    def window_clean(self, end: int | None = None) -> bool:
        """창 안에 결측을 메운 자리가 없는가."""
        end = self.n_samples if end is None else end
        a = end - self.n_win
        if a < 0:
            return False
        self._cat()
        return bool(self._gap_cum[end] - self._gap_cum[a] == 0)

    def raw_cov(self, end: int | None = None) -> np.ndarray | None:
        """창 [end - n_win, end)의 공분산(줄이기·크기 맞추기 전). 표본이 모자라면 None."""
        end = self.n_samples if end is None else end
        a = end - self.n_win
        if a < 0:
            return None
        self._cat()
        z = self._z[:, a:end]
        z = z - z.mean(axis=1, keepdims=True)
        return z @ z.T / z.shape[1]

    def cov(self, end: int | None = None, shrink: float = 0.1, normalize: bool = True) -> np.ndarray | None:
        c = self.raw_cov(end)
        return None if c is None else regularize(c, shrink, normalize)

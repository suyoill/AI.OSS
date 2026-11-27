"""연속 뇌파용 FBCCA 점수 계산기: 후보 주파수만 골라 점수를 낸다.

ssvep.FBCCAClassifier는 창마다 앞뒤로 거르는(zero-phase) 필터를 쓴다. 실시간에서는 미래 표본을 쓸 수 없으므로
여기서는 같은 필터 뱅크를 인과(causal) 필터로 흐름에 이어서 적용하고, 창마다 CCA만 계산한다.

- push(chunk): 새 표본을 넣는다. 결측(NaN)은 직전 값으로 메우고 그 자리를 기억한다.
- scores(freqs, end): 끝이 end번째 표본인 창에서, 주어진 주파수들의 점수만 계산한다.
  후보 집합이 바뀌어도(사람이 가려지거나 돌아와도) 필터를 다시 만들 필요가 없다.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import sosfilt

from .ssvep import FBCCAClassifier, reference_signals


class StreamScorer:
    def __init__(self, fs: float, n_channels: int, window_s: float = 2.0, notch_hz: float | None = None,
                 n_harmonics: int = 4, **fbcca_kwargs) -> None:
        design = FBCCAClassifier(freqs=(10.0,), fs=fs, notch_hz=notch_hz, **fbcca_kwargs)  # 필터 설계만 빌린다
        self.fs = fs
        self.n_win = int(round(window_s * fs))
        self.n_harmonics = n_harmonics
        self.weights = design.weights
        self._sos = design._sos
        self._notch = design._notch
        self._zi_notch = None if self._notch is None else np.zeros((self._notch.shape[0], n_channels, 2))
        self._zi = [np.zeros((s.shape[0], n_channels, 2)) for s in self._sos]
        self._chunks: list[list[np.ndarray]] = [[] for _ in self._sos]
        self._gap_chunks: list[np.ndarray] = []
        self._bands: list[np.ndarray] | None = None
        self._gap_cum: np.ndarray | None = None
        self._last = np.zeros(n_channels)
        self._qy: dict[float, np.ndarray] = {}
        self.n_samples = 0

    def push(self, chunk: np.ndarray) -> None:
        """chunk: (channels, n) µV."""
        x = np.array(chunk, dtype=float)
        gap = ~np.isfinite(x).all(axis=0)
        if gap.any():  # 결측은 직전 값으로 메운다(필터가 NaN으로 망가지지 않게)
            for i in np.flatnonzero(gap):
                x[:, i] = self._last if i == 0 else x[:, i - 1]
        self._last = x[:, -1].copy()
        if self._notch is not None:
            x, self._zi_notch = sosfilt(self._notch, x, axis=1, zi=self._zi_notch)
        for b, sos in enumerate(self._sos):
            y, self._zi[b] = sosfilt(sos, x, axis=1, zi=self._zi[b])
            self._chunks[b].append(y.T)
        self._gap_chunks.append(gap)
        self.n_samples += x.shape[1]
        self._bands = None

    def _cat(self) -> None:
        if self._bands is None:
            self._bands = [np.concatenate(c, axis=0) for c in self._chunks]
            self._chunks = [[b] for b in self._bands]
            g = np.concatenate(self._gap_chunks)
            self._gap_chunks = [g]
            self._gap_cum = np.concatenate([[0], np.cumsum(g)])

    def window_clean(self, end: int | None = None) -> bool:
        """창 안에 결측을 메운 자리가 없는가."""
        self._cat()
        end = self.n_samples if end is None else end
        a = end - self.n_win
        return a >= 0 and self._gap_cum[end] - self._gap_cum[a] == 0

    def _ref_q(self, freq: float) -> np.ndarray:
        q = self._qy.get(freq)
        if q is None:
            h = max(1, min(self.n_harmonics, int((self.fs / 2 - 1) // freq)))
            y = reference_signals(freq, self.fs, self.n_win, h)
            q, _ = np.linalg.qr(y - y.mean(axis=0))
            self._qy[freq] = q
        return q

    def scores(self, freqs, end: int | None = None) -> np.ndarray:
        """창 [end - n_win, end)에서 freqs 각각의 FBCCA 점수. 표본이 모자라면 0."""
        self._cat()
        end = self.n_samples if end is None else end
        a = end - self.n_win
        out = np.zeros(len(freqs))
        if a < 0 or not len(freqs):
            return out
        qys = [self._ref_q(float(f)) for f in freqs]
        for w, band in zip(self.weights, self._bands):
            x = band[a:end]
            qx, _ = np.linalg.qr(x - x.mean(axis=0))
            for i, qy in enumerate(qys):
                s = np.linalg.svd(qx.T @ qy, compute_uv=False)
                out[i] += w * min(float(s[0]), 1.0) ** 2
        return out

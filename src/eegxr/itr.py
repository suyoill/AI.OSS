"""정보 전송률(ITR). Wolpaw, J. R. et al. (2002) 식."""
from __future__ import annotations

import math


def bits_per_selection(n_classes: int, accuracy: float) -> float:
    n, p = n_classes, accuracy
    if n < 2:
        raise ValueError("표적은 2개 이상이어야 한다")
    if not 0.0 <= p <= 1.0:
        raise ValueError("정확도는 0~1")
    if p <= 1.0 / n:
        return 0.0
    if p == 1.0:
        return math.log2(n)
    return math.log2(n) + p * math.log2(p) + (1 - p) * math.log2((1 - p) / (n - 1))


def itr_bits_per_min(n_classes: int, accuracy: float, seconds_per_selection: float) -> float:
    if seconds_per_selection <= 0:
        raise ValueError("선택 시간은 0보다 커야 한다")
    return bits_per_selection(n_classes, accuracy) * 60.0 / seconds_per_selection

"""Lab Streaming Layer(LSL)로 내보내기. pylsl이 없으면 쓰지 않는다.

시각은 LSL이 정한다(push_chunk 시점의 local_clock). 장치 시각과의 보정은 이 모듈에서 하지 않는다.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

try:  # pylsl은 선택 사항이다
    import pylsl
except Exception:  # pragma: no cover - pylsl이나 liblsl이 없는 환경
    pylsl = None


def available() -> bool:
    return pylsl is not None


class LslWriter:
    def __init__(self, name: str, channels: Sequence[str], fs: float, source_id: str,
                 stream_type: str = "EEG") -> None:
        if pylsl is None:
            raise RuntimeError("pylsl을 쓸 수 없다")
        info = pylsl.StreamInfo(name, stream_type, len(channels), fs, pylsl.cf_float32, source_id)
        chans = info.desc().append_child("channels")
        for c in channels:
            ch = chans.append_child("channel")
            ch.append_child_value("label", c)
            ch.append_child_value("unit", "microvolts")
            ch.append_child_value("type", stream_type)
        self.outlet = pylsl.StreamOutlet(info, chunk_size=5, max_buffered=60)

    def push(self, data: np.ndarray) -> None:
        """data (n_channels, n). 빠진 샘플(NaN)도 그대로 보내 샘플 위치를 지킨다."""
        self.outlet.push_chunk(np.ascontiguousarray(data.T, dtype=np.float32))

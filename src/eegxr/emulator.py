"""보드 에뮬레이터: 보드가 없어도 실제 보드와 같은 UDP 패킷을 만든다.

- SignalSource: 다음 n개 샘플(µV)을 돌려주는 신호원
- BoardEmulator: 신호를 24비트 코드로 바꿔 패킷으로 묶는다
- LossyLink: 패킷 손실·중복·순서 뒤바뀜을 일부러 넣는다(무선 구간 흉내)
- send_udp: 패킷을 UDP로 보낸다
"""
from __future__ import annotations

import socket
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field

import numpy as np

from . import packet as pk

SignalSource = Callable[[int], np.ndarray]  # n -> (n_channels, n) µV


def noise_source(n_channels: int = 8, rms_uv: float = 10.0, seed: int | None = None) -> SignalSource:
    rng = np.random.default_rng(seed)

    def source(n: int) -> np.ndarray:
        return rng.normal(0.0, rms_uv, size=(n_channels, n))

    return source


def sine_source(freq: float, amp_uv: float = 50.0, n_channels: int = 8, fs: float = 250.0) -> SignalSource:
    """모든 채널에 같은 사인파. 연속해서 불러도 위상이 이어진다."""
    state = {"t": 0}

    def source(n: int) -> np.ndarray:
        t = (state["t"] + np.arange(n)) / fs
        state["t"] += n
        return np.tile(amp_uv * np.sin(2 * np.pi * freq * t), (n_channels, 1))

    return source


@dataclass
class BoardEmulator:
    source: SignalSource
    n_channels: int = 8
    fs: float = 250.0
    samples_per_packet: int = 5
    device_id: int = 1
    boot_id: int = 1
    vref: float = 4.5
    gain: int = 12
    flags: int = 0
    config_id: int = 0
    _next_sample: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        if self.n_channels % pk.CHANNELS_PER_CHIP:
            raise ValueError("채널 수는 8의 배수")

    def next_packet(self, t0_us: int | None = None) -> bytes:
        n = self.samples_per_packet
        uv = self.source(n)
        codes = pk.microvolts_to_codes(uv.T, self.vref, self.gain)
        chips = self.n_channels // pk.CHANNELS_PER_CHIP
        status = np.full((n, chips), 0xC00000, dtype=np.uint32)  # ADS1299 상태 워드 머리 1100
        if t0_us is None:
            t0_us = int(round(self._next_sample * 1e6 / self.fs))
        p = pk.Packet(self.device_id, self.boot_id, self._next_sample, t0_us, codes, status,
                      self.flags, self.config_id)
        self._next_sample += n
        return pk.encode(p)

    def packets(self, n_packets: int) -> Iterator[bytes]:
        for _ in range(n_packets):
            yield self.next_packet()

    def reboot(self, new_boot_id: int) -> None:
        self.boot_id = new_boot_id
        self._next_sample = 0


@dataclass
class LinkStats:
    sent: int = 0
    dropped: int = 0
    duplicated: int = 0
    reordered: int = 0
    dropped_samples: int = 0
    dropped_first_samples: list[int] = field(default_factory=list)


def header_fields(data: bytes) -> tuple[int, int]:
    """(first_sample, sample_count)를 헤더에서 바로 읽는다."""
    return int.from_bytes(data[10:14], "big"), data[23]


@dataclass
class LossyLink:
    """무선 구간 흉내: 확률에 따라 패킷을 버리거나 두 번 보내거나 다음 것과 순서를 바꾼다."""

    loss: float = 0.0
    duplicate: float = 0.0
    reorder: float = 0.0
    seed: int | None = None
    stats: LinkStats = field(default_factory=LinkStats)

    def apply(self, packets: Iterable[bytes]) -> Iterator[bytes]:
        rng = np.random.default_rng(self.seed)
        held: list[bytes] | None = None
        for data in packets:
            if rng.random() < self.loss:
                first, count = header_fields(data)
                self.stats.dropped += 1
                self.stats.dropped_samples += count
                self.stats.dropped_first_samples.append(first)
                continue
            out = [data]
            if rng.random() < self.duplicate:
                self.stats.duplicated += 1
                out.append(data)
            if held is None and rng.random() < self.reorder:
                held = out  # 다음 패킷 뒤로 보낸다
                self.stats.reordered += 1
                continue
            for o in out:
                self.stats.sent += 1
                yield o
            if held is not None:
                for o in held:
                    self.stats.sent += 1
                    yield o
                held = None
        for o in held or []:
            self.stats.sent += 1
            yield o


def send_udp(packets: Iterable[bytes], host: str, port: int, *, realtime_fs: float | None = None,
             samples_per_packet: int = 5) -> int:
    """패킷을 UDP로 보낸다. realtime_fs를 주면 실제 샘플 속도에 맞춰 천천히 보낸다."""
    sent = 0
    period = samples_per_packet / realtime_fs if realtime_fs else 0.0
    start = time.perf_counter()
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        for i, data in enumerate(packets):
            if period:
                wait = start + i * period - time.perf_counter()
                if wait > 0:
                    time.sleep(wait)
            sock.sendto(data, (host, port))
            sent += 1
    return sent

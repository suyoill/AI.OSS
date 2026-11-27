"""패킷 수신: 중복·순서 뒤바뀜을 정리하고, 빠진 샘플을 세고 NaN으로 남긴다.

샘플 번호(first_sample)가 기준이다. 장치 ID나 재부팅 ID가 바뀌면 새 흐름으로 본다.
빠진 구간을 건너뛰어 이어 붙이지 않는다. 뒤 처리에서 결측을 알 수 있게 NaN으로 채운다.
"""
from __future__ import annotations

import socket
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from . import packet as pk


@dataclass
class ReceiverStats:
    packets: int = 0
    bad: int = 0
    duplicates: int = 0
    late_dropped: int = 0
    gaps: int = 0
    missing_samples: int = 0
    reboots: int = 0
    samples_out: int = 0

    @property
    def loss_ratio(self) -> float:
        total = self.samples_out
        return self.missing_samples / total if total else 0.0


@dataclass
class Chunk:
    first_sample: int
    data: np.ndarray  # (n_channels, n) µV, 빠진 샘플은 NaN
    t0_us: int | None  # 장치 시각(빠진 구간이면 None)


@dataclass
class StreamAssembler:
    n_channels: int = 8
    max_reorder_packets: int = 4
    vref: float = 4.5
    gain: int = 12
    stats: ReceiverStats = field(default_factory=ReceiverStats)
    _key: tuple[int, int] | None = field(default=None, init=False)
    _expected: int | None = field(default=None, init=False)
    _pending: dict = field(default_factory=dict, init=False)
    _recent: deque = field(default_factory=lambda: deque(maxlen=256), init=False)

    def push(self, data: bytes) -> list[Chunk]:
        self.stats.packets += 1
        try:
            p = pk.decode(data)
        except pk.PacketError:
            self.stats.bad += 1
            return []
        if p.codes.shape[1] != self.n_channels:
            self.stats.bad += 1
            return []

        out: list[Chunk] = []
        key = (p.device_id, p.boot_id)
        if self._key is not None and key != self._key:
            out += self.flush()
            self.stats.reboots += 1
            self._expected = None
            self._recent.clear()
        self._key = key
        if self._expected is None:
            self._expected = p.first_sample

        if p.first_sample < self._expected:
            if p.first_sample in self._recent:
                self.stats.duplicates += 1
            else:
                self.stats.late_dropped += 1
            return out
        if p.first_sample in self._pending:
            self.stats.duplicates += 1
            return out
        self._pending[p.first_sample] = p
        out += self._release()
        return out

    def _emit_packet(self, p: pk.Packet) -> Chunk:
        uv = pk.codes_to_microvolts(p.codes, self.vref, self.gain).T
        self._recent.append(p.first_sample)
        self._expected = p.first_sample + p.sample_count
        self.stats.samples_out += p.sample_count
        return Chunk(p.first_sample, uv, p.t0_us)

    def _emit_gap(self, n: int) -> Chunk:
        start = self._expected
        self.stats.gaps += 1
        self.stats.missing_samples += n
        self.stats.samples_out += n
        self._expected = start + n
        return Chunk(start, np.full((self.n_channels, n), np.nan), None)

    def _release(self) -> list[Chunk]:
        out: list[Chunk] = []
        while True:
            while self._expected in self._pending:
                out.append(self._emit_packet(self._pending.pop(self._expected)))
            if len(self._pending) <= self.max_reorder_packets:
                return out
            nxt = min(self._pending)
            out.append(self._emit_gap(nxt - self._expected))

    def flush(self) -> list[Chunk]:
        """남은 패킷을 내보낸다. 중간에 빈 곳은 결측으로 처리한다."""
        out: list[Chunk] = []
        while self._pending:
            nxt = min(self._pending)
            if nxt > self._expected:
                out.append(self._emit_gap(nxt - self._expected))
            out.append(self._emit_packet(self._pending.pop(nxt)))
        return out


@dataclass
class UdpReceiver:
    assembler: StreamAssembler
    host: str = "127.0.0.1"
    port: int = 0
    timeout_s: float = 0.2
    _sock: socket.socket | None = field(default=None, init=False)

    def open(self) -> int:
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 20)
        self._sock.bind((self.host, self.port))
        self._sock.settimeout(self.timeout_s)
        self.port = self._sock.getsockname()[1]
        return self.port

    def close(self) -> None:
        if self._sock is not None:
            self._sock.close()
            self._sock = None

    def __enter__(self) -> "UdpReceiver":
        self.open()
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def run(self, on_chunk: Callable[[Chunk, float], None], *, duration_s: float | None = None,
            idle_stop_s: float | None = 1.0) -> None:
        """패킷을 받아 정리된 조각마다 on_chunk(조각, 받은 시각 perf_counter)를 부른다."""
        assert self._sock is not None, "open()을 먼저 부른다"
        start = last = time.perf_counter()
        while True:
            now = time.perf_counter()
            if duration_s is not None and now - start >= duration_s:
                break
            if idle_stop_s is not None and now - last >= idle_stop_s:
                break
            try:
                data, _ = self._sock.recvfrom(2048)
            except socket.timeout:
                continue
            last = time.perf_counter()
            for chunk in self.assembler.push(data):
                on_chunk(chunk, last)
        for chunk in self.assembler.flush():
            on_chunk(chunk, time.perf_counter())

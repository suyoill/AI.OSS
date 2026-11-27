"""보드(ADS1299 + ESP32-S3)와 노트북 사이의 UDP 패킷 형식.

모든 값은 네트워크 바이트 순서(big-endian)다.

헤더 26바이트
    magic(2) version(1) flags(1) device_id(2) boot_id(4) first_sample(4)
    t0_us(8) chip_count(1) sample_count(1) config_id(2)

본문
    샘플마다, 칩마다: 상태 3바이트 + 채널 8개 x 24비트(3바이트) = 27바이트

예) 칩 1개, 5샘플: 26 + 5 x 27 = 161바이트 / 칩 2개, 5샘플: 26 + 5 x 54 = 296바이트
"""
from __future__ import annotations

import struct
from dataclasses import dataclass

import numpy as np

MAGIC = 0x4558  # "EX"
VERSION = 1
HEADER = struct.Struct(">HBBHIIQBBH")
HEADER_SIZE = HEADER.size  # 26
CHANNELS_PER_CHIP = 8
BYTES_PER_CHIP_SAMPLE = 3 + CHANNELS_PER_CHIP * 3  # 27

FLAG_TEST_SIGNAL = 0x01  # 내부 시험 신호로 측정한 값

assert HEADER_SIZE == 26


class PacketError(ValueError):
    """형식이 맞지 않는 패킷."""


@dataclass(frozen=True)
class Packet:
    device_id: int
    boot_id: int
    first_sample: int
    t0_us: int
    codes: np.ndarray  # (n_samples, n_channels) int32, 24비트 부호 있는 값
    status: np.ndarray  # (n_samples, chip_count) uint32, 칩 상태 24비트
    flags: int = 0
    config_id: int = 0

    @property
    def chip_count(self) -> int:
        return self.codes.shape[1] // CHANNELS_PER_CHIP

    @property
    def sample_count(self) -> int:
        return self.codes.shape[0]


def packet_size(chip_count: int, sample_count: int) -> int:
    return HEADER_SIZE + sample_count * chip_count * BYTES_PER_CHIP_SAMPLE


def _to_int24_bytes(values: np.ndarray) -> np.ndarray:
    """int32 배열을 24비트 2의 보수 big-endian 바이트로 바꾼다. 결과 (..., 3) uint8."""
    v = np.asarray(values, dtype=np.int64)
    if np.any(v < -(1 << 23)) or np.any(v > (1 << 23) - 1):
        raise PacketError("24비트 범위를 벗어난 값")
    u = (v & 0xFFFFFF).astype(np.uint32)
    return np.stack([(u >> 16) & 0xFF, (u >> 8) & 0xFF, u & 0xFF], axis=-1).astype(np.uint8)


def _to_uint24_bytes(values: np.ndarray) -> np.ndarray:
    """0~0xFFFFFF 값을 24비트 big-endian 바이트로 바꾼다(칩 상태용)."""
    u = np.asarray(values, dtype=np.int64)
    if np.any(u < 0) or np.any(u > 0xFFFFFF):
        raise PacketError("상태 값이 24비트 범위를 벗어났다")
    u = u.astype(np.uint32)
    return np.stack([(u >> 16) & 0xFF, (u >> 8) & 0xFF, u & 0xFF], axis=-1).astype(np.uint8)


def _from_uint24_bytes(b: np.ndarray) -> np.ndarray:
    b = b.astype(np.uint32)
    return (b[..., 0] << 16) | (b[..., 1] << 8) | b[..., 2]


def _from_int24_bytes(b: np.ndarray) -> np.ndarray:
    """(..., 3) uint8 big-endian 24비트를 부호 있는 int32로 바꾼다."""
    v = _from_uint24_bytes(b).astype(np.int32)
    return np.where(v & 0x800000, v - (1 << 24), v).astype(np.int32)


def encode(p: Packet) -> bytes:
    n_samples, n_channels = p.codes.shape
    if n_channels % CHANNELS_PER_CHIP:
        raise PacketError("채널 수는 8의 배수여야 한다")
    chips = n_channels // CHANNELS_PER_CHIP
    if p.status.shape != (n_samples, chips):
        raise PacketError("상태 배열 크기가 맞지 않다")
    if not (0 < n_samples < 256 and 0 < chips < 256):
        raise PacketError("샘플 수 또는 칩 수가 범위를 벗어났다")

    header = HEADER.pack(MAGIC, VERSION, p.flags, p.device_id, p.boot_id,
                         p.first_sample & 0xFFFFFFFF, p.t0_us, chips, n_samples, p.config_id)
    codes = p.codes.reshape(n_samples, chips, CHANNELS_PER_CHIP)
    body = np.concatenate([
        _to_uint24_bytes(p.status)[:, :, None, :],
        _to_int24_bytes(codes),
    ], axis=2)  # (samples, chips, 9, 3)
    return header + body.tobytes()


def decode(data: bytes) -> Packet:
    if len(data) < HEADER_SIZE:
        raise PacketError("헤더보다 짧다")
    (magic, version, flags, device_id, boot_id, first_sample, t0_us,
     chips, n_samples, config_id) = HEADER.unpack_from(data)
    if magic != MAGIC:
        raise PacketError(f"magic 불일치: {magic:#06x}")
    if version != VERSION:
        raise PacketError(f"지원하지 않는 버전: {version}")
    if chips == 0 or n_samples == 0:
        raise PacketError("칩 수나 샘플 수가 0이다")
    if len(data) != packet_size(chips, n_samples):
        raise PacketError(f"길이 불일치: {len(data)} != {packet_size(chips, n_samples)}")

    body = np.frombuffer(data, dtype=np.uint8, offset=HEADER_SIZE)
    body = body.reshape(n_samples, chips, 1 + CHANNELS_PER_CHIP, 3)
    status = _from_uint24_bytes(body[:, :, 0, :])
    codes = _from_int24_bytes(body[:, :, 1:, :]).reshape(n_samples, chips * CHANNELS_PER_CHIP)
    return Packet(device_id=device_id, boot_id=boot_id, first_sample=first_sample, t0_us=t0_us,
                  codes=codes, status=status.astype(np.uint32), flags=flags, config_id=config_id)


def lsb_microvolts(vref: float = 4.5, gain: int = 12) -> float:
    """ADS1299 1 LSB의 크기(µV). 입력 범위 ±vref/gain을 24비트로 나눈다."""
    return 2.0 * vref / gain / (1 << 24) * 1e6


def codes_to_microvolts(codes: np.ndarray, vref: float = 4.5, gain: int = 12) -> np.ndarray:
    return codes.astype(np.float64) * lsb_microvolts(vref, gain)


def microvolts_to_codes(uv: np.ndarray, vref: float = 4.5, gain: int = 12) -> np.ndarray:
    lsb = lsb_microvolts(vref, gain)
    return np.clip(np.round(np.asarray(uv) / lsb), -(1 << 23), (1 << 23) - 1).astype(np.int32)

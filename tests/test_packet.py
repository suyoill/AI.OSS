import numpy as np
import pytest

from eegxr import packet as pk


def make_packet(chips=1, n=5, first=0, seed=0):
    rng = np.random.default_rng(seed)
    codes = rng.integers(-(1 << 23), (1 << 23) - 1, size=(n, chips * 8), dtype=np.int64).astype(np.int32)
    status = np.full((n, chips), 0xC00000, dtype=np.uint32)
    return pk.Packet(device_id=7, boot_id=42, first_sample=first, t0_us=123456789, codes=codes,
                     status=status, flags=pk.FLAG_TEST_SIGNAL, config_id=3)


@pytest.mark.parametrize("chips,expected", [(1, 161), (2, 296)])
def test_packet_size_matches_spec(chips, expected):
    data = pk.encode(make_packet(chips=chips))
    assert len(data) == expected == pk.packet_size(chips, 5)


@pytest.mark.parametrize("chips", [1, 2])
def test_roundtrip(chips):
    p = make_packet(chips=chips)
    q = pk.decode(pk.encode(p))
    assert (q.device_id, q.boot_id, q.first_sample, q.t0_us, q.flags, q.config_id) == (7, 42, 0, 123456789, 1, 3)
    np.testing.assert_array_equal(q.codes, p.codes)
    np.testing.assert_array_equal(q.status, p.status)


def test_int24_edges():
    edges = np.array([[0, 1, -1, (1 << 23) - 1, -(1 << 23), 0x7FFFFF, -0x800000, 12345]], dtype=np.int32)
    p = pk.Packet(1, 1, 0, 0, edges, np.zeros((1, 1), dtype=np.uint32))
    np.testing.assert_array_equal(pk.decode(pk.encode(p)).codes, edges)


def test_out_of_range_rejected():
    bad = np.array([[1 << 23, 0, 0, 0, 0, 0, 0, 0]], dtype=np.int64)
    with pytest.raises(pk.PacketError):
        pk.encode(pk.Packet(1, 1, 0, 0, bad, np.zeros((1, 1), dtype=np.uint32)))


@pytest.mark.parametrize("mutate", ["magic", "version", "length"])
def test_bad_packets_rejected(mutate):
    data = bytearray(pk.encode(make_packet()))
    if mutate == "magic":
        data[0] ^= 0xFF
    elif mutate == "version":
        data[2] = 99
    else:
        data = data[:-1]
    with pytest.raises(pk.PacketError):
        pk.decode(bytes(data))


def test_microvolt_conversion():
    lsb = pk.lsb_microvolts(4.5, 12)
    assert lsb == pytest.approx(0.0447, abs=1e-4)
    uv = np.array([0.0, 100.0, -250.5])
    back = pk.codes_to_microvolts(pk.microvolts_to_codes(uv))
    np.testing.assert_allclose(back, uv, atol=lsb)

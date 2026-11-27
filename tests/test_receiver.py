import numpy as np
import pytest

from eegxr.emulator import BoardEmulator, LossyLink, header_fields, noise_source, sine_source
from eegxr.receiver import StreamAssembler


def collect(chunks):
    data = np.concatenate([c.data for c in chunks], axis=1) if chunks else np.empty((8, 0))
    return data


def run(packets, **kw):
    asm = StreamAssembler(**kw)
    chunks = []
    for d in packets:
        chunks += asm.push(d)
    chunks += asm.flush()
    return asm, chunks


def test_clean_stream_is_contiguous_and_exact():
    emu = BoardEmulator(sine_source(10.0, amp_uv=100.0))
    asm, chunks = run(emu.packets(200))
    x = collect(chunks)
    assert x.shape == (8, 1000)
    assert asm.stats.missing_samples == 0 and asm.stats.duplicates == 0
    t = np.arange(1000) / 250.0
    np.testing.assert_allclose(x[0], 100.0 * np.sin(2 * np.pi * 10 * t), atol=0.05)
    starts = [c.first_sample for c in chunks]
    assert starts == sorted(starts)


@pytest.mark.parametrize("loss", [0.001, 0.01, 0.05])
def test_detected_loss_equals_injected(loss):
    emu = BoardEmulator(noise_source(seed=1))
    link = LossyLink(loss=loss, duplicate=0.01, reorder=0.01, seed=2)
    sent = list(link.apply(emu.packets(20000)))
    asm, chunks = run(sent)
    last_first = max(header_fields(d)[0] for d in sent)
    # 마지막으로 받은 패킷 뒤에서 빠진 것은 받는 쪽이 알 수 없다
    inside = sum(5 for f in link.stats.dropped_first_samples if f < last_first)
    assert asm.stats.missing_samples == inside
    assert asm.stats.duplicates == link.stats.duplicated
    x = collect(chunks)
    assert np.isnan(x[0]).sum() == inside
    assert x.shape[1] == last_first + 5


def test_reorder_within_window_loses_nothing():
    emu = BoardEmulator(noise_source(seed=3))
    pkts = list(emu.packets(10))
    swapped = [pkts[0], pkts[2], pkts[1]] + pkts[3:]
    asm, chunks = run(swapped)
    assert asm.stats.missing_samples == 0
    assert collect(chunks).shape[1] == 50


def test_reboot_starts_new_stream():
    emu = BoardEmulator(noise_source(seed=4))
    first = list(emu.packets(4))
    emu.reboot(new_boot_id=2)
    second = list(emu.packets(4))
    asm, chunks = run(first + second)
    assert asm.stats.reboots == 1
    assert asm.stats.missing_samples == 0
    assert [c.first_sample for c in chunks] == [0, 5, 10, 15, 0, 5, 10, 15]


def test_garbage_is_counted_not_crashing():
    asm = StreamAssembler()
    assert asm.push(b"hello") == []
    assert asm.stats.bad == 1

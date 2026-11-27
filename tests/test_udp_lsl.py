"""이 PC 안(127.0.0.1)에서 UDP와 LSL을 실제로 돌려 본다."""
import threading

import numpy as np
import pytest

from eegxr import lsl_out
from eegxr.emulator import BoardEmulator, send_udp, sine_source
from eegxr.receiver import StreamAssembler, UdpReceiver


def test_udp_loopback_delivers_every_sample():
    emu = BoardEmulator(sine_source(10.0, amp_uv=50.0))
    got = []
    with UdpReceiver(StreamAssembler(), timeout_s=0.05) as rx:
        sender = threading.Thread(target=send_udp, args=(list(emu.packets(500)), "127.0.0.1", rx.port))
        sender.start()
        rx.run(lambda c, t: got.append(c), idle_stop_s=0.5)
        sender.join()
    x = np.concatenate([c.data for c in got], axis=1)
    assert x.shape == (8, 2500)
    assert rx.assembler.stats.missing_samples == 0


@pytest.mark.skipif(not lsl_out.available(), reason="pylsl 없음")
def test_lsl_roundtrip():
    pylsl = lsl_out.pylsl
    w = lsl_out.LslWriter("eegxr-test", [f"ch{i}" for i in range(8)], 250.0, "eegxr-test-src")
    streams = pylsl.resolve_byprop("source_id", "eegxr-test-src", timeout=5.0)
    assert streams, "LSL 스트림을 찾지 못했다"
    inlet = pylsl.StreamInlet(streams[0])
    inlet.open_stream(timeout=5.0)
    data = np.arange(8 * 50, dtype=np.float32).reshape(8, 50)
    data[3, 10] = np.nan
    w.push(data)
    got, stamps = [], []
    for _ in range(50):
        chunk, ts = inlet.pull_chunk(timeout=1.0)
        got += chunk
        stamps += ts
        if len(got) >= 50:
            break
    arr = np.array(got, dtype=np.float32).T
    assert arr.shape == (8, 50)
    np.testing.assert_array_equal(np.isnan(arr), np.isnan(data))
    np.testing.assert_array_equal(np.nan_to_num(arr), np.nan_to_num(data))

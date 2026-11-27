import math

from eegxr.tracking import DwellSelector, TargetTable

FREQS = (13.0, 17.0, 21.0)


def _table(**kw):
    return TargetTable(FREQS, stale_s=0.5, reserve_s=2.0, **kw)


def test_distinct_frequencies_and_existing_ones_never_change():
    tb = _table()
    for dev in (201, 202, 203):
        tb.update_position(dev, 0.0)
    assert sorted(p.freq for p in tb.peers.values()) == list(FREQS)
    before = {d: p.freq for d, p in tb.peers.items()}
    tb.update_position(204, 0.1)  # 남은 주파수가 없다: 표시는 하되 변하지 않는다
    assert tb.peers[204].visible and tb.peers[204].freq is None and not tb.peers[204].modulating
    assert {d: tb.peers[d].freq for d in before} == before
    assert len(tb.candidates()) == 3


def test_lost_peer_leaves_display_and_candidates():
    tb = _table()
    tb.update_position(201, 0.0)
    tb.update_position(202, 0.0)
    tb.update_position(202, 0.4)
    assert tb.tick(0.45) == []          # 아직 기준 시간 안
    ev = tb.tick(0.55)                  # 201은 0.5초 넘게 갱신이 없다
    assert ("lost", 201, 0.55) in ev
    assert not tb.is_visible(201)
    assert [d for _, d, _ in tb.candidates()] == [202]
    assert tb.device_for(13.0) is None


def test_returning_peer_keeps_frequency_and_restart_time_is_recorded():
    tb = _table()
    tb.update_position(201, 0.0)
    f = tb.peers[201].freq
    tb.tick(0.6)
    tb.update_position(202, 0.7)        # 보존 중인 주파수는 다른 사람에게 주지 않는다
    assert tb.peers[202].freq != f
    tb.update_position(201, 1.5)        # 보존 시간(2초) 안에 돌아옴
    assert tb.peers[201].freq == f
    assert tb.peers[201].modulating_since == 1.5


def test_reservation_expires_and_waiting_peer_gets_the_frequency():
    tb = TargetTable((13.0,), stale_s=0.5, reserve_s=1.0)
    tb.update_position(201, 0.0)
    tb.tick(0.6)                        # 201 사라짐, 13Hz 보존
    tb.update_position(202, 0.7)
    assert tb.peers[202].freq is None
    for t in (1.0, 1.3):
        tb.update_position(202, t)
        tb.tick(t)
    assert tb.peers[202].freq is None   # 아직 보존 중(1.6초까지)
    tb.update_position(202, 1.7)
    ev = tb.tick(1.7)
    assert ("assigned", 202, 1.7) in ev and tb.peers[202].freq == 13.0
    assert tb.peers[202].modulating_since == 1.7


def test_two_stage_loss_pauses_modulation_first():
    tb = _table(pre_stale_s=0.25)
    tb.update_position(201, 0.0)
    assert ("paused", 201, 0.3) in tb.tick(0.3)
    assert tb.is_visible(201) and tb.candidates() == []   # 보이지만 후보는 아니다
    tb.update_position(201, 0.4)
    assert tb.candidates()[0][2] == 0.4                   # 다시 변하기 시작한 시각


def test_invalid_detection_is_not_an_update():
    tb = _table()
    tb.update_position(201, 0.0)
    tb.update_position(201, 0.4, valid=False)             # 마커가 너무 작거나 잘못 읽힘
    assert ("lost", 201, 0.6) in tb.tick(0.6)


def test_each_viewer_has_an_independent_table():
    a, b = _table(), _table()
    a.update_position(201, 0.0)
    a.update_position(202, 0.0)
    b.update_position(202, 0.0)
    b.update_position(201, 0.0)
    assert a.peers[202].freq != b.peers[202].freq


def test_new_peer_gets_frequency_far_from_nearest_indicator():
    tb = TargetTable((9.0, 10.0, 12.86), stale_s=0.5)
    tb.update_position(201, 0.0, pos_deg=(0.0, 0.0))      # 9Hz
    tb.update_position(202, 0.0, pos_deg=(1.0, 0.0))
    assert tb.peers[202].freq == 12.86


def test_hold_and_release_change_candidates():
    tb = _table()
    tb.update_position(201, 0.0)
    tb.hold(201, "outside-center", 1.0)
    assert tb.candidates() == [] and tb.is_visible(201)
    tb.release(201, "outside-center", 2.0)
    assert tb.candidates() == [(13.0, 201, 2.0)]


def test_dwell_selector_picks_peer_near_head_direction():
    tb = _table()
    sel = DwellSelector(max_angle_deg=10.0, dwell_s=1.0)
    out = []
    for i in range(15):
        t = i * 0.1
        tb.update_position(201, t, pos_deg=(3.0, 0.0))
        tb.update_position(202, t, pos_deg=(25.0, 0.0))
        out.append(sel.update(t, tb))
    assert out[5] is None and out[-1] == 201
    assert math.isclose(tb.peers[202].eccentricity_deg, 25.0)

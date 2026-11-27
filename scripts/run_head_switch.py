"""고개 기울이기로 화면 전환: 실제 관성 센서 기록으로 확인한다.

1) EarSet(이어폰 관성 센서, 평가 참가자 20명): 기울이기 인식률, 첫 움직임부터 인식까지 걸린 시간,
   다른 활동 중의 오검출(1시간당). 규칙의 값은 run_earset_gestures.py가 보정 참가자 10명으로 정한 것을 그대로 쓴다.
   비교: 기울이기를 '세 번 이상 왕복'으로 요구했을 때.
2) 실제 에어팟 기록(headtrack-desktop): run_airpods_real.py의 결과에서 기울이기 오검출을 가져온다.
3) VR 헤드셋 기록(AVTrack360, 48명이 HTC Vive로 360도 영상을 본 8시간): VR을 쓰는 동안의 머리 움직임이
   끄덕임·가로젓기·기울이기로 잘못 잡히는 횟수. 이 기록은 0.1초 간격, 1도 단위라 거칠다.
   그래서 EarSet 기록을 같은 조건(0.1초, 1도)으로 거칠게 만들어, 그 조건에서 인식률이 얼마나 남는지도 함께 잰다.

사용법:
    python scripts/run_head_switch.py
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_earset_gestures as G  # noqa: E402
from eegxr.motion import HeadGestureDetector, was_moving_before  # noqa: E402

OUT = ROOT / "docs" / "results"
VR_DATA = ROOT / "data" / "avtrack360"
COARSE_STEP_S, COARSE_DEG = 0.1, 1.0   # AVTrack360 기록의 시간 간격과 각도 단위


def detect_timed(t, rates, params):
    """(인식된 시각, Gesture) 목록. 인식된 시각은 동작이 끝난 것으로 판정된 때다."""
    det = HeadGestureDetector(**params)
    out = []
    for i in range(t.size):
        for e in det.update(float(t[i]), rates[i, 0], rates[i, 1], rates[i, 2]):
            if e[0] == "gesture":
                out.append((float(e[1]), e[2]))
    out += [(float(t[-1]), e[2]) for e in det.flush(float(t[-1])) if e[0] == "gesture"]
    return out


def earset_variant(prep, params, gate_g):
    timed = {k: detect_timed(d["t"], d["rates"], params) for k, d in prep.items()}
    conf, neg, per = G.evaluate(prep, {k: [g for _, g in v] for k, v in timed.items()}, gate_g)
    latency = []   # 기울이기: 첫 움직임부터 인식까지
    for (pid, ear, act), v in timed.items():
        if act != "tilt":
            continue
        d = prep[(pid, ear, act)]
        gs = [(te, g) for te, g in v if not was_moving_before(d["t"], d["motion"], g.t_start, gate_g)]
        for a, b in d["bursts"]:
            hit = [(min(b, g.t_end) - max(a, g.t_start), te, g) for te, g in gs
                   if g.t_start < b + 0.2 and g.t_end > a - 0.2]
            if hit:
                _, te, g = max(hit, key=lambda h: h[0])
                if g.kind == "tilt":
                    latency.append(te - g.t_start)
    n = sum(conf["tilt"].values())
    by_wearer = [d["tilt"][0] / d["tilt"][1] for d in per.values() if d["tilt"][1]]
    seated_n = sum(neg[g][0]["tilt"] for g in G.SEATED)
    seated_min = sum(neg[g][1] for g in G.SEATED)
    return {
        "tilt_bursts": n, "tilt_recall": round(conf["tilt"]["tilt"] / n, 4), "tilt_confusion": dict(conf["tilt"]),
        "tilt_recall_by_wearer_mean_sd": [round(float(np.mean(by_wearer)), 4), round(float(np.std(by_wearer, ddof=1)), 4)],
        "time_from_first_move_to_recognition_s": {"median": round(float(np.median(latency)), 2),
                                                   "p90": round(float(np.percentile(latency, 90)), 2)},
        "false_tilt": {grp: {"count": int(neg[grp][0]["tilt"]), "minutes": round(neg[grp][1], 1),
                             "per_hour": round(60 * neg[grp][0]["tilt"] / neg[grp][1], 2) if neg[grp][1] else None}
                       for grp in G.NEG_GROUPS},
        "false_tilt_seated": {"count": int(seated_n), "minutes": round(seated_min, 1),
                              "per_hour": round(60 * seated_n / seated_min, 2)},
    }


def coarse(t, rates):
    """0.1초 간격, 1도 단위의 각도 기록으로 만들었다가 다시 각속도로 바꾼다(AVTrack360과 같은 조건)."""
    dt = np.clip(np.diff(t, prepend=t[0]), 0.0, 0.1)
    angle = np.degrees(np.cumsum(rates * dt[:, None], axis=0))
    grid = np.arange(t[0], t[-1], COARSE_STEP_S)
    q = np.round(angle[np.searchsorted(t, grid).clip(0, t.size - 1)] / COARSE_DEG) * COARSE_DEG
    return grid[1:], np.radians(np.diff(q, axis=0) / COARSE_STEP_S)


def coarse_check(prep, params):
    """EarSet의 고개 동작 기록을 거칠게 만들었을 때의 인식률(차단 없이)."""
    fine, rough = {}, {}
    prep_r = {}
    for k, d in prep.items():
        if k[2] not in G.GESTURES:
            continue
        fine[k] = [g for _, g in detect_timed(d["t"], d["rates"], params)]
        tr, rr = coarse(d["t"], d["rates"])
        prep_r[k] = {**d, "t": tr, "rates": rr}
        rough[k] = [g for _, g in detect_timed(tr, rr, params)]
    sub = {k: prep[k] for k in fine}
    return ({g: round(v, 4) for g, v in G.recall_of(G.evaluate(sub, fine, None)[0]).items()},
            {g: round(v, 4) for g, v in G.recall_of(G.evaluate(prep_r, rough, None)[0]).items()})


def vr_rates(samples):
    t = np.array([s["sec"] for s in samples], dtype=float)
    pitch = np.array([s["pitch"] for s in samples], dtype=float)
    roll = np.array([s["roll"] for s in samples], dtype=float)
    yaw = np.degrees(np.unwrap(np.radians([s["yaw"] for s in samples])))
    dt = np.diff(t)
    keep = dt > 1e-6
    cosp = np.cos(np.radians((pitch[1:] + pitch[:-1]) / 2))
    rates = np.radians(np.stack([np.diff(pitch), np.diff(roll), np.diff(yaw) * cosp], axis=1)[keep] / dt[keep, None])
    return t[1:][keep], rates


def vr_viewing(params_by_name):
    counts = {name: Counter() for name in params_by_name}
    people = {name: Counter() for name in params_by_name}
    seconds, n_videos, n_people = 0.0, 0, 0
    for path in sorted(VR_DATA.glob("*.json"), key=lambda p: int(p.stem)):
        data = json.loads(path.read_text(encoding="utf-8"))["data"]
        n_people += 1
        seen = {name: set() for name in params_by_name}
        for video in data:
            t, rates = vr_rates(video["pitch_yaw_roll_data_hmd"])
            if t.size < 20:
                continue
            seconds += float(t[-1] - t[0])
            n_videos += 1
            for name, params in params_by_name.items():
                for _, g in detect_timed(t, rates, params):
                    counts[name][g.kind] += 1
                    seen[name].add(g.kind)
        for name in params_by_name:
            people[name].update(seen[name])
    hours = seconds / 3600.0
    return {"people": n_people, "videos": n_videos, "hours": round(hours, 2),
            **{name: {"count": dict(counts[name]),
                      "per_hour": {k: round(counts[name][k] / hours, 2) for k in G.GESTURES},
                      "people_with_any": {k: people[name][k] for k in G.GESTURES}}
               for name in params_by_name}}


def main() -> int:
    gs_path, ap_path = OUT / "gesture_summary.json", OUT / "airpods_summary.json"
    if not (G.DATA.exists() and gs_path.exists() and ap_path.exists() and VR_DATA.exists()):
        print("먼저 download_earset.py, run_earset_gestures.py, run_airpods_real.py, download_avtrack360.py를 실행한다.")
        return 1
    earset = json.loads(gs_path.read_text(encoding="utf-8"))
    params, gate_g = earset["chosen_params"], earset["gate_g"]
    params3 = {**params, "min_moves": {**params["min_moves"], "tilt": 3}}
    variants = {"tilt_2_moves": params, "tilt_3_moves": params3}

    print("EarSet 평가 참가자 준비")
    prep = G.prepare(G.EarSet(G.DATA), G.TEST)
    summary = {"params_from_earset_calibration": params, "gate_g": gate_g,
               "earset": {name: earset_variant(prep, p, gate_g) for name, p in variants.items()}}
    fine, rough = coarse_check(prep, params)
    del prep

    ap = json.loads(ap_path.read_text(encoding="utf-8"))["test_sessions"]
    other = {k: v for k, v in ap.items() if k != "tilt_slow"}
    n, minutes = sum(v["tilt"] for v in other.values()), sum(v["minutes"] for v in other.values())
    summary["airpods"] = {"note": "기울이기 지시 구간을 뺀 나머지(한 사람, 11회)",
                          "false_tilt": {k: {"count": v["tilt"], "minutes": v["minutes"]} for k, v in other.items()},
                          "false_tilt_total": {"count": n, "minutes": round(minutes, 1), "per_hour": round(60 * n / minutes, 2)}}

    print("VR 시청 기록")
    summary["vr_viewing"] = {
        "data": "AVTrack360 (Fremerey et al. 2018), HTC Vive, 360도 영상 시청, 0.1초 간격·1도 단위",
        **vr_viewing(variants),
        "coarse_check_on_earset": {"note": "EarSet 고개 동작 기록을 0.1초·1도로 거칠게 만들었을 때의 인식률(차단 없이)",
                                   "recall_at_100hz": fine, "recall_at_10hz_1deg": rough},
    }
    (OUT / "mode_head_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""실제 에어팟 동작 기록으로 고개 동작 인식을 확인한다.

먼저 scripts/download_headtrack.py로 데이터를 받는다(headtrack-desktop, CC BY 4.0).
한 사람이 에어팟 맥스 2를 쓰고, 화면에 뜨는 지시대로 고개를 움직인 기록 12회분이다(지시 구간의 시각이 함께 있다).
애플 CMHeadphoneMotionManager가 준 값이라, 에어팟 프로 같은 다른 기기도 같은 형식이다.

확인하는 것
- 기록 형식과 축: 회전 속도 x, y, z가 끄덕임, 기울이기, 가로젓기 방향인가
- 흐름의 품질: 표본이 얼마나 빠지는가, 도착 시각이 센서 시각에서 얼마나 흔들리는가
- 인식: 인식 규칙의 값은 다른 데이터(EarSet)에서 정한 그대로 쓴다. 이 데이터로는 값을 고르지 않는다.
  끊긴 표본을 건너뛰는 처리는 회차 하나(C1)를 보고 넣었으므로, 그 회차는 결과에서 따로 적는다.

지시 구간의 종류
- 빠른 끄덕임(중간·빠름), 빠른 가로젓기: 고개 동작으로 인식돼야 한다
- 천천히 끄덕이기·돌리기·기울이기: 일부러 천천히 한 움직임이라 고개 동작이 아니다
- 곁눈질(옆을 잠깐 보고 돌아옴), 자세 바꾸기·유지, 책상 작업 20분: 인식되면 오검출이다
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from eegxr.motion import HeadGestureDetector, body_motion_rms, read_airpods_csv, was_moving_before  # noqa: E402

DATA = ROOT / "data" / "headtrack"
OUT = ROOT / "docs" / "results"
DEV = "20261015T073717Z_ht_core"  # 끊김 처리를 넣을 때 본 회차
CATEGORY = (
    ("nod_fast", ("Medium speed nods", "Fast nods")),
    ("nod_slow", ("Nod slowly up and down", "Slow nods")),
    ("shake", ("Quick head shakes",)),
    ("turn_fast", ("Medium speed turns", "Fast turns")),
    ("turn_slow", ("Turn slowly left and right", "Slow turns")),
    ("tilt_slow", ("Tilt your head slowly",)),
    ("glance", ("Quick look left", "Quick look right", "Hold still; then snap your head")),
    ("desk", ("Normal desk work",)),
)
LABEL = {"nod_fast": "빠른 끄덕임", "nod_slow": "천천히 끄덕이기", "shake": "빠른 가로젓기", "turn_fast": "크게 좌우로 돌리기(중간·빠름)",
         "turn_slow": "천천히 좌우로 돌리기", "tilt_slow": "천천히 기울이기", "glance": "곁눈질(잠깐 보고 돌아옴)",
         "desk": "책상 작업", "hold": "자세 바꾸기·유지"}


def category(text: str) -> str:
    for name, starts in CATEGORY:
        if text.startswith(starts):
            return name
    return "hold"


def load_session(path: Path):
    d = read_airpods_csv(path / "airpods.csv")
    t = d["t"] + d["t0"]
    steps = []
    with (path / "events.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["kind"] == "step":
                _, dur, text = r["detail"].split(" ", 2)
                steps.append((float(r["t_ns"]) / 1e9, float(dur[:-1]), text))
    return d, t, steps


def stream_stats(d, t) -> dict:
    dt = np.diff(t)
    nominal = float(np.median(dt))
    expected = (t[-1] - t[0]) / nominal + 1
    lat = (d["arrival"] + d["t0"] - t) * 1000
    spacing = np.diff(d["arrival"]) * 1000
    return {"minutes": round(float(t[-1] - t[0]) / 60, 2), "nominal_hz": round(1 / nominal, 1),
            "missing_pct": round(100 * (expected - t.size) / expected, 2),
            "gaps_over_0.1s_per_min": round(float((dt > 0.1).sum()) / ((t[-1] - t[0]) / 60), 1),
            "max_gap_s": round(float(dt.max()), 3),
            "arrival_minus_sensor_ms": [round(float(np.percentile(lat, q)), 1) for q in (5, 50, 95)],
            "arrival_spacing_ms": [round(float(np.percentile(spacing, q)), 1) for q in (5, 50, 95)]}


def detect(t, gyro, params):
    det = HeadGestureDetector(**params)
    out = []
    for i in range(t.size):
        for e in det.update(float(t[i]), gyro[i, 0], gyro[i, 1], gyro[i, 2]):
            if e[0] == "gesture":
                out.append(e[2])
    out += [e[2] for e in det.flush(float(t[-1])) if e[0] == "gesture"]
    return out


def main() -> int:
    summary_path = OUT / "gesture_summary.json"
    if not DATA.exists() or not summary_path.exists():
        print("먼저 scripts/download_headtrack.py와 run_earset_gestures.py를 실행한다.")
        return 1
    earset = json.loads(summary_path.read_text(encoding="utf-8"))
    params, gate_g = earset["chosen_params"], earset["gate_g"]

    # 가로젓기를 "세 번 이상 왕복"으로 요구하는 설정도 함께 본다(이 데이터를 보고 추가한 비교라 독립된 시험은 아니다)
    params3 = {**params, "min_moves": {**params["min_moves"], "shake": 3}}
    rows, rows3, streams, axis_rows, long_gaps = [], [], {}, [], []
    example = None
    for path in sorted(p for p in DATA.iterdir() if (p / "airpods.csv").exists()):
        d, t, steps = load_session(path)
        streams[path.name] = stream_stats(d, t)
        long_gaps.append(np.diff(t)[np.diff(t) > 0.1])
        fs = 1.0 / float(np.median(np.diff(t)))
        motion = body_motion_rms(d["accel"], fs)
        found = [g for g in detect(t, d["gyro"], params) if not was_moving_before(t, motion, g.t_start, gate_g)]
        found3 = [g for g in detect(t, d["gyro"], params3) if not was_moving_before(t, motion, g.t_start, gate_g)]
        for t0, dur, text in steps:
            m = (t >= t0) & (t < t0 + dur)
            if m.sum() < 5:
                continue
            c = Counter(g.kind for g in found if t0 <= g.t_start < t0 + dur)
            c3 = Counter(g.kind for g in found3 if t0 <= g.t_start < t0 + dur)
            cat = category(text)
            rows.append({"session": path.name, "dev": path.name == DEV, "category": cat, "text": text,
                         "seconds": dur, "nod": c["nod"], "shake": c["shake"], "tilt": c["tilt"]})
            rows3.append({**rows[-1], "nod": c3["nod"], "shake": c3["shake"], "tilt": c3["tilt"]})
            if cat in ("nod_fast", "nod_slow", "turn_fast", "turn_slow", "tilt_slow", "shake"):
                rms = np.sqrt((d["gyro"][m] ** 2).mean(axis=0))
                axis_rows.append((cat, int(np.argmax(rms))))
        if path.name != DEV and path.name.endswith("_ht_core") and example is None:
            example = (path.name, t, d["gyro"], steps, found)
        print(f"  {path.name}: {streams[path.name]['minutes']}분, 표본 {t.size}개, 빠짐 {streams[path.name]['missing_pct']}%")

    def agg(cat, dev, src=None):
        sel = [r for r in (rows if src is None else src) if r["category"] == cat and r["dev"] == dev]
        return {"steps": len(sel), "minutes": round(sum(r["seconds"] for r in sel) / 60, 2),
                "steps_with_nod": sum(r["nod"] > 0 for r in sel), "steps_with_shake": sum(r["shake"] > 0 for r in sel),
                "steps_with_tilt": sum(r["tilt"] > 0 for r in sel),
                "nod": sum(r["nod"] for r in sel), "shake": sum(r["shake"] for r in sel), "tilt": sum(r["tilt"] for r in sel)}

    cats = [c for c, _ in CATEGORY] + ["hold"]
    axis_ok = {"pitch=x": sum(a == 0 for c, a in axis_rows if c.startswith("nod")),
               "nod_steps": sum(c.startswith("nod") for c, _ in axis_rows),
               "yaw=z": sum(a == 2 for c, a in axis_rows if c.startswith("turn") or c == "shake"),
               "turn_steps": sum(c.startswith("turn") or c == "shake" for c, _ in axis_rows),
               "roll=y": sum(a == 1 for c, a in axis_rows if c == "tilt_slow"),
               "tilt_steps": sum(c == "tilt_slow" for c, _ in axis_rows)}
    test = {c: agg(c, False) for c in cats}
    neg_min = test["hold"]["minutes"] + test["glance"]["minutes"]
    gaps = np.concatenate(long_gaps)  # 0.1초 넘게 끊긴 곳을 모든 회차에서 모은 것
    total_min = sum(s["minutes"] for s in streams.values())
    summary = {
        "data": "headtrack-desktop (Tarigan et al. 2026), AirPods Max 2, CMHeadphoneMotionManager, 한 사람, 12회",
        "params_from_earset": params, "gate_g": gate_g, "dev_session": DEV,
        "axis_check": axis_ok,
        "stream": {"sessions": len(streams),
                   "minutes_total": round(sum(s["minutes"] for s in streams.values()), 1),
                   "missing_pct_range": [min(s["missing_pct"] for s in streams.values()),
                                         max(s["missing_pct"] for s in streams.values())],
                   "missing_pct_mean": round(float(np.mean([s["missing_pct"] for s in streams.values()])), 2),
                   "gaps_over_0.1s_per_min_mean": round(float(np.mean([s["gaps_over_0.1s_per_min"] for s in streams.values()])), 1),
                   "max_gap_s": max(s["max_gap_s"] for s in streams.values()),
                   "gaps_over_0.1s_all_sessions": {
                       "count": int(gaps.size), "per_min": round(gaps.size / total_min, 1),
                       "median_s": round(float(np.median(gaps)), 3),
                       "pct_up_to_0.3s": round(float(np.mean(gaps <= 0.3)) * 100, 1),
                       "pct_up_to_0.4s": round(float(np.mean(gaps <= 0.4)) * 100, 1)},
                   "arrival_minus_sensor_ms_p5_p50_p95_mean": [round(float(np.mean([s["arrival_minus_sensor_ms"][i] for s in streams.values()])), 1) for i in range(3)],
                   "arrival_spacing_ms_p5_p50_p95_mean": [round(float(np.mean([s["arrival_spacing_ms"][i] for s in streams.values()])), 1) for i in range(3)],
                   "by_session": streams},
        "test_sessions": test,
        "test_sessions_shake_3_moves": {c: agg(c, False, rows3) for c in cats},
        "dev_session_result": {c: agg(c, True) for c in cats},
        "false_per_min": {
            "hold_and_glance": {"minutes": round(neg_min, 1),
                                "nod_shake_per_min": round((test["hold"]["nod"] + test["hold"]["shake"] + test["glance"]["nod"] + test["glance"]["shake"]) / neg_min, 3)},
            "desk_work": {"minutes": test["desk"]["minutes"],
                          "nod_per_min": round(test["desk"]["nod"] / test["desk"]["minutes"], 3),
                          "shake_per_min": round(test["desk"]["shake"] / test["desk"]["minutes"], 3),
                          "tilt_per_min": round(test["desk"]["tilt"] / test["desk"]["minutes"], 3)}},
    }
    with (OUT / "airpods_steps.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (OUT / "airpods_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    if example:
        plot_example(example)
    brief = {k: summary[k] for k in ("axis_check", "false_per_min")}
    brief["stream"] = {k: v for k, v in summary["stream"].items() if k != "by_session"}
    brief["test"] = {LABEL[c]: test[c] for c in cats}
    brief["shake3"] = {LABEL[c]: summary["test_sessions_shake_3_moves"][c] for c in ("shake", "glance", "desk", "turn_fast")}
    brief["dev"] = {LABEL[c]: summary["dev_session_result"][c] for c in ("nod_fast", "shake", "glance", "hold")}
    print(json.dumps(brief, ensure_ascii=False, indent=1))
    return 0


def plot_example(example) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    blue, gray, red, ink = "#2F6BFF", "#AEB6C1", "#E5484D", "#17202B"
    plt.rcParams.update({"font.family": ["Malgun Gothic", "DejaVu Sans"], "axes.unicode_minus": False})
    name, t, gyro, steps, found = example
    names = {"nod": "끄덕임", "shake": "가로젓기", "tilt": "기울이기"}
    wanted = (("Fast nods", 0, "빠르게 끄덕이기 (끄덕이는 방향 각속도)"),
              ("Quick head shakes", 2, "빠르게 가로젓기 (가로젓는 방향 각속도)"),
              ("Quick look left", 2, "왼쪽을 잠깐 보고 돌아오기: 고개 동작이 아니다"))
    fig, axes = plt.subplots(len(wanted), 1, figsize=(10, 6.2))
    for ax, (start, axis_i, title) in zip(axes, wanted):
        t0, dur, text = next(s for s in steps if s[2].startswith(start))
        a, b = t0 - 0.5, t0 + dur + 1.0
        m = (t >= a) & (t <= b)
        ax.plot(t[m] - t0, np.degrees(gyro[m, axis_i]), color=ink, lw=1, marker=".", ms=2.5)
        for g in found:
            if a <= g.t_start <= b:
                ax.axvspan(g.t_start - t0, g.t_end - t0, color=blue, alpha=0.18)
                ax.text((g.t_start + g.t_end) / 2 - t0, ax.get_ylim()[1] * 0.78, names[g.kind], ha="center",
                        fontsize=9, color=blue, fontweight="bold")
        ax.set(ylabel="도/초", xlim=(-0.5, dur + 1.0))
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
        ax.grid(alpha=0.2)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[-1].set_xlabel("지시가 뜬 뒤 지난 시간 (초). 점 하나가 표본 하나라, 점이 듬성한 곳이 표본이 빠진 곳이다")
    fig.text(0.99, 0.005, "실제 에어팟 맥스 2 기록: headtrack-desktop, Tarigan et al. 2026 (CC BY 4.0)", ha="right",
             fontsize=7, color="gray")
    fig.tight_layout()
    fig.savefig(OUT / "airpods_example.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())

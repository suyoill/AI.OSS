"""실제 이어폰 관성 센서 기록(EarSet, 30명)으로 고개 동작 인식을 평가한다.

먼저 scripts/download_earset.py로 데이터를 받는다.

기록: 참가자마다 동작 하나를 2분씩 되풀이했다. 끄덕임(nod), 가로젓기(shake), 기울이기(tilt)와,
가만히 있기, 눈·눈썹·입 동작, 삼키기, 씹기, 말하기, 걷기(5km/h), 달리기(8km/h).

방법
- 센서 축은 귀에 꽂힌 방향에 따라 다르다. 착용자마다 끄덕임 기록의 처음 20초로 끄덕임 회전축을 구하고(보정),
  가속도의 느린 평균을 위쪽으로 삼아 머리 기준 각속도(pitch, roll, yaw)를 만든다. 평가는 보정 구간 뒤만 쓴다.
- 인식 규칙의 값은 보정 참가자(P0~P9)로만 고르고, 결과는 평가 참가자(P10~P29)로만 낸다.
- 동작 하나하나의 시각 표시는 데이터에 없다. 그래서 각속도가 커진 구간(움직임 묶음)을 따로 찾아 '한 번의 동작'으로 본다.

지표
- 재현율: 움직임 묶음이 맞는 종류의 고개 동작으로 인식된 비율
- 혼동: 끄덕임·가로젓기·기울이기 사이에서 잘못 인식된 비율
- 오검출: 다른 동작을 하는 동안 1분당 잘못 인식된 끄덕임·가로젓기 수
  (말하기 기록에는 대화 중의 실제 끄덕임이 섞여 있을 수 있다)
- 몸 움직임 차단: 걷거나 달리는 동안(가속도 흔들림이 큼)에는 고개 동작을 받지 않는다. 켠 것과 끈 것을 모두 낸다.

출처: Montanari et al. (2023) Scientific Data 10, 850. 데이터 CC-BY-4.0 (doi.org/10.5281/zenodo.8142332)
"""
from __future__ import annotations

import csv
import json
import math
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from eegxr.motion import (HeadGestureDetector, body_motion_rms, estimate_pitch_axis, head_frame_rates,  # noqa: E402
                          was_moving_before)

DATA = ROOT / "data" / "earset" / "EarSet_v1.zip"
OUT = ROOT / "docs" / "results"
CALIB, TEST = range(0, 10), range(10, 30)
EARS = ("left", "right")
GESTURES = ("nod", "shake", "tilt")
NEG_GROUPS = {
    "가만히": ("still",),
    "눈·눈썹": ("eyes-ud", "eyes-lr", "brow-raiser", "brow-lowerer", "wink-l", "wink-r"),
    "입·삼키기·씹기": ("lip-puller", "chin-raiser", "mouth-stretch", "swallowing", "chewing"),
    "말하기": ("speaking",),
    "걷기": ("walking",),
    "달리기": ("running",),
}
SEATED = ("가만히", "눈·눈썹", "입·삼키기·씹기")
CAL_S = 20.0
ACC_G = 0.061e-3                    # 원자료 -> g
GYRO_RAD = math.radians(0.0175)     # 원자료 -> rad/s
GATE_GRID = (0.03, 0.05, 0.08, 0.12)  # 몸 움직임 차단 기준 후보(g). 보정 참가자로 고른다
MAX_LOCOMOTION_FALSE_PER_MIN = 0.2
GRID = [{"rate_threshold": r, "dominance": d, "max_gap_s": g, "min_moves": {"nod": 2, "shake": s, "tilt": 2}}
        for r in (0.4, 0.5, 0.7) for d in (1.3, 1.6) for g in (0.35, 0.5) for s in (2, 3)]
MAX_SEATED_FALSE_PER_MIN = 0.2


class EarSet:
    def __init__(self, path: Path) -> None:
        self.z = zipfile.ZipFile(path)
        self.names = defaultdict(list)  # (참가자, 동작, 귀) -> 파일들(다시 잰 기록 포함)
        for n in self.z.namelist():
            if not n.startswith("Dataset/P") or "-imu-" not in n or not n.endswith(".csv"):
                continue
            pid = int(n.split("/")[1][1:])
            act, ear = n.split("/")[-1].split("-", 1)[1].rsplit("-imu-", 1)
            base = act.rstrip("0123456789").rstrip("-") if act[-1].isdigit() else act
            self.names[(pid, base, ear[:-4])].append(n)

    def load(self, pid: int, act: str, ear: str):
        """(t초, 가속도 g (n,3), 자이로 rad/s (n,3)). 시각순으로 정렬한다. 없으면 None."""
        parts = []
        for n in sorted(self.names.get((pid, act, ear), [])):
            rows = [ln.split(",") for ln in self.z.read(n).decode("utf-8", "replace").splitlines()[1:]
                    if ln and ln[0] != "#" and ln.count(",") == 6]
            if rows:
                parts.append(np.array(rows, dtype=float))
        if not parts:
            return None
        a = np.concatenate(parts)
        a = a[np.argsort(a[:, 0], kind="stable")]
        return (a[:, 0] - a[0, 0]) / 1000.0, a[:, 1:4] * ACC_G, a[:, 4:7] * GYRO_RAD


def bursts(t, gyro, thr: float = 0.35, merge_s: float = 0.6, min_s: float = 0.3):
    """각속도가 커진 구간을 '한 번의 동작'으로 묶는다. 인식 규칙과 따로 만든 기준이다."""
    fs = 1.0 / np.median(np.diff(t))
    n = max(1, int(0.2 * fs))
    env = np.convolve(np.linalg.norm(gyro, axis=1), np.ones(n) / n, mode="same")
    on = env > thr
    edges = np.flatnonzero(np.diff(np.concatenate([[0], on.astype(int), [0]])))
    spans = [(t[a], t[min(b, t.size - 1)]) for a, b in zip(edges[::2], edges[1::2])]
    merged = []
    for a, b in spans:
        if merged and a - merged[-1][1] < merge_s:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    return [(a, b) for a, b in merged if b - a >= min_s]


def detect(t, rates, params):
    det = HeadGestureDetector(**params)
    out = []
    for i in range(t.size):
        for e in det.update(t[i], rates[i, 0], rates[i, 1], rates[i, 2]):
            if e[0] == "gesture":
                out.append(e[2])
    out += [e[2] for e in det.flush(float(t[-1])) if e[0] == "gesture"]
    return out


def prepare(ds: EarSet, pids):
    """참가자·귀·동작별로 머리 기준 각속도를 한 번만 만들어 둔다."""
    prep = {}
    for pid in pids:
        for ear in EARS:
            nod = ds.load(pid, "nod", ear)
            if nod is None:
                continue
            t, acc, gyro = nod
            axis = estimate_pitch_axis(gyro[t < CAL_S])
            for act in GESTURES + tuple(a for g in NEG_GROUPS.values() for a in g):
                rec = ds.load(pid, act, ear)
                if rec is None:
                    continue
                t, acc, gyro = rec
                fs = 1.0 / np.median(np.diff(t))
                dt = np.diff(t)
                prep[(pid, ear, act)] = {
                    "t": t, "rates": head_frame_rates(gyro, acc, axis, fs), "motion": body_motion_rms(acc, fs),
                    "bursts": bursts(t, gyro) if act in GESTURES else None,
                    "minutes": float(dt[dt < 0.1].sum()) / 60.0,
                }
        print(f"  prepared P{pid}")
    return prep


def detect_all(prep, pids, params):
    """기록마다 고개 동작을 한 번만 찾아 둔다(차단 기준을 바꿔 가며 다시 쓰려고)."""
    return {k: detect(d["t"], d["rates"], params) for k, d in prep.items() if k[0] in pids}


def evaluate(prep, found, gate_g: float | None):
    """재현율·혼동(움직임 묶음 기준)과 동작별 오검출(1분당). gate_g가 있으면 몸이 움직이던 중의 동작은 버린다."""
    conf = {g: Counter() for g in GESTURES}
    neg = defaultdict(lambda: [Counter(), 0.0])
    per = defaultdict(lambda: {g: [0, 0] for g in GESTURES})
    for (pid, ear, act), all_gs in found.items():
        d = prep[(pid, ear, act)]
        t, start = d["t"], (CAL_S if act == "nod" else 0.0)
        gs = [g for g in all_gs if g.t_start >= start]
        if gate_g is not None:
            gs = [g for g in gs if not was_moving_before(t, d["motion"], g.t_start, gate_g)]
        if act in GESTURES:
            for a, b in d["bursts"]:
                if a < start:
                    continue
                hit = [(min(b, g.t_end) - max(a, g.t_start), g.kind) for g in gs
                       if g.t_start < b + 0.2 and g.t_end > a - 0.2]
                pred = max(hit)[1] if hit else "none"
                conf[act][pred] += 1
                per[(pid, ear)][act][0] += pred == act
                per[(pid, ear)][act][1] += 1
        else:
            group = next(k for k, v in NEG_GROUPS.items() if act in v)
            for g in gs:
                neg[group][0][g.kind] += 1
            neg[group][1] += d["minutes"]
    return conf, neg, per


def recall_of(conf):
    return {g: (conf[g][g] / max(1, sum(conf[g].values()))) for g in GESTURES}


def false_rate(neg, groups, kinds=("nod", "shake")):
    n = sum(neg[g][0][k] for g in groups for k in kinds)
    m = sum(neg[g][1] for g in groups)
    return n / m if m else 0.0


def main() -> int:
    if not DATA.exists():
        print("데이터가 없다. 먼저 scripts/download_earset.py를 실행한다.")
        return 1
    OUT.mkdir(parents=True, exist_ok=True)
    ds = EarSet(DATA)
    print("보정 참가자 준비")
    prep_cal = prepare(ds, CALIB)

    # ---- 규칙 값 고르기(보정 참가자만)
    # 1) 인식 규칙: 앉아서 하는 다른 동작의 오검출이 1분당 0.2회 이하인 것 가운데 재현율이 가장 높은 것
    scored = []
    for params in GRID:
        conf, neg, _ = evaluate(prep_cal, detect_all(prep_cal, CALIB, params), None)
        r = recall_of(conf)
        scored.append((false_rate(neg, SEATED) <= MAX_SEATED_FALSE_PER_MIN, float(np.mean(list(r.values()))), params))
    ok = [s for s in scored if s[0]] or scored
    best = max(ok, key=lambda s: s[1])[2]
    found_cal = detect_all(prep_cal, CALIB, best)
    # 2) 몸 움직임 차단 기준: 걷기·달리기 중 오검출이 1분당 0.2회 이하인 것 가운데 재현율이 가장 높은 것
    gate_scored = []
    for g in GATE_GRID:
        conf, neg, _ = evaluate(prep_cal, found_cal, g)
        gate_scored.append((false_rate(neg, ("걷기", "달리기")) <= MAX_LOCOMOTION_FALSE_PER_MIN,
                            float(np.mean(list(recall_of(conf).values()))), g))
    gate_ok = [s for s in gate_scored if s[0]] or gate_scored
    gate_g = max(gate_ok, key=lambda s: s[1])[2]
    print("고른 값:", best, "차단 기준:", gate_g, [(g, round(r, 3), k) for k, r, g in gate_scored])
    cal_conf, cal_neg, _ = evaluate(prep_cal, found_cal, gate_g)
    del prep_cal

    print("평가 참가자 준비")
    prep = prepare(ds, TEST)
    summary = {"calibration_participants": [f"P{p}" for p in CALIB], "test_participants": [f"P{p}" for p in TEST],
               "chosen_params": best, "calibration_recall": {g: round(v, 4) for g, v in recall_of(cal_conf).items()},
               "calibration_seated_false_per_min": round(false_rate(cal_neg, SEATED), 3),
               "gate_g": gate_g, "cal_seconds_for_axis": CAL_S}
    rows = []
    found = detect_all(prep, TEST, best)
    for gate in (True, False):
        conf, neg, per = evaluate(prep, found, gate_g if gate else None)
        key = "with_gate" if gate else "without_gate"
        by_subject = {g: [a / b for d in per.values() for a, b in [d[g]] if b] for g in GESTURES}
        summary[key] = {
            "bursts": {g: sum(conf[g].values()) for g in GESTURES},
            "recall": {g: round(v, 4) for g, v in recall_of(conf).items()},
            "recall_by_wearer_mean_sd": {g: [round(float(np.mean(v)), 4), round(float(np.std(v, ddof=1)), 4)]
                                         for g, v in by_subject.items()},
            "confusion": {g: dict(conf[g]) for g in GESTURES},
            "false_per_min": {grp: {"minutes": round(neg[grp][1], 1),
                                    "nod": round(neg[grp][0]["nod"] / neg[grp][1], 3) if neg[grp][1] else None,
                                    "shake": round(neg[grp][0]["shake"] / neg[grp][1], 3) if neg[grp][1] else None,
                                    "tilt": round(neg[grp][0]["tilt"] / neg[grp][1], 3) if neg[grp][1] else None}
                              for grp in NEG_GROUPS},
            "seated_false_nod_shake_per_min": round(false_rate(neg, SEATED), 3),
        }
        if gate:
            for (pid, ear), d in sorted(per.items()):
                rows.append({"participant": f"P{pid}", "ear": ear,
                             **{f"{g}_recall": round(d[g][0] / d[g][1], 4) if d[g][1] else "" for g in GESTURES},
                             **{f"{g}_n": d[g][1] for g in GESTURES}})
    # 가로젓기를 "세 번 이상 왕복"으로 요구하면(실제 에어팟 기록에서 곁눈질이 가로젓기로 잡혀 추가한 비교)
    best3 = {**best, "min_moves": {**best["min_moves"], "shake": 3}}
    conf3, neg3, _ = evaluate(prep, detect_all(prep, TEST, best3), gate_g)
    summary["with_gate_shake_3_moves"] = {
        "recall": {g: round(v, 4) for g, v in recall_of(conf3).items()},
        "confusion": {g: dict(conf3[g]) for g in GESTURES},
        "seated_false_nod_shake_per_min": round(false_rate(neg3, SEATED), 3),
        "speaking_false_nod_shake_per_min": round(false_rate(neg3, ("말하기",)), 3),
    }
    with (OUT / "gesture_by_wearer.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (OUT / "gesture_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    plot(summary, prep, best)
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0


def plot(summary, prep, params) -> None:
    plot_recognition(summary)
    plot_example(prep, params)


def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    blue, gray, red, ink = "#2F6BFF", "#AEB6C1", "#E5484D", "#17202B"
    plt.rcParams.update({"font.family": ["Malgun Gothic", "DejaVu Sans"], "axes.unicode_minus": False,
                         "figure.dpi": 150, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": gray, "text.color": ink, "axes.labelcolor": ink,
                         "xtick.color": ink, "ytick.color": ink})
    return plt, blue, gray, red, ink


CREDIT = "이어폰 관성 센서: EarSet, Montanari et al. 2023 (CC-BY-4.0) · 평가 참가자 20명"
NAMES = {"nod": "끄덕임", "shake": "가로젓기", "tilt": "기울이기", "none": "인식 안 됨"}


def plot_recognition(summary) -> None:
    plt, blue, gray, red, ink = _style()
    credit, names = CREDIT, NAMES
    s = summary["with_gate"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4))
    ax = axes[0]
    cols = ("nod", "shake", "tilt", "none")
    m = np.array([[s["confusion"][g].get(c, 0) for c in cols] for g in GESTURES], dtype=float)
    m /= m.sum(axis=1, keepdims=True)
    ax.imshow(m, vmin=0, vmax=1, cmap="Blues")
    for i in range(3):
        for j in range(4):
            ax.text(j, i, f"{m[i, j] * 100:.1f}%", ha="center", va="center", fontsize=10,
                    color="white" if m[i, j] > 0.5 else ink)
    ax.set(xticks=range(4), xticklabels=[names[c] for c in cols], yticks=range(3),
           yticklabels=[names[g] for g in GESTURES], xlabel="인식 결과", ylabel="실제 동작",
           title="고개 동작 인식 (움직임 묶음 기준)")
    ax = axes[1]
    groups = list(NEG_GROUPS)
    xs = np.arange(len(groups))
    for off, key, color, label in ((-0.2, "without_gate", gray, "몸 움직임 차단 없음"), (0.2, "with_gate", blue, "차단 있음")):
        v = [(summary[key]["false_per_min"][g]["nod"] or 0) + (summary[key]["false_per_min"][g]["shake"] or 0)
             for g in groups]
        bars = ax.bar(xs + off, v, width=0.4, color=color, label=label)
        for b, val in zip(bars, v):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.05, f"{val:.2f}", ha="center", fontsize=8)
    ax.set(xticks=xs, xticklabels=[g.replace("입·삼키기·씹기", "입·삼키기\n·씹기") for g in groups],
           ylabel="잘못 인식된 끄덕임·가로젓기 (1분당)",
           title="다른 동작을 하는 동안의 오검출")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(alpha=0.25, axis="y")
    fig.text(0.99, 0.01, credit, ha="right", fontsize=7, color="gray")
    fig.tight_layout()
    fig.savefig(OUT / "gesture_recognition.png")
    plt.close(fig)


def plot_example(prep, params) -> None:
    """한 사람의 실제 기록 예: 끄덕임 20초, 가로젓기 20초."""
    plt, blue, gray, red, ink = _style()
    credit, names = CREDIT, NAMES
    key = next(k for k in sorted(prep) if k[2] == "nod" and k[1] == "left")
    fig, axes = plt.subplots(2, 1, figsize=(10, 4.4))
    for ax, act, axis_i, label in ((axes[0], "nod", 0, "끄덕이는 방향 각속도"), (axes[1], "shake", 2, "가로젓는 방향 각속도")):
        d = prep[(key[0], key[1], act)]
        t, r = d["t"], d["rates"]
        m = (t >= 30) & (t < 50)
        ax.plot(t[m], np.degrees(r[m, axis_i]), color=ink, lw=1)
        for g in detect(t, r, params):
            if 30 <= g.t_start < 50:
                ax.axvspan(g.t_start, g.t_end, color=blue, alpha=0.18)
                ax.text((g.t_start + g.t_end) / 2, ax.get_ylim()[1] * 0.82, names[g.kind], ha="center", fontsize=9,
                        color=blue, fontweight="bold")
        ax.set(ylabel="도/초", xlim=(30, 50))
        ax.set_title(f"{names[act]} 기록에서 인식된 구간 ({label})", loc="left", fontsize=11, fontweight="bold")
        ax.grid(alpha=0.2)
    axes[1].set_xlabel("시간 (초)")
    fig.text(0.99, 0.005, credit.split(" · ")[0] + f" · 참가자 P{key[0]} 왼쪽 귀", ha="right", fontsize=7, color="gray")
    fig.tight_layout()
    fig.savefig(OUT / "gesture_example.png")
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())

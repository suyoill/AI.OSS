"""눈 감기로 몰입 화면에서 나가기: 실제 뇌파 109명으로 확인한다.

데이터: PhysioNet EEG Motor Movement/Imagery Dataset의 R01(눈 뜨고 1분), R02(눈 감고 1분). 후두부 8채널만 쓴다
(우리 헤드셋과 같은 자리: O1, Oz, O2, PO7, PO3, POz, PO4, PO8).
방법: 짧은 창마다 알파 대역 비율(confirm.alpha_ratio)을 구하고, 임계값 이상이 이어지면 눈 감기로 본다(confirm.Sustained).
값은 앞의 30명(S001~S030)으로 정하고 나머지 79명으로 확인한다. 정하는 기준은 "눈 뜬 기록에서 잘못 인식이
1시간에 MAX_FALSE_PER_HOUR번 이하인 것 가운데, 눈 감은 기록을 5초 안에 인식한 사람이 가장 많은 것"이다.
바깥 화면으로 나가는 전환은 잘못 일어나도 위험하지 않으므로 기준을 1시간에 6번(10분에 한 번)으로 두었다.
처음에는 2번으로 두었는데 인식되는 사람이 너무 적었다. 더 엄격한 기준의 결과도 함께 적는다(STRICT_FALSE_PER_HOUR).

세 가지 방식
- fixed_threshold: 모든 사람에게 같은 임계값. 보정이 필요 없다.
- personal_baseline: 눈 뜬 20초로 그 사람의 평소 값을 재고 그 몇 배를 임계값으로 쓴다.
- personal_both: 눈 뜬 20초와 눈 감은 10초를 재서 그 사이를 임계값으로 쓴다. 눈을 감아도 값이 충분히 오르지 않는
  사람은 '이 입력을 쓸 수 없는 사람'으로 가려낸다(다른 입력을 쓰면 된다).

평가는 세 방식 모두 같은 구간으로 한다: 눈 뜬 기록의 20초 뒤(잘못 인식), 눈 감은 기록의 10초 뒤(인식).
기록에는 눈을 감는 순간이 없다. 그래서 '걸린 시간'은 눈 감은 구간의 평가 시작부터 잰 값이고,
실제로 눈을 감은 뒤에는 창이 채워지는 시간(창 길이)만큼 더 걸린다.

사용법:
    python scripts/run_eyes_closed.py
"""
from __future__ import annotations

import json
from itertools import product
from pathlib import Path

import numpy as np

from eegxr.confirm import Sustained, alpha_ratio

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "eegbci"
OUT = ROOT / "docs" / "results"
CHANNELS = ("O1", "OZ", "O2", "PO7", "PO3", "POZ", "PO4", "PO8")
CALIB = range(1, 31)
TEST = range(31, 110)
HOP_S = 0.1
OPEN_CAL_S = 20.0                   # 사람별 기준을 재는 시간(눈 뜬 기록의 처음)
CLOSED_CAL_S = 10.0                 # personal_both에서 눈 감은 기록의 처음
MAX_FALSE_PER_HOUR = 6.0
STRICT_FALSE_PER_HOUR = 2.0
WINDOWS = (2.0, 3.0)
HOLDS = (0.5, 1.0, 2.0)
GRID = {
    "fixed_threshold": {"threshold": np.round(np.arange(0.20, 0.801, 0.02), 2)},
    "personal_baseline": {"factor": np.round(np.arange(1.1, 3.01, 0.1), 1)},
    "personal_both": {"mix": np.round(np.arange(0.2, 0.81, 0.1), 1), "min_rise": (1.2, 1.5, 2.0)},
}


def load(subject: int, run: int):
    import mne

    raw = mne.io.read_raw_edf(DATA / f"S{subject:03d}R{run:02d}.edf", preload=True, verbose="ERROR")
    names = {ch.replace(".", "").upper(): ch for ch in raw.ch_names}
    return raw.get_data(picks=[names[c] for c in CHANNELS]) * 1e6, float(raw.info["sfreq"])


def ratios(x, fs, win_s):
    """창의 끝 시각과 알파 비율."""
    n, h = int(round(win_s * fs)), int(round(HOP_S * fs))
    ends = np.arange(n, x.shape[1] + 1, h)
    return ends / fs, np.array([alpha_ratio(x[:, e - n:e], fs) for e in ends])


def episodes(t, r, threshold, hold_s, t_from):
    """t_from 뒤에 눈 감기로 인식한 시각들(임계값 이상이 hold_s 이어진 순간)."""
    s, out, prev = Sustained(threshold, hold_s), [], False
    for ti, ri in zip(t, r):
        if ti < t_from:
            continue
        cur = s.update(float(ti), float(ri))
        if cur and not prev:
            out.append(float(ti))
        prev = cur
    return out


def threshold_for(method, ro, to, rc, tc, p):
    """그 사람의 임계값. 이 입력을 쓸 수 없는 사람이면 None."""
    if method == "fixed_threshold":
        return p["threshold"]
    base = float(np.median(ro[to <= OPEN_CAL_S]))
    if method == "personal_baseline":
        return p["factor"] * base
    closed = float(np.median(rc[tc <= CLOSED_CAL_S]))
    if closed < p["min_rise"] * base:
        return None
    return base + p["mix"] * (closed - base)


def evaluate(feats, subjects, method, win_s, hold_s, p):
    """돌려주는 것: 사람별 처음 인식까지 걸린 시간(쓸 수 없는 사람은 nan, 인식 안 됨은 inf), 잘못 인식 수, 눈 뜬 시간(분)."""
    first, false_n, open_min = [], 0, 0.0
    for s in subjects:
        (to, ro), (tc, rc) = feats[(s, win_s)]
        thr = threshold_for(method, ro, to, rc, tc, p)
        if thr is None:
            first.append(float("nan"))
            continue
        ep = episodes(tc, rc, thr, hold_s, CLOSED_CAL_S)
        first.append(ep[0] - CLOSED_CAL_S if ep else float("inf"))
        false_n += len(episodes(to, ro, thr, hold_s, OPEN_CAL_S))
        open_min += (to[-1] - OPEN_CAL_S) / 60.0
    return np.array(first), false_n, open_min


def describe(first, false_n, open_min):
    usable = ~np.isnan(first)
    f = first[usable]
    found = np.isfinite(f)
    return {"n": int(first.size), "usable": round(float(usable.mean()), 4),
            # 아래 비율의 분모는 전체 사람이다(쓸 수 없는 사람은 인식 안 됨으로 센다)
            "detected_within_3s": round(float(np.sum(f <= 3.0) / first.size), 4),
            "detected_within_5s": round(float(np.sum(f <= 5.0) / first.size), 4),
            "detected_within_10s": round(float(np.sum(f <= 10.0) / first.size), 4),
            "detected_at_all": round(float(found.sum() / first.size), 4),
            "detected_within_5s_among_usable": round(float(np.mean(f <= 5.0)), 4) if f.size else None,
            "time_to_detect_median_s": round(float(np.median(f[found])), 2) if found.any() else None,
            "false_in_eyes_open": int(false_n), "eyes_open_minutes": round(open_min, 1),
            "false_per_hour": round(60.0 * false_n / open_min, 2) if open_min else None}


def choose(feats, method, max_false):
    """보정 참가자로 값 고르기."""
    best = None
    names = list(GRID[method])
    for win_s, hold_s in product(WINDOWS, HOLDS):
        for values in product(*(GRID[method][n] for n in names)):
            p = {n: float(v) for n, v in zip(names, values)}
            first, false_n, open_min = evaluate(feats, CALIB, method, win_s, hold_s, p)
            if not open_min or 60.0 * false_n / open_min > max_false:
                continue
            f = first[~np.isnan(first)]
            key = (float(np.sum(f <= 5.0) / first.size), -false_n, -(win_s + hold_s))
            if best is None or key > best[0]:
                best = (key, win_s, hold_s, p)
    return best[1:] if best else None   # 기준을 만족하는 값이 없으면 None


def main() -> int:
    if not DATA.exists():
        print("데이터가 없다. 먼저 scripts/download_eegbci.py를 실행한다.")
        return 1
    OUT.mkdir(parents=True, exist_ok=True)
    feats, rates = {}, set()
    for s in list(CALIB) + list(TEST):
        xo, fs = load(s, 1)
        xc, _ = load(s, 2)
        rates.add(fs)
        for w in WINDOWS:
            feats[(s, w)] = (ratios(xo, fs, w), ratios(xc, fs, w))
        if s % 20 == 0:
            print(f"  loaded S{s:03d}")

    summary = {"data": "PhysioNet EEG Motor Movement/Imagery Dataset v1.0.0, R01(눈 뜸)·R02(눈 감음), 후두부 8채널",
               "sampling_rates_hz": sorted(rates), "calibration_subjects": "S001-S030", "test_subjects": "S031-S109",
               "evaluated_on": f"눈 뜬 기록의 {OPEN_CAL_S:.0f}초 뒤, 눈 감은 기록의 {CLOSED_CAL_S:.0f}초 뒤",
               "max_false_per_hour_when_choosing": MAX_FALSE_PER_HOUR, "strict_false_per_hour": STRICT_FALSE_PER_HOUR}
    firsts = {}
    for method in GRID:
        win_s, hold_s, p = choose(feats, method, MAX_FALSE_PER_HOUR)
        first, false_n, open_min = evaluate(feats, TEST, method, win_s, hold_s, p)
        firsts[method] = first
        summary[method] = {"window_s": win_s, "hold_s": hold_s, **p,
                           "calibration": describe(*evaluate(feats, CALIB, method, win_s, hold_s, p)),
                           "test": describe(first, false_n, open_min)}
        # 고른 값에서 유지 시간만 바꾸면(평가 참가자): 다시 고른 값이 아니라 민감도를 보려는 것이다
        summary[method]["test_by_hold_s"] = {str(h): describe(*evaluate(feats, TEST, method, win_s, h, p))
                                             for h in (0.5, 1.0, 2.0, 3.0)}
        strict = choose(feats, method, STRICT_FALSE_PER_HOUR)
        if strict is None:
            summary[method]["strict"] = None   # 보정 참가자에서 엄격한 기준을 만족하는 값이 없다
        else:
            sw, sh, sp = strict
            summary[method]["strict"] = {"window_s": sw, "hold_s": sh, **sp,
                                         "test": describe(*evaluate(feats, TEST, method, sw, sh, sp))}
    (OUT / "mode_eyes_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    plot(summary, firsts)
    print(json.dumps({k: v for k, v in summary.items() if isinstance(v, dict)}, ensure_ascii=False, indent=1))
    return 0


def plot(summary, firsts) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    blue, gray, ink = "#2F6BFF", "#AEB6C1", "#17202B"
    plt.rcParams.update({"font.family": ["Malgun Gothic", "DejaVu Sans"], "axes.unicode_minus": False,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": gray,
                         "text.color": ink, "axes.labelcolor": ink, "xtick.color": ink, "ytick.color": ink})
    labels = {"fixed_threshold": "보정 없음(같은 임계값)", "personal_baseline": "눈 뜬 20초로 보정",
              "personal_both": "눈 뜬 20초 + 눈 감은 10초로 보정"}
    colors = {"fixed_threshold": gray, "personal_baseline": "#7FA4FF", "personal_both": blue}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    ax = axes[0]
    grid = np.arange(0, 20.01, 0.25)
    for m, first in firsts.items():
        f = np.where(np.isnan(first), np.inf, first)
        ax.step(grid, [np.mean(f <= g) for g in grid], where="post", color=colors[m], lw=2.5, label=labels[m])
    ax.set(title="눈 감은 구간에서 인식된 사람의 비율", xlabel="평가를 시작한 뒤 지난 시간 (초)", ylabel="전체 79명 가운데 비율",
           ylim=(0, 1.02), xlim=(0, 20))
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.grid(alpha=0.25)
    ax = axes[1]
    names = list(firsts)
    x = np.arange(len(names))
    ax.bar(x - 0.2, [summary[m]["test"]["detected_within_5s"] for m in names], 0.38, color=[colors[m] for m in names])
    ax2 = ax.twinx()
    ax2.bar(x + 0.2, [summary[m]["test"]["false_per_hour"] for m in names], 0.38, color="#E5484D", alpha=0.75)
    ax2.set_ylabel("눈 뜬 구간에서 잘못 인식 (1시간당)", color="#E5484D")
    ax2.spines["top"].set_visible(False)
    ax.set(title="5초 안 인식(왼쪽 막대)과 잘못 인식(빨간 막대)", ylabel="5초 안에 인식된 비율", ylim=(0, 1.02), xticks=x)
    ax.set_xticklabels(["보정 없음", "눈 뜬 20초", "뜬 20초 + 감은 10초"], fontsize=9)
    fig.text(0.99, 0.005, "뇌파: PhysioNet EEG Motor Movement/Imagery Dataset (Schalk et al. 2004, ODC-By) · 평가 참가자 79명",
             ha="right", fontsize=7, color="gray")
    fig.tight_layout()
    fig.savefig(OUT / "mode_eyes.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())

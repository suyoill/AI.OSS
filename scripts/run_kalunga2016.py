"""실제 공개 뇌파(Kalunga2016 SSVEP, 12명, 8채널, 256Hz)로 판별기를 평가한다.

먼저 scripts/download_kalunga2016.py로 데이터를 받는다.

이벤트 코드는 평균 스펙트럼으로 확인했다: 1=휴식, 2=13Hz, 3=21Hz, 4=17Hz.
시행 간격은 6.5초다. 시작 직후의 과도 구간과 시선 이동을 피하려고 이벤트 0.5초 뒤부터 자른다(미리 정한 값).

평가
A. 자극 3종 판별: 창 1~5초, CCA vs FBCCA. 학습이 필요 없는 방법이라 전체 시행으로 평가한다.
B. 휴식 포함 4종(창 하나로 한 번 판단): 확실하지 않으면 '선택 안 함'으로 본다. 규칙 3가지를 모두 보고한다.
   margin = 1·2위 상대 차이, score = 최고 점수, both = 둘 다.
C. 연속 일치 규칙: 2초 창을 0.5초 간격으로 밀며, 확실한 판별이 2번 연속 같으면 선택한다.
B, C 모두 임계값은 사람마다 첫 회차로 정하고, 나머지 회차로만 평가한다.

출처: Kalunga et al. (2016) Neurocomputing 191:55-68, 데이터 CC-BY-4.0 (zenodo.org/records/2392979)
"""
from __future__ import annotations

import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from eegxr.itr import itr_bits_per_min  # noqa: E402
from eegxr.ssvep import CCAClassifier, FBCCAClassifier, SelectionRule, confident  # noqa: E402

DATA = ROOT / "data" / "kalunga2016"
OUT = ROOT / "docs" / "results"
CODE_TO_LABEL = {1: "rest", 2: "13Hz", 3: "21Hz", 4: "17Hz"}
STIM_CODES = (2, 4, 3)  # 13, 17, 21 Hz 순서
FREQS = (13.0, 17.0, 21.0)
OFFSET_S = 0.5
WINDOWS = (1.0, 2.0, 3.0, 4.0, 5.0)
GAZE_SHIFT_S = 0.5


def load_epochs():
    import mne

    mne.set_log_level("ERROR")
    epochs = defaultdict(list)  # (subject, run) -> [(code, data)]
    fs = None
    for f in sorted(DATA.glob("subject*_run*_raw.fif")):
        subj, run = map(int, re.match(r"subject(\d+)_run(\d+)", f.name).groups())
        raw = mne.io.read_raw_fif(f, preload=True)
        fs = raw.info["sfreq"]
        ev = mne.find_events(raw, stim_channel="STI 014", shortest_event=1)
        x = raw.get_data(picks="eeg") * 1e6  # µV
        n = int((OFFSET_S + max(WINDOWS)) * fs)
        for s, _, code in ev:
            a = s + int(OFFSET_S * fs)
            if s + n <= x.shape[1]:
                epochs[(subj, run)].append((int(code), x[:, a:a + int(max(WINDOWS) * fs)]))
    return epochs, fs


def main() -> int:
    if not DATA.exists():
        print("데이터가 없다. 먼저 scripts/download_kalunga2016.py를 실행한다.")
        return 1
    OUT.mkdir(parents=True, exist_ok=True)
    epochs, fs = load_epochs()
    subjects = sorted({s for s, _ in epochs})
    cca = CCAClassifier(FREQS, fs)
    fbcca = FBCCAClassifier(FREQS, fs, notch_hz=50.0)  # 프랑스에서 측정한 데이터라 50Hz 전원 잡음을 뺀다

    # 시행마다 창 길이별 점수를 한 번만 계산해 둔다
    scores = {}  # (subj, run, idx, method, window) -> scores
    for (subj, run), eps in epochs.items():
        for i, (code, x) in enumerate(eps):
            for w in WINDOWS:
                seg = x[:, :int(w * fs)]
                scores[(subj, run, i, "FBCCA", w)] = fbcca.scores(seg)
                if code in STIM_CODES:
                    scores[(subj, run, i, "CCA", w)] = cca.scores(seg)
        print(f"  scored subject {subj:02d} run {run}")

    # A. 자극 3종
    rows_a = []
    for subj in subjects:
        for w in WINDOWS:
            for method in ("CCA", "FBCCA"):
                hits = []
                for (s, run), eps in epochs.items():
                    if s != subj:
                        continue
                    for i, (code, _) in enumerate(eps):
                        if code in STIM_CODES:
                            hits.append(int(np.argmax(scores[(s, run, i, method, w)])) == STIM_CODES.index(code))
                acc = float(np.mean(hits))
                rows_a.append({"subject": subj, "window_s": w, "method": method, "accuracy": round(acc, 4),
                               "n_trials": len(hits), "itr_bpm": round(itr_bits_per_min(3, acc, w + GAZE_SHIFT_S), 2)})

    # B·C. 휴식 포함 4종(선택 안 함 포함): 첫 회차로 임계값, 나머지 회차로 평가
    labels4 = ["rest", "13Hz", "17Hz", "21Hz"]

    def truth(code):
        return 0 if code == 1 else 1 + STIM_CODES.index(code)

    def decide(sc, p):
        return 1 + int(np.argmax(sc)) if confident(sc, p[1], p[0]) else 0

    def grid(rule, cal_scores):
        q = np.quantile([s.max() for s in cal_scores], np.linspace(0, 1, 41))
        margins = np.round(np.arange(0.0, 0.61, 0.02), 2)
        if rule == "margin":
            return [(0.0, m) for m in margins]
        if rule == "score":
            return [(float(t), 0.0) for t in q]
        return [(float(t), float(m)) for t in q for m in margins]

    def metrics(pred):
        rest = [p for t, p in pred if t == 0]
        stim = [(t, p) for t, p in pred if t > 0]
        return {"acc4": round(float(np.mean([t == p for t, p in pred])), 4),
                "rest_false_select": round(float(np.mean([p != 0 for p in rest])), 4),
                "stim_correct": round(float(np.mean([t == p for t, p in stim])), 4),
                "stim_wrong": round(float(np.mean([p not in (0, t) for t, p in stim])), 4),
                "stim_no_select": round(float(np.mean([p == 0 for t, p in stim])), 4)}

    # C용: 시행 안에서 2초 창을 0.5초씩 민 점수(창 끝: 2.0, 2.5, ..., 5.0초)
    slide_ends = np.arange(2.0, max(WINDOWS) + 1e-9, 0.5)
    slide = {}
    for (subj, run), eps in epochs.items():
        for i, (code, x) in enumerate(eps):
            slide[(subj, run, i)] = [fbcca.scores(x[:, int((e - 2.0) * fs):int(e * fs)]) for e in slide_ends]

    def decide_consecutive(seq, p):
        rule = SelectionRule(margin=p[1], n_consecutive=2, min_score=p[0])
        for j, sc in enumerate(seq):
            sel = rule.update(sc)
            if sel is not None:
                return 1 + sel, slide_ends[j]
        return 0, None

    rows_b = []
    conf = {"both_4s": np.zeros((4, 4), int), "consecutive_2s": np.zeros((4, 4), int)}
    decision_times = []
    for subj in subjects:
        runs = sorted(r for s, r in epochs if s == subj)
        calib, tests = runs[0], runs[1:]
        cal_idx = [(calib, i) for i in range(len(epochs[(subj, calib)]))]
        test_idx = [(r, i) for r in tests for i in range(len(epochs[(subj, r)]))]
        lab = {(r, i): truth(epochs[(subj, r)][i][0]) for r, i in cal_idx + test_idx}
        for w in (2.0, 4.0):
            sc = {(r, i): scores[(subj, r, i, "FBCCA", w)] for r, i in cal_idx + test_idx}
            for rule in ("margin", "score", "both"):
                g = grid(rule, [sc[k] for k in cal_idx])
                best = max(g, key=lambda p: (np.mean([decide(sc[k], p) == lab[k] for k in cal_idx]), p))
                pred = [(lab[k], decide(sc[k], best)) for k in test_idx]
                if rule == "both" and w == 4.0:
                    for t, p in pred:
                        conf["both_4s"][t, p] += 1
                rows_b.append({"subject": subj, "eval": f"single_{rule}_{w:g}s", "min_score": round(best[0], 4),
                               "margin": best[1], **metrics(pred)})
        # C: 연속 일치
        g = grid("both", [s for k in cal_idx for s in slide[(subj, *k)]])
        best = max(g, key=lambda p: (np.mean([decide_consecutive(slide[(subj, *k)], p)[0] == lab[k] for k in cal_idx]), p))
        pred = []
        for k in test_idx:
            p, t_sel = decide_consecutive(slide[(subj, *k)], best)
            pred.append((lab[k], p))
            conf["consecutive_2s"][lab[k], p] += 1
            if p and p == lab[k]:
                decision_times.append(OFFSET_S + t_sel)
        rows_b.append({"subject": subj, "eval": "consecutive_2s", "min_score": round(best[0], 4),
                       "margin": best[1], **metrics(pred)})

    with (OUT / "kalunga_3class.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_a[0]))
        w.writeheader()
        w.writerows(rows_a)
    with (OUT / "kalunga_no_control.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_b[0]))
        w.writeheader()
        w.writerows(rows_b)

    def mean_sd(rows, key, **flt):
        v = np.array([r[key] for r in rows if all(r[k] == val for k, val in flt.items())])
        return round(float(v.mean()), 4), round(float(v.std(ddof=1)), 4)

    summary = {
        "subjects": len(subjects), "fs": fs, "offset_s": OFFSET_S,
        "trials_per_class": {CODE_TO_LABEL[c]: sum(1 for eps in epochs.values() for cc, _ in eps if cc == c) for c in CODE_TO_LABEL},
        "three_class": {f"{m}_{w:g}s": mean_sd(rows_a, "accuracy", method=m, window_s=w) for m in ("CCA", "FBCCA") for w in WINDOWS},
        "three_class_itr_bpm": {f"{m}_{w:g}s": mean_sd(rows_a, "itr_bpm", method=m, window_s=w) for m in ("CCA", "FBCCA") for w in WINDOWS},
        "no_control": {ev: {k: mean_sd(rows_b, k, eval=ev) for k in ("acc4", "rest_false_select", "stim_correct", "stim_wrong", "stim_no_select")}
                       for ev in dict.fromkeys(r["eval"] for r in rows_b)},
        "consecutive_correct_decision_time_s_median": round(float(np.median(decision_times)), 2) if decision_times else None,
        "confusion_labels": labels4,
        "confusion": {k: v.tolist() for k, v in conf.items()},
        "note": "평균, 표준편차(사람 12명 기준). 4종 평가는 첫 회차로 임계값을 정하고 나머지 회차로만 계산.",
    }
    (OUT / "kalunga_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    plot(rows_a, rows_b, summary)
    print(json.dumps({k: summary[k] for k in ("three_class", "no_control")}, ensure_ascii=False, indent=1))
    return 0


def plot(rows_a, rows_b, summary) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": ["Malgun Gothic", "DejaVu Sans"], "axes.unicode_minus": False,
                         "figure.dpi": 150})
    credit = "데이터: Kalunga et al. 2016 (CC-BY-4.0)"

    fig, ax = plt.subplots(figsize=(5.8, 4))
    for m, style in (("CCA", "o--"), ("FBCCA", "s-")):
        mu = [summary["three_class"][f"{m}_{w:g}s"][0] for w in WINDOWS]
        sd = [summary["three_class"][f"{m}_{w:g}s"][1] for w in WINDOWS]
        ax.errorbar(WINDOWS, mu, yerr=sd, fmt=style, capsize=3, label=m)
    ax.axhline(1 / 3, color="gray", ls=":", lw=0.8, label="우연 수준")
    ax.set(title="실제 뇌파: 자극 3종 판별 정확도 (12명 평균±표준편차)", xlabel="판별 창 길이 (초)",
           ylabel="정확도", ylim=(0, 1.02))
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    fig.text(0.99, 0.01, credit, ha="right", fontsize=7, color="gray")
    fig.tight_layout()
    fig.savefig(OUT / "kalunga_accuracy_window.png")
    plt.close(fig)

    subjects = sorted({r["subject"] for r in rows_a})
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    xs = np.arange(len(subjects))
    for j, (m, w) in enumerate((("CCA", 2.0), ("FBCCA", 2.0), ("FBCCA", 4.0))):
        v = [next(r["accuracy"] for r in rows_a if r["subject"] == s and r["method"] == m and r["window_s"] == w) for s in subjects]
        ax.bar(xs + (j - 1) * 0.27, v, width=0.27, label=f"{m} {w:g}초")
    ax.set(xticks=xs, xticklabels=[f"S{s:02d}" for s in subjects], ylim=(0, 1.05), ylabel="정확도",
           title="사람별 자극 3종 판별 정확도")
    ax.axhline(1 / 3, color="gray", ls=":", lw=0.8)
    ax.legend(ncol=3, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    fig.text(0.99, 0.01, credit, ha="right", fontsize=7, color="gray")
    fig.tight_layout()
    fig.savefig(OUT / "kalunga_per_subject.png")
    plt.close(fig)

    labels = ["휴식", "13Hz", "17Hz", "21Hz"]
    titles = {"both_4s": "창 하나(4초), 점수+차이 기준", "consecutive_2s": "2초 창 연속 2번 일치"}
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, w in zip(axes, ("both_4s", "consecutive_2s")):
        c = np.array(summary["confusion"][w], dtype=float)
        cn = c / c.sum(axis=1, keepdims=True)
        im = ax.imshow(cn, vmin=0, vmax=1, cmap="Blues")
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{cn[i, j]:.2f}", ha="center", va="center",
                        color="white" if cn[i, j] > 0.5 else "black", fontsize=9)
        ax.set(xticks=range(4), yticks=range(4), xticklabels=["선택 안 함"] + labels[1:], yticklabels=labels,
               xlabel="판별 결과", ylabel="실제", title=f"휴식 포함 4종: {titles[w]}\n(평가 회차만)")
    fig.colorbar(im, ax=axes, fraction=0.025)
    fig.text(0.99, 0.01, credit, ha="right", fontsize=7, color="gray")
    fig.savefig(OUT / "kalunga_confusion.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())

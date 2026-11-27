"""눈에 덜 거슬리는 자극에서도 판별이 되는가: 변조 깊이를 낮춘 자극과 빠른 깜빡임(공개 데이터).

지금까지의 정확도는 밝기가 끝까지 변하는 LED 자극(Kalunga2016)에서 잰 것이다. 그런데 이 저장소의 자극 설계는
변조 깊이를 상한 아래로 제한한다(stimulus.py). 밝기가 변하는 폭을 줄인 자극에서도 판별이 되는지를 공개 데이터로 확인한다.
이 데이터의 "깊이"는 한쪽 밝기를 그대로 두고 다른 쪽을 가까이 가져온 비율이라, 이 저장소의 변조 깊이와 정의가 같지 않다.

데이터: Ladouce et al. (2022), Scientific Reports 12:8865. https://doi.org/10.5281/zenodo.5907009
        화면 자극, 32채널 500Hz, 자극 3초. 라이선스 CC BY-NC-SA 4.0(비상업). 먼저 scripts/download_ladouce2022.py로 받는다.
        데이터는 저장소에 넣지 않는다. 여기서는 판별 정확도만 계산해 적는다.

A. 변조 깊이(4명): 자극 12·14·16·18Hz, 깊이 100·80·60·50·40·30%. 깊이마다 4종 판별 정확도.
B. 빠른 깜빡임(12명): 낮은 주파수 12종(8~30Hz)과 높은 주파수 12종(32~46, 54~60Hz)의 12종 판별 정확도.
   높은 주파수는 기본 필터 뱅크와, 높은 주파수에 맞춘 필터 뱅크(28Hz부터, 고조파 2개) 둘 다 본다.

미리 정한 값: 뒤통수 쪽 8채널(O1, Oz, O2, P7, P3, Pz, P4, P8. 이 저장소의 보드가 8채널이라서),
자극 시작 0.14초 뒤부터의 창(시각 반응이 늦게 시작되므로), 창 길이 1·2·2.8초, 50Hz 전원 잡음 제거.
판별기는 학습이 필요 없는 FBCCA 그대로다. 이 데이터에 맞춰 고른 값은 없다.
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
from eegxr.ssvep import FBCCAClassifier  # noqa: E402

DATA = ROOT / "data" / "ladouce2022"
OUT = ROOT / "docs" / "results"
CHANNELS = ("O1", "Oz", "O2", "P7", "P3", "Pz", "P4", "P8")
OFFSET_S = 0.14
WINDOWS = (1.0, 2.0, 2.8)
DEPTHS = (100, 80, 60, 50, 40, 30)
GAZE_SHIFT_S = 0.5  # 정보 전송률을 낼 때 더하는 시선 이동 시간(run_kalunga2016.py와 같게)
BANKS = {
    "default": {},
    "high_tuned": {"n_harmonics": 2, "n_bands": 3, "band_start": 28.0, "upper_hz": 125.0},
}


def load(path: Path):
    """한 파일의 시행들: [(자극 주파수, 뇌파(8채널, 표본))]. 단위는 µV."""
    import mne

    mne.set_log_level("ERROR")
    raw = mne.io.read_raw_eeglab(path, preload=True)
    fs = float(raw.info["sfreq"])
    x = raw.get_data(picks=list(CHANNELS)) * 1e6
    n = int(round(max(WINDOWS) * fs))
    trials = []
    for onset, desc in zip(raw.annotations.onset, raw.annotations.description):
        try:
            f = float(desc)
        except ValueError:
            continue
        a = int(round((onset + OFFSET_S) * fs))
        if a + n <= x.shape[1]:
            trials.append((f, x[:, a:a + n]))
    return trials, fs


def accuracy(trials, fs, bank="default"):
    """창 길이별 정확도와 시행 수."""
    freqs = tuple(sorted({f for f, _ in trials}))
    clf = FBCCAClassifier(freqs, fs, notch_hz=50.0, **BANKS[bank])
    out = {}
    for w in WINDOWS:
        n = int(round(w * fs))
        hits = [freqs[clf.predict(x[:, :n])] == f for f, x in trials]
        out[w] = float(np.mean(hits))
    return out, len(trials), len(freqs)


def mean_sd(v):
    v = np.asarray(v, dtype=float)
    return [round(float(v.mean()), 4), round(float(v.std(ddof=1)), 4) if v.size > 1 else 0.0]


def main() -> int:
    if not DATA.exists():
        print("데이터가 없다. 먼저 scripts/download_ladouce2022.py를 실행한다.")
        return 1
    OUT.mkdir(parents=True, exist_ok=True)

    # ---- A. 변조 깊이
    rows_a = []
    for path in sorted(DATA.glob("P*_low_*.set")):
        subj, depth = map(int, re.match(r"P(\d+)_low_(\d+)", path.name).groups())
        trials, fs = load(path)
        acc, n, k = accuracy(trials, fs)
        for w in WINDOWS:
            rows_a.append({"subject": subj, "depth_pct": depth, "window_s": w, "accuracy": round(acc[w], 4),
                           "n_trials": n, "n_classes": k})
        print(f"  depth P{subj} {depth}%: " + ", ".join(f"{w:g}s {acc[w]:.3f}" for w in WINDOWS), flush=True)

    # ---- B. 낮은 주파수와 높은 주파수
    rows_b = []
    for path in sorted(DATA.glob("P*_low.set")) + sorted(DATA.glob("P*_high.set")):
        subj, band = re.match(r"P(\d+)_(low|high)", path.name).groups()
        trials, fs = load(path)
        for bank in (("default",) if band == "low" else ("default", "high_tuned")):
            acc, n, k = accuracy(trials, fs, bank)
            for w in WINDOWS:
                rows_b.append({"subject": int(subj), "band": band, "filter_bank": bank, "window_s": w,
                               "accuracy": round(acc[w], 4), "n_trials": n, "n_classes": k,
                               "itr_bpm": round(itr_bits_per_min(k, acc[w], w + GAZE_SHIFT_S), 2)})
            print(f"  freq P{subj} {band} {bank}: " + ", ".join(f"{w:g}s {acc[w]:.3f}" for w in WINDOWS), flush=True)

    for name, rows in (("stimulus_depth.csv", rows_a), ("stimulus_frequency.csv", rows_b)):
        with (OUT / name).open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    def a_of(depth, w):
        return [r["accuracy"] for r in rows_a if r["depth_pct"] == depth and r["window_s"] == w]

    def b_of(band, bank, w, key="accuracy"):
        return [r[key] for r in rows_b if r["band"] == band and r["filter_bank"] == bank and r["window_s"] == w]

    by_subject = defaultdict(dict)
    for r in rows_a:
        if r["window_s"] == 2.0:
            by_subject[str(r["subject"])][str(r["depth_pct"])] = r["accuracy"]
    summary = {
        "data": "Ladouce et al. 2022 (Zenodo 5907009, CC BY-NC-SA 4.0). 화면 자극, 500Hz. 평가에만 사용.",
        "settings": {"channels": list(CHANNELS), "offset_s": OFFSET_S, "windows_s": list(WINDOWS), "notch_hz": 50.0,
                     "classifier": "FBCCA(학습 없음)", "filter_banks": BANKS},
        "depth": {
            "subjects": sorted({r["subject"] for r in rows_a}),
            "freqs_hz": [12, 14, 16, 18],
            "trials_per_file": sorted({r["n_trials"] for r in rows_a}),
            "accuracy": {f"{d}pct_{w:g}s": mean_sd(a_of(d, w)) for d in DEPTHS for w in WINDOWS},
            "each_subject_2s": by_subject,
            "note": "4명뿐이다. 평균과 표준편차는 그 4명의 값이다.",
        },
        "frequency": {
            "subjects": len({r["subject"] for r in rows_b}),
            "trials_per_file": sorted({r["n_trials"] for r in rows_b}),
            "accuracy": {f"{band}_{bank}_{w:g}s": mean_sd(b_of(band, bank, w))
                         for band, bank in (("low", "default"), ("high", "default"), ("high", "high_tuned")) for w in WINDOWS},
            "itr_bpm": {f"{band}_{bank}_{w:g}s": mean_sd(b_of(band, bank, w, "itr_bpm"))
                        for band, bank in (("low", "default"), ("high", "default"), ("high", "high_tuned")) for w in WINDOWS},
            "chance": round(1 / 12, 4),
        },
    }
    (OUT / "stimulus_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    plot(summary)
    print(json.dumps({"depth": summary["depth"]["accuracy"], "frequency": summary["frequency"]["accuracy"]},
                     ensure_ascii=False, indent=1))
    return 0


def plot(summary) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": ["Malgun Gothic", "DejaVu Sans"], "axes.unicode_minus": False, "figure.dpi": 150})
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    shades = {1.0: "#A9C1FF", 2.0: "#2F6BFF", 2.8: "#17202B"}

    ax = axes[0]
    xs = np.arange(len(DEPTHS))
    for w in WINDOWS:
        mu = [summary["depth"]["accuracy"][f"{d}pct_{w:g}s"][0] for d in DEPTHS]
        ax.plot(xs, mu, "o-", color=shades[w], label=f"{w:g}초 창")
    for subj, vals in sorted(summary["depth"]["each_subject_2s"].items()):
        ax.plot(xs, [vals[str(d)] for d in DEPTHS], "-", color="#2F6BFF", alpha=0.25, lw=1)
    ax.axhline(0.25, color="gray", ls=":", lw=0.8)
    ax.set(xticks=xs, xticklabels=[f"{d}%" for d in DEPTHS], ylim=(0, 1.02), xlabel="밝기가 변하는 폭 (옅은 선은 사람별, 2초 창)",
           ylabel="정확도", title="밝기가 변하는 폭을 줄여도 판별이 되는가 (4종, 4명 평균)")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left", fontsize=8)

    ax = axes[1]
    series = (("low", "default", "낮은 주파수 8~30Hz", "#2F6BFF"), ("high", "default", "높은 주파수 32~60Hz", "#8B95A1"),
              ("high", "high_tuned", "높은 주파수, 맞춘 필터", "#D93F45"))
    xs = np.arange(len(WINDOWS))
    for j, (band, bank, label, color) in enumerate(series):
        mu = [summary["frequency"]["accuracy"][f"{band}_{bank}_{w:g}s"][0] for w in WINDOWS]
        sd = [summary["frequency"]["accuracy"][f"{band}_{bank}_{w:g}s"][1] for w in WINDOWS]
        ax.bar(xs + (j - 1) * 0.27, mu, width=0.27, yerr=sd, capsize=2, color=color, label=label)
        for x0, v in zip(xs, mu):
            ax.text(x0 + (j - 1) * 0.27, 0.02, f"{100 * v:.0f}", ha="center", color="white", fontsize=8)
    ax.axhline(1 / 12, color="gray", ls=":", lw=0.8)
    ax.set(xticks=xs, xticklabels=[f"{w:g}초 창" for w in WINDOWS], ylim=(0, 1.05), ylabel="정확도",
           title="빠른 깜빡임은 판별이 되는가 (12종, 12명 평균±표준편차)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper left", fontsize=8)

    fig.text(0.99, 0.01, "데이터: Ladouce et al. 2022 (CC BY-NC-SA 4.0) · 뒤통수 쪽 8채널 · 학습 없는 FBCCA", ha="right", fontsize=7, color="gray")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT / "stimulus_comfort.png")
    plt.close(fig)


if __name__ == "__main__":
    if "--plot" in sys.argv:  # 저장된 결과로 그림만 다시 그린다
        plot(json.loads((OUT / "stimulus_summary.json").read_text(encoding="utf-8")))
        raise SystemExit(0)
    raise SystemExit(main())

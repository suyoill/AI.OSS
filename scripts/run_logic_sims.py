"""뇌파가 필요 없는 규칙 시뮬레이션: 깜빡임 총량 상한, 상호 선택과 시계 정렬.

1. 자극량 상한: 사람이 늘거나 가까이 와도 깜빡임 총량(Σ 시야각 면적 x 변조 깊이)이 상한 안에 머무는가.
2. 상호 선택: 두 사람이 거의 같은 때에 서로를 확정했는지를, 무선 지연이 흔들려도 맞게 판단하는가.
   - 도착 시각으로 비교하는 방식과, 각 장치의 시각을 1차 함수(t_p = a x t_m + b)로 맞춘 뒤 비교하는 방식을 견준다.
가정한 값(무선 지연 분포, 표시자 크기 등)은 코드에 적어 두었다. 실제 장치에서 다시 잰다.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from eegxr.clock import ClockMap  # noqa: E402
from eegxr.selector import Command, MutualMatcher  # noqa: E402
from eegxr.stimulus import IndicatorView, limit_dose, stimulus_dose  # noqa: E402

OUT = ROOT / "docs" / "results"
MAX_DEPTH = 0.3
FOV_DEG2 = 90.0 * 90.0
MAX_DOSE = 0.10 * FOV_DEG2 * MAX_DEPTH   # 시야의 10%가 최대 깊이로 변할 때의 자극량
MARKER_M = 0.25                          # 머리 위 표시자의 실제 크기(가정)


def area_deg2(distance_m: float) -> float:
    side = math.degrees(2 * math.atan(MARKER_M / 2 / distance_m))
    return side * side


def sim_dose(rng) -> dict:
    dists = np.linspace(5.0, 0.5, 46)
    approach = {}
    for n in (1, 3, 6):
        ecc = np.linspace(0.0, 30.0, n) if n > 1 else np.array([0.0])
        raw, capped, active = [], [], []
        for d in dists:
            views = [IndicatorView(i, float(e), area_deg2(d), MAX_DEPTH) for i, e in enumerate(ecc)]
            depth = limit_dose(views, MAX_DOSE, MAX_DEPTH)
            raw.append(stimulus_dose(views))
            capped.append(stimulus_dose(views, depth))
            active.append(sum(v > 0 for v in depth.values()))
        approach[n] = {"raw": raw, "capped": capped, "active": active}
    # 무작위 장면 1만 개
    over_raw = over_cap = 0
    kept_center = 0
    n_scene = 10000
    for _ in range(n_scene):
        n = int(rng.integers(1, 9))
        views = [IndicatorView(i, float(rng.uniform(0, 40)), area_deg2(float(rng.uniform(0.5, 5.0))), MAX_DEPTH)
                 for i in range(n)]
        depth = limit_dose(views, MAX_DOSE, MAX_DEPTH)
        over_raw += stimulus_dose(views) > MAX_DOSE + 1e-9
        over_cap += stimulus_dose(views, depth) > MAX_DOSE + 1e-9
        nearest = min(views, key=lambda v: v.eccentricity_deg)
        kept_center += depth[nearest.key] > 0
    return {"max_dose": MAX_DOSE, "distances_m": dists.tolist(), "approach": approach,
            "random_scenes": n_scene, "over_limit_without": over_raw / n_scene,
            "over_limit_with": over_cap / n_scene, "center_indicator_kept": kept_center / n_scene}


def wifi_delay(rng, n):
    """무선 지연(가정): 최소 5ms + 평균 15ms 지수 분포, 5%는 100~400ms 더 늦는다."""
    d = 0.005 + rng.exponential(0.015, n)
    spike = rng.random(n) < 0.05
    d[spike] += rng.uniform(0.1, 0.4, int(spike.sum()))
    return d


def sim_mutual(rng, n_pairs: int = 20000, window_s: float = 2.0) -> dict:
    sync_t = np.arange(0.0, 60.0, 0.02)  # 장치가 50Hz로 뇌파 묶음을 보낸다(동기화에 재사용)
    err_arrival, err_mapped, ok_arrival, ok_mapped, truth_n = [], [], 0, 0, 0
    jitter_naive, jitter_mapped = [], []
    for i in range(n_pairs):
        maps, clocks = [], []
        for _ in range(2):
            a_true = 1 + rng.uniform(-50e-6, 50e-6)
            b_true = rng.uniform(-1000, 1000)
            dev_t = a_true * sync_t + b_true
            arrive = sync_t + wifi_delay(rng, sync_t.size)
            m = ClockMap.fit(dev_t, arrive)
            maps.append(m)
            clocks.append((a_true, b_true))
            if i < 200:
                jitter_naive.append(arrive - sync_t)
                jitter_mapped.append(m.to_host(dev_t) - sync_t)
        t_a = 60.0 + rng.uniform(0, 5)
        delta = rng.uniform(-4.0, 4.0)
        t_b = t_a + delta
        truth = abs(delta) <= window_s
        arr = [t + float(wifi_delay(rng, 1)[0]) for t in (t_a, t_b)]
        mapped = [float(maps[k].to_host(clocks[k][0] * t + clocks[k][1])) for k, t in enumerate((t_a, t_b))]
        err_arrival.append((arr[1] - arr[0]) - delta)
        err_mapped.append((mapped[1] - mapped[0]) - delta)
        truth_n += truth
        for times, counter in ((arr, "a"), (mapped, "m")):
            mm = MutualMatcher(window_s)
            mm.submit(Command(times[0], 100, 201))
            joint = mm.submit(Command(times[1], 201, 100)) is not None
            if counter == "a":
                ok_arrival += joint == truth
            else:
                ok_mapped += joint == truth
    ea, em = np.abs(err_arrival) * 1000, np.abs(err_mapped) * 1000
    jn = np.concatenate(jitter_naive) * 1000
    jm = np.concatenate(jitter_mapped) * 1000
    return {"pairs": n_pairs, "window_s": window_s, "mutual_true_frac": truth_n / n_pairs,
            "time_diff_error_ms": {"arrival": {"p50": float(np.percentile(ea, 50)), "p95": float(np.percentile(ea, 95)),
                                               "max": float(ea.max())},
                                   "mapped": {"p50": float(np.percentile(em, 50)), "p95": float(np.percentile(em, 95)),
                                              "max": float(em.max())}},
            "decision_errors": {"arrival": n_pairs - ok_arrival, "mapped": n_pairs - ok_mapped},
            "sample_time_jitter_ms_std": {"arrival": float(jn.std()), "mapped": float(jm.std())},
            "sample_time_jitter_ms_p95_abs_dev": {"arrival": float(np.percentile(np.abs(jn - np.median(jn)), 95)),
                                                  "mapped": float(np.percentile(np.abs(jm - np.median(jm)), 95))}}


def plot(dose, mutual) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    blue, gray, red, ink = "#2F6BFF", "#AEB6C1", "#E5484D", "#17202B"
    plt.rcParams.update({"font.family": ["Malgun Gothic", "DejaVu Sans"], "axes.unicode_minus": False,
                         "figure.dpi": 150, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": gray, "text.color": ink, "axes.labelcolor": ink,
                         "xtick.color": ink, "ytick.color": ink})
    fig, ax = plt.subplots(figsize=(6.4, 4))
    d = dose["distances_m"]
    for n, ls in ((1, ":"), (3, "--"), (6, "-")):
        ax.plot(d, dose["approach"][n]["raw"], color=red, ls=ls, lw=2, label=f"상한 없음, {n}명")
        ax.plot(d, dose["approach"][n]["capped"], color=blue, ls=ls, lw=2.5, label=f"상한 적용, {n}명")
    ax.axhline(dose["max_dose"], color=ink, lw=0.8)
    ax.text(5.0, dose["max_dose"] * 1.04, "상한", fontsize=9)
    ax.set(xlabel="상대와의 거리 (m)", ylabel="자극량 (면적 x 변조 깊이, deg²)", ylim=(0, dose["max_dose"] * 4),
           title="사람이 다가와도 깜빡임 총량은 상한 안")
    ax.invert_xaxis()
    ax.legend(frameon=False, fontsize=8, ncol=2)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "logic_dose.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.6, 4))
    e = mutual["time_diff_error_ms"]
    xs = np.arange(2)
    ax.bar(xs - 0.2, [e["arrival"]["p50"], e["arrival"]["p95"]], width=0.4, color=gray, label="도착 시각으로 비교")
    ax.bar(xs + 0.2, [e["mapped"]["p50"], e["mapped"]["p95"]], width=0.4, color=blue, label="시계를 맞춘 뒤 비교")
    ax.set(xticks=xs, xticklabels=["중앙값", "95백분위"], ylabel="두 확정 시각 차이의 오차 (ms)",
           title="상호 선택: 확정 시각 차이를 얼마나 정확히 아는가")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(alpha=0.25, axis="y")
    fig.tight_layout()
    fig.savefig(OUT / "logic_mutual.png")
    plt.close(fig)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261127)
    dose = sim_dose(rng)
    mutual = sim_mutual(rng, n_pairs=5000 if "--quick" in sys.argv else 20000)
    plot(dose, mutual)
    slim = {"dose": {k: v for k, v in dose.items() if k not in ("approach", "distances_m")},
            "dose_approach_closest": {str(n): {"raw": round(v["raw"][-1], 1), "capped": round(v["capped"][-1], 1),
                                               "active": v["active"][-1]} for n, v in dose["approach"].items()},
            "mutual": mutual,
            "assumptions": {"marker_m": MARKER_M, "max_depth": MAX_DEPTH, "fov_deg2": FOV_DEG2,
                            "wifi_delay": "5ms + Exp(15ms), 5% +U(100,400)ms", "clock_drift_ppm": 50}}
    (OUT / "logic_summary.json").write_text(json.dumps(slim, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(slim, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

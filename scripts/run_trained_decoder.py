"""보정 회차로 학습한 판별 모델(리만 거리, eegxr.riemann)을 학습 없는 FBCCA와 견준다.

데이터는 run_person_selection.py와 같은 공개 뇌파(Kalunga2016, 12명)다. 먼저 scripts/download_kalunga2016.py로 받는다.

나누기
- 사람마다 첫 회차(약 4분)를 보정 기록으로 쓴다. 학습 모델은 이 회차만 보고 배운다.
- 나머지 25개 회차는 평가에만 쓴다. FBCCA의 임계값도 지금까지처럼 첫 회차로만 정한다.
- 학습 모델의 설계값(대역 폭, 공분산을 줄이는 정도)은 첫 회차 안에서 시행 단위로 나눠 본 결과로 고른다.
  평가 회차의 결과를 보고 고치지 않는다.

견주는 것
1. 창 길이별 자극 3종 정확도(평가 회차, 시행 시작 0.5초 뒤부터의 창)
2. 휴식 포함 판별(실시간 필터, 2초 창, 0.1초마다): 쉬는 중에 잘못 고른 비율, 볼 때 맞게·틀리게·못 고른 비율
3. 전체 흐름 재생: 쉬는 중 선택 상태가 켜진 시간, 보는 사람에게 명령이 간 비율, 가려진 사람에게 간 명령

출처: Kalunga et al. (2016) Neurocomputing 191:55-68, 데이터 CC-BY-4.0 (zenodo.org/records/2392979)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_person_selection as P  # noqa: E402
from eegxr.riemann import MDM, StreamCov, band_filters, covariance, margin_scores, regularize, stack_bands  # noqa: E402
from eegxr.ssvep import FBCCAClassifier, relative_margin  # noqa: E402

OUT = ROOT / "docs" / "results"
CONFIGS = [(hb, sh) for hb in (1.0, 2.0) for sh in (0.05, 0.2)]  # (대역 반폭 Hz, 줄이는 정도)
SUB = 5          # 학습에는 0.5초 간격의 창만 쓴다(0.1초 간격의 창은 서로 거의 같다)
FOLDS = 4
WINDOWS = (1.0, 2.0, 3.0, 4.0, 5.0)
OFFSET_S = 0.5   # run_kalunga2016.py와 같게: 시행 시작 0.5초 뒤부터 자른다
NK = ("normal_correct", "normal_wrong", "normal_none")
LK = ("late_hidden", "late_new", "late_other", "late_none")


def tick_groups(tt, ev):
    """판별 시각마다 그 창이 속한 시행 번호(-1 없음). 같은 시행의 창은 같은 묶음에 둔다."""
    g = np.full(tt.size, -1)
    stim = [(t, c) for t, c in ev if c in P.CODE_F]
    rest = [t for t, c in ev if c == 1]
    if rest and stim:
        m = (tt - P.WINDOW_S >= rest[0] + 1.0) & (tt <= stim[0][0])
        g[m] = ((tt[m] - rest[0]) // P.TRIAL_S).astype(int)
    for k, (t, _) in enumerate(stim):
        g[(tt - P.WINDOW_S >= t + 1.0) & (tt <= t + P.TRIAL_S)] = 100 + k
    return g


def raw_covs(x, fs, hop, half_band, idx=None):
    """판별 시각별 공분산(줄이기 전). idx를 주면 그 판별 번호만 계산한다."""
    sc = StreamCov(fs, x.shape[0], P.FREQS, window_s=P.WINDOW_S, half_band=half_band)
    sc.push(x)
    n_ticks = x.shape[1] // (2 * hop)
    idx = np.arange(n_ticks) if idx is None else np.asarray(idx)
    d = x.shape[0] * len(P.FREQS)
    out, ok = np.zeros((idx.size, d, d)), np.zeros(idx.size, dtype=bool)
    for k, j in enumerate(idx):
        c = sc.raw_cov(2 * (int(j) + 1) * hop)
        if c is not None:
            out[k], ok[k] = c, True
    return out, ok


def cv_score(C, lab, grp, shrink):
    """보정 회차 안에서 시행 단위로 나눠 학습·판별한 균형 정확도(상태별 맞힌 비율의 평균)."""
    Cr = regularize(C, shrink)
    fold = np.full(lab.size, -1)
    for c in np.unique(lab):
        for r, g in enumerate(sorted(set(grp[lab == c].tolist()))):
            fold[(lab == c) & (grp == g)] = r % FOLDS
    pred = np.full(lab.size, -1)
    for f in range(FOLDS):
        tr, te = fold != f, fold == f
        pred[te] = MDM().fit(Cr[tr], lab[tr]).predict(Cr[te])
    return float(np.mean([np.mean(pred[lab == c] == c) for c in np.unique(lab)]))


def decide(S, params):
    """창마다의 판별: 0 = 고르지 않음, 1~3 = 자극. params = (최고 점수 하한, 1·2위 차이 하한)."""
    top, arg = S.max(axis=1), S.argmax(axis=1) + 1
    mar = np.array([relative_margin(s) for s in S])
    return np.where((top >= params[0]) & (mar >= params[1]), arg, 0)


def balanced(dec, lab):
    """상태(휴식, 자극 3종)별로 맞힌 비율의 평균."""
    return float(np.mean([np.mean(dec[lab == c] == c) for c in np.unique(lab)]))


def tick_metrics(S, lab, params):
    """판별 시각 단위의 결과."""
    arg = S.argmax(axis=1) + 1
    dec = decide(S, params)
    stim, rest = lab > 0, lab == 0
    return {"rest_false_select": float(np.mean(dec[rest] != 0)),
            "stim_correct": float(np.mean(dec[stim] == lab[stim])),
            "stim_wrong": float(np.mean((dec[stim] != lab[stim]) & (dec[stim] != 0))),
            "stim_no_select": float(np.mean(dec[stim] == 0)),
            "forced3": float(np.mean(arg[stim] == lab[stim]))}


def mean_sd(values):
    v = np.asarray(values, dtype=float)
    return [round(float(v.mean()), 4), round(float(v.std(ddof=1)), 4)]


def by_subject(rows, key):
    """회차별 값을 사람별로 평균한 뒤, 사람 평균과 표준편차."""
    subj = sorted({r["subject"] for r in rows})
    return mean_sd([np.mean([r[key] for r in rows if r["subject"] == s]) for s in subj])


def window_sweep(runs, fs, subjects, half_band, shrink):
    """창 길이별: 첫 회차의 시행으로 학습하고, 평가 회차 시행의 앞 w초로 판별한다(앞뒤로 거르는 필터)."""
    filters = band_filters(P.FREQS, fs, half_band)
    fbcca = FBCCAClassifier(P.FREQS, fs, notch_hz=50.0)
    step = int(0.5 * fs)
    n_max = int(max(WINDOWS) * fs)
    rows = []
    for s in subjects:
        ep = {}
        for (subj, run), r in runs.items():
            if subj != s:
                continue
            z = stack_bands(r["x"], filters)
            for t, c in r["ev"]:
                a = int(round((t + OFFSET_S) * fs))
                if c in (1, *P.CODE_F) and a + n_max <= z.shape[1]:
                    lab = 0 if c == 1 else 1 + P.FREQS.index(P.CODE_F[c])
                    ep.setdefault(run, []).append((lab, r["x"][:, a:a + n_max], z[:, a:a + n_max]))
        for w in WINDOWS:
            n = int(w * fs)
            covs, labs = [], []
            for lab, _, z in ep[1]:
                for a in range(0, n_max - n + 1, step):
                    covs.append(covariance(z[:, a:a + n], shrink))
                    labs.append(lab)
            model = MDM().fit(np.stack(covs), labs)
            hit_f, hit_m, hit4 = [], [], []
            for run in sorted(ep):
                if run == 1:
                    continue
                for lab, x, z in ep[run]:
                    d = model.distances(covariance(z[:, :n], shrink))
                    hit4.append(int(np.argmin(d)) == lab)
                    if lab > 0:
                        hit_m.append(1 + int(np.argmin(d[1:])) == lab)
                        hit_f.append(1 + int(np.argmax(fbcca.scores(x[:, :n]))) == lab)
            rows.append({"subject": s, "window_s": w, "fbcca": float(np.mean(hit_f)), "trained": float(np.mean(hit_m)),
                         "trained_with_rest": float(np.mean(hit4)), "n_stim_trials": len(hit_f)})
        print(f"  window sweep subject {s:02d}", flush=True)
    return rows


def main() -> int:
    if not P.DATA.exists():
        print("데이터가 없다. 먼저 scripts/download_kalunga2016.py를 실행한다.")
        return 1
    OUT.mkdir(parents=True, exist_ok=True)
    runs = P.load_runs()
    fs = next(iter(runs.values()))["fs"]
    hop = max(1, int(round(0.05 * fs)))
    subjects = sorted({s for s, _ in runs})

    def ticks(key):
        r = runs[key]
        tt = P.tick_times(r["x"].shape[1] // (2 * hop), fs, hop)
        return tt, P.label_ticks(tt, r["ev"])

    # ---- 학습 없는 방식: 점수는 전부, 임계값은 첫 회차로(지금까지와 같다)
    clean = {key: P.score_all(r["x"], fs, hop) for key, r in runs.items()}
    params = {s: P.calibrate(clean[(s, 1)][0], ticks((s, 1))[1]) for s in subjects}
    print("scored clean runs:", len(clean), flush=True)

    # ---- 학습 모델: 첫 회차에서 설계값을 고르고 학습한다
    cal = {}
    for s in subjects:
        tt, lab = ticks((s, 1))
        idx = np.flatnonzero(lab >= 0)[::SUB]
        cal[s] = {"lab": lab[idx], "grp": tick_groups(tt, runs[(s, 1)]["ev"])[idx],
                  "C": {hb: raw_covs(runs[(s, 1)]["x"], fs, hop, hb, idx)[0] for hb in sorted({c[0] for c in CONFIGS})}}
    cv = {cfg: [cv_score(cal[s]["C"][cfg[0]], cal[s]["lab"], cal[s]["grp"], cfg[1]) for s in subjects] for cfg in CONFIGS}
    half_band, shrink = max(CONFIGS, key=lambda c: (round(float(np.mean(cv[c])), 6), -CONFIGS.index(c)))
    models = {s: MDM().fit(regularize(cal[s]["C"][half_band], shrink), cal[s]["lab"]) for s in subjects}
    print("calibration choice:", {f"{c[0]:g}Hz/{c[1]:g}": round(float(np.mean(v)), 4) for c, v in cv.items()},
          "->", (half_band, shrink), flush=True)

    # ---- 사람마다 어느 판별기를 쓸지: 첫 회차의 결과만으로 고른다(같은 창, 상태별 맞힌 비율의 평균)
    # 학습 없는 쪽은 그 회차로 정한 임계값의 결과이고, 학습 모델은 그 회차 안의 교차 검증 결과다.
    choice = {}
    for s in subjects:
        _, lab = ticks((s, 1))
        idx = np.flatnonzero(lab >= 0)[::SUB]
        fb = balanced(decide(clean[(s, 1)][0][idx], params[s]), lab[idx])
        tr = cv[(half_band, shrink)][subjects.index(s)]
        choice[s] = {"fbcca": round(fb, 4), "trained": round(tr, 4), "use": "trained" if tr > fb else "fbcca"}
    print("per-user choice:", {s: c["use"] for s, c in choice.items()}, flush=True)

    def trained_scores(x, s):
        C, ok = raw_covs(x, fs, hop, half_band)
        S = np.zeros((C.shape[0], len(P.FREQS)))
        S[ok] = margin_scores(models[s].distances(regularize(C[ok], shrink)), rest_index=0)
        return S

    # ---- 평가 회차
    tick_rows, clean_rows, replay_rows = [], [], []
    first = {"fbcca": [], "trained": []}
    for (subj, run), r in sorted(runs.items()):
        if run == 1:
            continue
        x, ev = r["x"], r["ev"]
        _, lab = ticks((subj, run))
        keep = lab >= 0
        S0, n_win = clean[(subj, run)]
        St = trained_scores(x, subj)
        et, el = P.emg_inputs(x, fs)
        for name, S, p in (("fbcca", S0, params[subj]), ("trained", St, (0.0, 0.0))):
            tick_rows.append({"subject": subj, "run": run, "method": name, **tick_metrics(S[keep], lab[keep], p)})
            cm = P.clean_metrics(P.replay("ours", S, n_win, fs, hop, et, el, {}, p), ev, None)
            first[name] += cm.pop("first_correct_s")
            clean_rows.append({"subject": subj, "run": run, "method": name, **cm})
        # 턱 힘주기(합성 근전도, 기준 크기)를 넣은 재생: 대본과 난수는 run_person_selection.py와 같다
        rng = np.random.default_rng(1000 * subj + run)
        clenches, hidden = P.make_plan(ev, rng, x.shape[1] / fs)
        xc = P.inject(x, fs, clenches, P.NOMINAL, P.eeg_rms(x, fs), seed=7 * subj + run)
        Sc, n_win = P.score_all(xc, fs, hop)
        et, el = P.emg_inputs(xc, fs)
        for name, S, p in (("fbcca", Sc, params[subj]), ("trained", trained_scores(xc, subj), (0.0, 0.0))):
            o = P.outcomes(P.replay("ours", S, n_win, fs, hop, et, el, hidden, p), clenches)
            replay_rows.append({"subject": subj, "run": run, "method": name,
                                **{k: o.get(k, 0) for k in (*NK, *LK, "none_no_confirm", "none_no_selection", "unplanned")}})
        print(f"  replayed subject {subj:02d} run {run}", flush=True)

    sweep = window_sweep(runs, fs, subjects, half_band, shrink)
    for r in sweep:
        r["chosen"] = r[choice[r["subject"]]["use"]]

    # 사람마다 고른 판별기의 결과 = 그 사람의 줄을 고른 쪽에서 가져온 것
    for rows in (tick_rows, clean_rows, replay_rows):
        rows += [{**r, "method": "chosen"} for r in rows if r["method"] == choice[r["subject"]]["use"]]
    first["chosen"] = []  # 처음 맞게 선택되기까지의 시간은 사람별로 나눠 두지 않아 따로 내지 않는다

    P.write_csv(OUT / "trained_ticks.csv", [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in tick_rows])
    P.write_csv(OUT / "trained_replay.csv", replay_rows)
    P.write_csv(OUT / "trained_windows.csv", [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in sweep])

    def of(rows, name):
        return [r for r in rows if r["method"] == name]

    METHODS = ("fbcca", "trained", "chosen")

    summary = {
        "subjects": len(subjects),
        "protocol": "사람마다 첫 회차로 학습(학습 없는 방식은 임계값만 정함), 나머지 회차로만 평가. 설계값은 첫 회차 안의 교차 검증으로 고름.",
        "evaluation_runs": len({(r["subject"], r["run"]) for r in tick_rows}),
        "calibration": {
            "labelled_seconds_per_person": mean_sd([cal[s]["lab"].size * SUB * 2 * hop / fs for s in subjects]),
            "training_windows_per_person": mean_sd([cal[s]["lab"].size for s in subjects]),
            "cv_balanced_accuracy": {f"half_band_{c[0]:g}Hz_shrink_{c[1]:g}": mean_sd(v) for c, v in cv.items()},
            "chosen": {"half_band_hz": half_band, "shrink": shrink},
        },
        "per_user_choice": {
            "rule": "첫 회차의 같은 창에서 상태별 맞힌 비율의 평균이 더 높은 판별기를 그 사람에게 쓴다. 평가 회차는 보지 않는다.",
            "scores_on_first_run": {str(s): choice[s] for s in subjects},
            "users_given_trained_model": [s for s in subjects if choice[s]["use"] == "trained"],
        },
        "window_sweep": {f"{m}_{w:g}s": mean_sd([r[m] for r in sweep if r["window_s"] == w])
                         for m in ("fbcca", "trained", "trained_with_rest", "chosen") for w in WINDOWS},
        "ticks": {name: {k: by_subject(of(tick_rows, name), k)
                         for k in ("forced3", "rest_false_select", "stim_correct", "stim_wrong", "stim_no_select")}
                  for name in METHODS},
        "replay_clean": {name: {
            "minutes": round(sum(r["total_s"] for r in of(clean_rows, name)) / 60, 1),
            "rest_minutes": round(sum(r["rest_s"] for r in of(clean_rows, name)) / 60, 1),
            "rest_selected_time_frac": round(float(np.mean([r["rest_selected_frac"] for r in of(clean_rows, name)])), 4),
            "rest_selected_time_frac_by_subject": by_subject(of(clean_rows, name), "rest_selected_frac"),
            "rest_commands": sum(r["rest_commands"] for r in of(clean_rows, name)),
            "commands": sum(r["commands_total"] for r in of(clean_rows, name)),
            "stim_selected_correct": round(float(np.mean([r["stim_selected_correct"] for r in of(clean_rows, name)])), 4),
            "stim_selected_wrong": round(float(np.mean([r["stim_selected_wrong"] for r in of(clean_rows, name)])), 4),
            "stim_selected_none": round(float(np.mean([r["stim_selected_none"] for r in of(clean_rows, name)])), 4),
            "reached": round(float(np.mean([r["reached"] for r in of(clean_rows, name)])), 4),
            "first_correct_s_median": round(float(np.median(first[name])), 2) if first[name] else None,
        } for name in METHODS},
        "replay_with_clench": {name: {
            "deliver": {**P.pooled(of(replay_rows, name), NK),
                        "correct_by_subject": P.per_subject_rate(of(replay_rows, name), "normal_correct", NK)},
            "hidden": P.pooled(of(replay_rows, name), LK),
            "none_no_confirm": sum(r["none_no_confirm"] for r in of(replay_rows, name)),
            "none_no_selection": sum(r["none_no_selection"] for r in of(replay_rows, name)),
            "unplanned": sum(r["unplanned"] for r in of(replay_rows, name)),
        } for name in METHODS},
        "deliver_correct_each_subject": {name: {
            str(s): round(sum(r["normal_correct"] for r in of(replay_rows, name) if r["subject"] == s)
                          / max(1, sum(r[k] for r in of(replay_rows, name) if r["subject"] == s for k in NK)), 4)
            for s in subjects} for name in METHODS},
        "note": "평균, 표준편차(사람 12명 기준). 턱 힘주기는 합성 근전도(뇌파 RMS의 5배), 가림은 장면 대본이다.",
    }
    (OUT / "trained_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    plot(summary)
    print(json.dumps({k: summary[k] for k in ("calibration", "per_user_choice", "window_sweep", "ticks", "replay_clean",
                                              "replay_with_clench")}, ensure_ascii=False, indent=1))
    return 0


def plot(summary) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": ["Malgun Gothic", "DejaVu Sans"], "axes.unicode_minus": False, "figure.dpi": 150})
    names = {"fbcca": "학습 없음 (FBCCA)", "trained": "보정 회차로 학습 (리만 거리)", "chosen": "사람마다 더 나은 쪽"}
    colors = {"fbcca": "#8B95A1", "trained": "#D93F45", "chosen": "#2F6BFF"}
    order = ("fbcca", "trained", "chosen")
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))

    ax = axes[0]
    for m in order:
        mu = [summary["window_sweep"][f"{m}_{w:g}s"][0] for w in WINDOWS]
        ax.plot(WINDOWS, mu, "o-", color=colors[m], label=names[m])
    ax.axhline(1 / 3, color="gray", ls=":", lw=0.8)
    ax.set(title="자극 3종 정확도 (평가 회차, 12명 평균)", xlabel="판별 창 길이 (초)", ylabel="정확도", ylim=(0, 1.02))
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=8)

    def bars(ax, keys, title):
        xs = np.arange(len(keys))
        for j, m in enumerate(order):
            v = [f(m) for _, f in keys]
            ax.bar(xs + (j - 1) * 0.27, v, width=0.27, color=colors[m])
            for x0, val in zip(xs, v):
                ax.text(x0 + (j - 1) * 0.27, val + 0.015, f"{100 * val:.0f}", ha="center", fontsize=7)
        ax.set(xticks=xs, ylim=(0, 1.0), ylabel="비율", title=title)
        ax.set_xticklabels([k for k, _ in keys], fontsize=8)
        ax.grid(axis="y", alpha=0.3)

    tk = summary["ticks"]
    bars(axes[1], [("쉬는 중\n잘못 고름", lambda m: tk[m]["rest_false_select"][0]),
                   ("볼 때\n맞게 고름", lambda m: tk[m]["stim_correct"][0]),
                   ("볼 때\n틀리게 고름", lambda m: tk[m]["stim_wrong"][0]),
                   ("볼 때\n못 고름", lambda m: tk[m]["stim_no_select"][0])], "2초 창 하나의 판별 (0.1초마다)")
    rc, rw = summary["replay_clean"], summary["replay_with_clench"]
    bars(axes[2], [("쉬는 중\n선택 상태", lambda m: rc[m]["rest_selected_time_frac"]),
                   ("맞는 사람\n에게 전달", lambda m: rw[m]["deliver"]["normal_correct_rate"]),
                   ("다른 사람\n에게 전달", lambda m: rw[m]["deliver"]["normal_wrong_rate"]),
                   ("가려진 사람\n에게 전달", lambda m: rw[m]["hidden"]["late_hidden_rate"])], "전체 흐름 재생")

    fig.text(0.99, 0.01, "데이터: Kalunga et al. 2016 (CC-BY-4.0) · 첫 회차로 학습, 나머지 회차로 평가", ha="right", fontsize=7, color="gray")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT / "trained_decoder.png")
    plt.close(fig)


if __name__ == "__main__":
    if "--plot" in sys.argv:  # 저장된 결과로 그림만 다시 그린다
        plot(json.loads((OUT / "trained_summary.json").read_text(encoding="utf-8")))
        raise SystemExit(0)
    raise SystemExit(main())

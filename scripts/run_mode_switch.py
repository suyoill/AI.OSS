"""화면 전환 입력을 실제 뇌파로 확인한다: 턱 두 번 힘주기(A)와 전환 표시자 응시(C).

데이터: Kalunga2016(12명, 사람 선택 실험과 같은 기록). 임계값은 사람마다 첫 회차로 정하고 나머지 회차로 평가한다.
고개 기울이기는 run_head_switch.py, 눈 감기는 run_eyes_closed.py에서 본다.

A. 턱 두 번 = 화면 전환, 턱 한 번 = 사람에게 명령 (modes.ClenchPattern, dispatch_clench)
   실제 뇌파에 합성 근전도(한 번 또는 두 번)를 넣고 재생한다. 근전도는 합성이라 크기를 바꿔 가며 본다.
   - 두 번 힘줬을 때 화면이 전환됐는가, 그때 사람에게 명령이 잘못 나갔는가
   - 한 번 힘줬을 때 명령이 맞게 갔는가, 화면이 잘못 전환됐는가
   - 근전도를 넣지 않은 기록에서 저절로 생긴 전환(의도하지 않은 전환)
   비교: 첫 수축을 미루지 않고 바로 확정으로 처리하는 방식

C. 전환 표시자를 바라봐서 전환 (modes.GazeDwell, 근육을 쓰지 않음)
   세 자극 가운데 하나를 전환 표시자로 삼는다(세 가지 경우를 모두 본다).
   0.1초마다의 판별 결과가 그 표시자를 확실하게 가리키는 창이 D초 동안 끊기지 않고 이어지면 전환이다.
   D를 바꿔 가며 성공률, 걸린 시간, 잘못된 전환을 잰다. 비교로, 선택 상태(근거가 끊겨도 3초 유지됨)가
   D초 이어지면 전환하는 방식도 함께 잰다(처음에 이렇게 만들었다가 잘못된 전환이 많아 고쳤다).

사용법:
    python scripts/run_mode_switch.py
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_person_selection as P  # noqa: E402
from eegxr.confirm import ClenchDetector  # noqa: E402
from eegxr.modes import AR, ClenchPattern, GazeDwell, ModeSwitch, dispatch_clench  # noqa: E402
from eegxr.selector import PersonSelector, SelectorConfig  # noqa: E402
from eegxr.tracking import TargetTable  # noqa: E402

OUT = ROOT / "docs" / "results"
PAIR_GAP = 0.6                       # 미리 정한 값. 민감도는 GAPS로 따로 본다
GAPS = (0.4, 0.6, 0.8, 1.0)
DWELLS = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0)
EXAMPLE = (12, 3)
CARRY_S = 1.0                        # 표시자에서 눈을 뗀 직후 이 시간 안의 전환은 직전 응시의 것으로 본다


def make_plan(ev, rng, duration_s):
    """장면 대본: 시행 중의 턱 한 번(사람 확정)과 턱 두 번(화면 전환), 휴식 중의 턱 두 번."""
    stim = [(t, c) for t, c in ev if c in P.CODE_F]
    rest = [t for t, c in ev if c == 1]
    plan = []
    for t, c in stim:
        if t + P.TRIAL_S + 1.5 > duration_s:
            continue
        dev, u = P.DEV[P.CODE_F[c]], rng.random()
        if u < 0.35:
            plan.append({"kind": "single", "t": t + rng.uniform(3.0, 5.0), "d": [rng.uniform(0.2, 0.5)],
                         "gap": 0.0, "looking": dev})
        elif u < 0.70:
            plan.append({"kind": "double", "t": t + rng.uniform(3.0, 4.6),
                         "d": [rng.uniform(0.2, 0.4), rng.uniform(0.2, 0.4)], "gap": rng.uniform(0.2, 0.45),
                         "looking": dev})
    if rest and stim:
        t, r1 = rest[0] + 3.0 + rng.uniform(2.0, 5.0), stim[0][0] - 3.0
        while t < r1:
            plan.append({"kind": "double", "t": t, "d": [rng.uniform(0.2, 0.4), rng.uniform(0.2, 0.4)],
                         "gap": rng.uniform(0.2, 0.45), "looking": None})
            t += rng.uniform(9.0, 14.0)
    return sorted(plan, key=lambda c: c["t"])


def bursts_of(plan):
    out = []
    for c in plan:
        out.append({"t": c["t"], "d": c["d"][0]})
        if c["kind"] == "double":
            out.append({"t": c["t"] + c["d"][0] + c["gap"], "d": c["d"][1]})
    return out


def end_of(c) -> float:
    return c["t"] + sum(c["d"]) + c["gap"]


def replay(S, n_win, fs, hop, emg_t, emg_lv, params, defer=True, pair_gap=PAIR_GAP, trace=False):
    """턱 사건을 사람 선택과 화면 전환으로 나눠 보내며 한 회차를 재생한다."""
    cfg = SelectorConfig(window_s=P.WINDOW_S, min_score=params[0], margin=params[1], n_consecutive=P.N_CONSEC)
    table = TargetTable(P.FREQS, stale_s=P.STALE_S)
    sel = PersonSelector(100, table, cfg)
    det, pat, sw = ClenchDetector(), ClenchPattern(pair_gap_s=pair_gap), ModeSwitch()
    idx = {f: i for i, f in enumerate(P.FREQS)}
    out = {"commands": [], "switches": [], "raw_confirms": 0, "singles": 0, "doubles": 0,
           "minutes": float(emg_t[-1]) / 60.0}
    if trace:
        out.update(times=[], selected=[], mode=[])
    last_confirm, onset_t = None, 0.0
    for i, t in enumerate(emg_t):
        t = float(t)
        for dev in P.PEERS:
            table.update_position(dev, t)
        sel.tick(t)
        evs = det.update(t, *np.atleast_1d(emg_lv[i]))
        out["raw_confirms"] += sum(e[0] == "confirm" for e in evs)
        if defer:
            pev = pat.update(t, evs)
            out["singles"] += sum(e[0] == "single" for e in pev)
            out["doubles"] += sum(e[0] == "double" for e in pev)
            res = dispatch_clench(pev, sel, sw)
        else:
            # 비교 방식: 수축마다 바로 확정으로 처리한다. 직전 확정 뒤 pair_gap 안에 시작된 수축이 확정되면 전환도 한다
            res = []
            for e in evs:
                if e[0] == "onset":
                    sel.on_clench("onset", e[1])
                    onset_t = e[1]
                elif e[0] == "confirm":
                    cmd = sel.on_clench("confirm", e[1], e[2])
                    if cmd is not None:
                        res.append(("command", e[1], cmd))
                    if last_confirm is not None and onset_t - last_confirm <= pair_gap:
                        res += sw.on_input(e[1], "double_clench")
                        last_confirm = None
                    else:
                        last_confirm = e[1]
                else:
                    sel.on_clench(e[0], e[1], *e[2:])
        for r in res:
            if r[0] == "command":
                out["commands"].append((r[1], r[2].target))
            elif r[0] == "switch":
                out["switches"].append(r[1])
        if i % 2 == 1 and sel.window_usable(t):
            freqs = [f for f, _ in sel.eligible(t)]
            j = int(round(t * fs / (2 * hop))) - 1
            if 0 <= j < S.shape[0] and 2 * (j + 1) * hop >= n_win:
                sel.on_scores(t, freqs, S[j, [idx[f] for f in freqs]])
        if trace:
            out["times"].append(t)
            out["selected"].append(sel.selected or 0)
            out["mode"].append(0 if sw.mode == AR else 1)
    return out


def outcomes(res, plan, pair_gap=PAIR_GAP):
    o, used_c, used_s, lat_sw, lat_cmd = Counter(), set(), set(), [], []
    for c in plan:
        end = end_of(c)
        cmds = [i for i, (t, _) in enumerate(res["commands"]) if c["t"] <= t <= end + pair_gap + 1.0]
        sws = [i for i, t in enumerate(res["switches"]) if c["t"] <= t <= end + pair_gap + 1.0]
        used_c.update(cmds)
        used_s.update(sws)
        if c["kind"] == "double":
            where = "rest" if c["looking"] is None else "trial"
            o[f"double_{where}_n"] += 1
            o[f"double_{where}_switched"] += bool(sws)
            o[f"double_{where}_command"] += bool(cmds)   # 전환하려다 사람에게 나간 명령
            if sws:
                lat_sw.append(res["switches"][sws[0]] - c["t"])
        else:
            o["single_n"] += 1
            target = res["commands"][cmds[0]][1] if cmds else None
            o["single_" + ("none" if target is None else "correct" if target == c["looking"] else "wrong")] += 1
            o["single_switched"] += bool(sws)             # 확정하려다 화면이 전환됨
            if cmds:
                lat_cmd.append(res["commands"][cmds[0]][0] - end)
    o["unplanned_switch"] = len(res["switches"]) - len(used_s)
    o["unplanned_command"] = len(res["commands"]) - len(used_c)
    return o, lat_sw, lat_cmd


def decisions(S, n_win, fs, hop, params):
    """0.1초마다의 판별 결과: 확실하면 그 장치, 아니면 0. (시각, 장치) 배열을 돌려준다."""
    tt = P.tick_times(S.shape[0], fs, hop)
    top, arg = S.max(axis=1), S.argmax(axis=1)
    mar = np.array([P.relative_margin(s) for s in S])
    ok = (top >= params[0]) & (mar >= params[1]) & (tt * fs >= n_win)
    dev = np.array([P.DEV[P.FREQS[i]] for i in arg])
    return tt, np.where(ok, dev, 0)


def gaze_eval(times, selected, ev, dwell):
    """전환 표시자 응시: 세 자극을 차례로 전환 표시자로 삼아 성공과 잘못된 전환을 센다.

    selected: 시각별로 GazeDwell에 넣을 값(창마다의 판별 결과, 또는 비교용으로 선택 상태).
    """
    stim = [(t, c) for t, c in ev if c in P.CODE_F]
    rest = [t for t, c in ev if c == 1]
    dt = float(np.median(np.diff(times)))
    o, first = Counter(), []
    for f_sw in P.FREQS:
        dev = P.DEV[f_sw]
        gd = GazeDwell(target=dev, dwell_s=dwell)
        fires = np.array([t for t, s in zip(times, selected) if gd.update(float(t), int(s) or None)])
        own = np.zeros(times.size, dtype=bool)       # 전환 표시자를 보던 시행(+ 직후 여유 시간)
        other = np.zeros(times.size, dtype=bool)     # 다른 사람을 보던 시행
        rest_m = np.zeros(times.size, dtype=bool)
        if rest and stim:
            rest_m |= (times >= rest[0] + 1.0) & (times < stim[0][0])
        for t, c in stim:
            if P.CODE_F[c] == f_sw:
                own |= (times >= t) & (times < t + P.TRIAL_S + CARRY_S)
                hit = fires[(fires >= t) & (fires < t + P.TRIAL_S)]
                o["trials"] += 1
                o["success"] += bool(hit.size)
                if hit.size:
                    first.append(float(hit[0] - t))
            else:
                other |= (times >= t) & (times < t + P.TRIAL_S)
        other &= ~own
        rest_m &= ~own
        at = np.searchsorted(times, fires).clip(0, times.size - 1)
        o["false_other"] += int(other[at].sum())
        o["false_rest"] += int(rest_m[at].sum())
        o["other_s"] += float(other.sum() * dt)
        o["rest_s"] += float(rest_m.sum() * dt)
    return o, first


def rate(n, d):
    return round(n / d, 4) if d else None


def main() -> int:
    if not P.DATA.exists():
        print("데이터가 없다. 먼저 scripts/download_kalunga2016.py를 실행한다.")
        return 1
    runs = P.load_runs()
    fs = next(iter(runs.values()))["fs"]
    hop = max(1, int(round(0.05 * fs)))
    subjects = sorted({s for s, _ in runs})
    clean = {key: P.score_all(r["x"], fs, hop) for key, r in runs.items()}
    params = {s: P.calibrate(clean[(s, 1)][0], P.label_ticks(P.tick_times(clean[(s, 1)][0].shape[0], fs, hop),
                                                             runs[(s, 1)]["ev"])) for s in subjects}
    rows, lat = [], {"switch": [], "command": [], "command_naive": []}
    clean_tot = {m: Counter() for m in ("defer", "naive")}
    gaze = {k: {d: Counter() for d in DWELLS} for k in ("decision", "latched")}
    gaze_first = {k: {d: [] for d in DWELLS} for k in ("decision", "latched")}
    gap_rows = {g: Counter() for g in GAPS}
    example = None
    for (subj, run), r in sorted(runs.items()):
        if run == 1:
            continue
        x, ev = r["x"], r["ev"]
        ref = P.eeg_rms(x, fs)
        rng = np.random.default_rng(5000 * subj + run)
        plan = make_plan(ev, rng, x.shape[1] / fs)
        S0, n_win = clean[(subj, run)]
        et, el = P.emg_inputs(x, fs)
        # 근전도를 넣지 않은 기록: 저절로 생긴 전환·명령, 그리고 응시 전환(C)
        for mode in ("defer", "naive"):
            res0 = replay(S0, n_win, fs, hop, et, el, params[subj], defer=mode == "defer")
            c = clean_tot[mode]
            c["minutes"] += res0["minutes"]
            c["raw_confirms"] += res0["raw_confirms"]
            c["switches"] += len(res0["switches"])
            c["commands"] += len(res0["commands"])
        sel0 = P.replay("ours", S0, n_win, fs, hop, et, el, {}, params[subj])
        tt, dec = decisions(S0, n_win, fs, hop, params[subj])
        for d in DWELLS:
            for kind, (ta, va) in (("decision", (tt, dec)), ("latched", (sel0.times, sel0.selected))):
                o, first = gaze_eval(ta, va, ev, d)
                gaze[kind][d].update(o)
                gaze_first[kind][d] += first
        # 합성 근전도를 넣은 기록
        for level in P.LEVELS:
            xc = P.inject(x, fs, bursts_of(plan), level, ref, seed=11 * subj + run)
            S, n_win = P.score_all(xc, fs, hop)
            et, el = P.emg_inputs(xc, fs)
            for mode in (("defer", "naive") if level == P.NOMINAL else ("defer",)):
                res = replay(S, n_win, fs, hop, et, el, params[subj], defer=mode == "defer")
                o, lat_sw, lat_cmd = outcomes(res, plan)
                rows.append({"subject": subj, "run": run, "level": level, "mode": mode, **o})
                if level == P.NOMINAL:
                    if mode == "defer":
                        lat["switch"] += lat_sw
                        lat["command"] += lat_cmd
                    else:
                        lat["command_naive"] += lat_cmd
            if level == P.NOMINAL:
                for g in GAPS:
                    res = replay(S, n_win, fs, hop, et, el, params[subj], pair_gap=g)
                    gap_rows[g].update(outcomes(res, plan, g)[0])
                if (subj, run) == EXAMPLE:
                    example = (replay(S, n_win, fs, hop, et, el, params[subj], trace=True), plan, ev)
        print(f"  replayed subject {subj:02d} run {run}")

    keys = sorted({k for row in rows for k in row} - {"subject", "run", "level", "mode"})
    with (OUT / "mode_switch_replay.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["subject", "run", "level", "mode"] + keys, restval=0)
        w.writeheader()
        w.writerows(rows)

    def pooled(level, mode):
        c = Counter()
        for row in rows:
            if row["level"] == level and row["mode"] == mode:
                c.update({k: v for k, v in row.items() if k in keys})
        return c

    def describe(c):
        n_d = c["double_rest_n"] + c["double_trial_n"]
        return {
            "double_n": n_d,
            "double_switched": rate(c["double_rest_switched"] + c["double_trial_switched"], n_d),
            "double_rest_n": c["double_rest_n"], "double_rest_switched": rate(c["double_rest_switched"], c["double_rest_n"]),
            "double_trial_n": c["double_trial_n"],
            "double_trial_switched": rate(c["double_trial_switched"], c["double_trial_n"]),
            "double_sent_command": c["double_rest_command"] + c["double_trial_command"],
            "double_sent_command_rate": rate(c["double_rest_command"] + c["double_trial_command"], n_d),
            "single_n": c["single_n"], "single_correct": rate(c["single_correct"], c["single_n"]),
            "single_wrong": rate(c["single_wrong"], c["single_n"]), "single_none": rate(c["single_none"], c["single_n"]),
            "single_switched": c["single_switched"],
            "unplanned_switch": c["unplanned_switch"], "unplanned_command": c["unplanned_command"],
        }

    by_subject = []
    for s in subjects:
        c = Counter()
        for row in rows:
            if row["subject"] == s and row["level"] == P.NOMINAL and row["mode"] == "defer":
                c.update({k: v for k, v in row.items() if k in keys})
        n_d = c["double_rest_n"] + c["double_trial_n"]
        by_subject.append((c["double_rest_switched"] + c["double_trial_switched"]) / n_d)

    def clean_desc(c):
        return {"minutes": round(c["minutes"], 1), "single_clench_detections": c["raw_confirms"],
                "switches": c["switches"], "commands": c["commands"],
                "switches_per_hour": round(60 * c["switches"] / c["minutes"], 2),
                "single_detections_per_hour": round(60 * c["raw_confirms"] / c["minutes"], 2)}

    def med(v):
        return round(float(np.median(v)), 2) if v else None

    summary = {
        "data": "Kalunga2016 12명, 평가 회차(첫 회차 제외). 근전도는 합성, 기본 크기는 뇌파 RMS의 5배",
        "pair_gap_s": PAIR_GAP,
        "A": {
            "nominal": describe(pooled(P.NOMINAL, "defer")),
            "nominal_naive": describe(pooled(P.NOMINAL, "naive")),
            "by_level": {str(lv): describe(pooled(lv, "defer")) for lv in P.LEVELS},
            "by_pair_gap": {str(g): describe(c) for g, c in gap_rows.items()},
            "switch_rate_by_subject_mean_sd": [round(float(np.mean(by_subject)), 4), round(float(np.std(by_subject)), 4)],
            "switch_rate_by_subject_range": [round(min(by_subject), 4), round(max(by_subject), 4)],
            "latency_s": {"switch_from_first_clench_median": med(lat["switch"]),
                          "command_after_clench_end_median": med(lat["command"]),
                          "command_after_clench_end_median_naive": med(lat["command_naive"])},
            "no_injected_emg": {m: clean_desc(c) for m, c in clean_tot.items()},
        },
        "C": {
            "note": "세 자극을 차례로 전환 표시자로 삼음. 표시자에서 눈을 뗀 뒤 1초 안의 전환은 직전 응시의 것으로 봄",
            **{name: {str(d): {
                "trials": c["trials"], "success": rate(c["success"], c["trials"]),
                "time_to_switch_median_s": med(gaze_first[kind][d]),
                "false_while_looking_at_others": c["false_other"], "others_minutes": round(c["other_s"] / 60, 1),
                "false_at_rest": c["false_rest"], "rest_minutes": round(c["rest_s"] / 60, 1),
                "false_per_hour": round(3600 * (c["false_other"] + c["false_rest"]) / (c["other_s"] + c["rest_s"]), 2),
                "false_per_hour_at_rest": round(3600 * c["false_rest"] / c["rest_s"], 2),
                "false_per_hour_looking_at_others": round(3600 * c["false_other"] / c["other_s"], 2),
            } for d, c in gaze[kind].items()} for name, kind in (("by_dwell", "decision"),
                                                                 ("by_dwell_latched_selection", "latched"))},
        },
    }
    (OUT / "mode_switch_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    if example:
        plot_example(*example)
    brief = {"A": {k: summary["A"][k] for k in ("nominal", "nominal_naive", "latency_s", "no_injected_emg",
                                                "switch_rate_by_subject_mean_sd", "switch_rate_by_subject_range")},
             "A_levels": {lv: (d["double_switched"], d["single_correct"]) for lv, d in summary["A"]["by_level"].items()},
             "A_gaps": {g: (d["double_switched"], d["double_sent_command"], d["unplanned_switch"])
                        for g, d in summary["A"]["by_pair_gap"].items()},
             "C": summary["C"]["by_dwell"], "C_latched": summary["C"]["by_dwell_latched_selection"]}
    print(json.dumps(brief, ensure_ascii=False, indent=1))
    return 0


def plot_example(res, plan, ev) -> None:
    """한 회차의 한 장면: 턱 한 번은 사람에게 명령, 턱 두 번은 화면 전환."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    blue, red, ink, soft = "#2F6BFF", "#E5484D", "#17202B", "#E3E8EF"
    plt.rcParams.update({"font.family": ["Malgun Gothic", "DejaVu Sans"], "axes.unicode_minus": False})
    doubles = [c for c in plan if c["kind"] == "double" and c["looking"] is not None]
    singles = [c for c in plan if c["kind"] == "single"]
    if not doubles or not singles:
        return
    # 턱 한 번과 두 번이 가장 가까이 붙어 있는 구간을 고른다
    pair = min(((abs(d["t"] - s["t"]), d, s) for d in doubles for s in singles), key=lambda p: p[0])
    t0 = min(pair[1]["t"], pair[2]["t"]) - 5.0
    t1 = max(pair[1]["t"], pair[2]["t"]) + 5.0
    times, sel, mode = np.array(res["times"]), np.array(res["selected"]), np.array(res["mode"])
    names = {P.PEERS[0]: "A", P.PEERS[1]: "B", P.PEERS[2]: "C"}
    stim = [(t, c) for t, c in ev if c in P.CODE_F]
    fig, ax = plt.subplots(figsize=(10, 3.4))

    def spans(values, y, color_of, label_of):
        m = (times >= t0) & (times <= t1)
        tt, vv = times[m], values[m]
        start = 0
        for i in range(1, len(vv) + 1):
            if i == len(vv) or vv[i] != vv[start]:
                color = color_of(vv[start])
                if color:
                    ax.barh(y, tt[i - 1] - tt[start], left=tt[start], height=0.5, color=color, edgecolor="white")
                    if tt[i - 1] - tt[start] > 0.7:
                        ax.text((tt[start] + tt[i - 1]) / 2, y, label_of(vv[start]), ha="center", va="center",
                                color="white" if color != soft else ink, fontsize=10, fontweight="bold")
                start = i

    for (ta, ca), nxt in zip(stim, stim[1:] + [(stim[-1][0] + P.TRIAL_S, 0)]):
        a, b = max(ta, t0), min(nxt[0], t1)
        if b > a:
            ax.barh(2, b - a, left=a, height=0.5, color=soft, edgecolor="white")
            ax.text((a + b) / 2, 2, names[P.DEV[P.CODE_F[ca]]], ha="center", va="center", fontsize=11)
    spans(sel, 1, lambda v: blue if v else None, lambda v: names[int(v)])
    spans(mode, 0, lambda v: ink if v else soft, lambda v: "몰입 화면 (VR)" if v else "바깥 화면 (AR)")
    for c in plan:
        if t0 <= c["t"] <= t1:
            for b in bursts_of([c]):
                ax.axvspan(b["t"], b["t"] + b["d"], ymin=0.02, ymax=0.98, color=red, alpha=0.18, lw=0)
            ax.text(c["t"], 2.62, "턱 한 번" if c["kind"] == "single" else "턱 두 번", color=red, fontsize=10,
                    ha="left", va="center", fontweight="bold")
    for t, target in res["commands"]:
        if t0 <= t <= t1:
            ax.plot(t, 1.42, marker="v", color=blue, ms=10)
            ax.text(t + 0.12, 1.45, f"명령 → {names[target]}", color=blue, fontsize=10, va="center", fontweight="bold")
    for t in res["switches"]:
        if t0 <= t <= t1:
            ax.plot(t, 0.42, marker="v", color=ink, ms=10)
            ax.text(t + 0.12, 0.47, "화면 전환", color=ink, fontsize=10, va="center", fontweight="bold")
    ax.set(yticks=[2, 1, 0], yticklabels=["바라본 사람", "선택 상태", "화면"], ylim=(-0.5, 2.95), xlim=(t0, t1),
           xlabel="시간 (초)")
    ax.set_title("턱 한 번은 선택한 사람에게 명령, 턱 두 번은 화면 전환", loc="left", fontsize=11, fontweight="bold")
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(left=False)
    fig.text(0.99, 0.005, "뇌파: Kalunga et al. 2016 (CC-BY-4.0) · 턱 힘주기는 합성 근전도(장면 대본)", ha="right",
             fontsize=7, color="gray")
    fig.tight_layout()
    fig.savefig(OUT / "mode_timeline.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())

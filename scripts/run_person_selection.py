"""실제 공개 뇌파(Kalunga2016, 12명)를 재생해 '뇌파로 사람 선택' 기술을 검증한다.

데이터의 자극 13·17·21Hz를 '상대 사용자 세 명의 표시자'로 본다. 한 시행(6.5초) 동안 한 표시자를 바라보고,
다음 시행에서 다른 표시자로 시선을 옮긴다. 회차의 앞 52초는 아무것도 보지 않는 휴식이다.
헤드셋·카메라가 없으므로 "누가 언제 가려졌는가"는 장면 대본으로 주고, 턱 힘주기는 합성 근전도를
실제 뇌파에 더해 흉내 낸다(크기를 바꿔 가며 본다). 뇌파와 시선 전환 시각은 모두 실제 기록이다.

실험
A. 사라진 사람 문제(임계값 없이, 전체 회차): 시선이 A에서 B로 옮겨간 직후의 창에는 A의 반응이 남아 있다.
   A가 후보에 남으면(기준 방식) A가 1위로 판별된다. A를 후보에서 빼면(본 방법) 그럴 수 없고 B를 더 빨리 맞힌다.
B. 전체 흐름 재생(평가 회차): 추적표 + 후보 한정 + 선택 상태 + 턱 확정 + 명령
   B1. 보는 사람에게 명령이 가는가(시행 중 확정)
   B2. 가려진 사람에게 명령이 가지 않는가(사라진 직후 확정)
   B3. 휴식 중에 명령이 나가지 않는가
C. 판별 고정의 효과: 근전도 크기를 바꿔 가며 고정 있음 / 고정 없음 / 매 창 판별을 비교한다.

임계값(최고 점수 하한, 1·2위 차이)은 사람마다 첫 회차로 정하고 나머지 회차로만 평가한다.
나머지 값은 미리 정했다: 창 2초, 0.1초마다 판별, 연속 5번 일치, 선택 유지 3초, 고정 여유 0.2초,
추적 기준 시간 0.5초, 근육 수축 임계값 3배·5배, 확정 지속 시간 0.15~0.6초.

출처: Kalunga et al. (2016) Neurocomputing 191:55-68, 데이터 CC-BY-4.0 (zenodo.org/records/2392979)
"""
from __future__ import annotations

import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from eegxr.confirm import ClenchDetector, band_rms  # noqa: E402
from eegxr.replay import Scene, run_replay  # noqa: E402
from eegxr.selector import PersonSelector, SelectorConfig  # noqa: E402
from eegxr.ssvep import relative_margin  # noqa: E402
from eegxr.streaming import StreamScorer  # noqa: E402
from eegxr.synth import emg_burst, motion_artifact  # noqa: E402
from eegxr.tracking import TargetTable  # noqa: E402

DATA = ROOT / "data" / "kalunga2016"
OUT = ROOT / "docs" / "results"
FREQS = (13.0, 17.0, 21.0)
CODE_F = {2: 13.0, 4: 17.0, 3: 21.0}
PEERS = (201, 202, 203)
TRIAL_S = 6.5
WINDOW_S = 2.0
N_CONSEC = 5
STALE_S = 0.5
LEFT, RIGHT = [1, 3, 5], [2, 7, 6]   # O1, PO3, PO7 / O2, PO4, PO8
LEVELS = (2.0, 3.0, 5.0, 10.0, 20.0)  # 합성 근전도 크기(뇌파 RMS의 몇 배)
NOMINAL = 5.0
EXAMPLE = (12, 3)  # 그림으로 보여 줄 회차(사람 12, 회차 3)
MODES = {
    # 이름: (SelectorConfig에 덮어쓸 값, 시스템이 가림을 아는가)
    "ours": ({}, True),
    "no_tracking_rule": ({}, False),
    "no_freeze": ({"use_freeze": False}, True),
    "per_window": ({"use_freeze": False, "latch": False, "exclude_clench": False, "n_consecutive": 1}, True),
}


def load_runs():
    import mne

    mne.set_log_level("ERROR")
    runs = {}
    for f in sorted(DATA.glob("subject*_run*_raw.fif")):
        subj, run = map(int, re.match(r"subject(\d+)_run(\d+)", f.name).groups())
        raw = mne.io.read_raw_fif(f, preload=True)
        fs = raw.info["sfreq"]
        ev = mne.find_events(raw, stim_channel="STI 014", shortest_event=1)
        x = raw.get_data(picks="eeg") * 1e6  # 파일의 크기 단위는 믿을 수 없어 상대값으로만 쓴다
        runs[(subj, run)] = {"x": x, "fs": fs, "ev": [(s / fs, int(c)) for s, _, c in ev]}
    return runs


def device_of() -> dict:
    """자극 주파수 -> 상대 장치. 표가 실제로 배정하는 것과 같게 미리 구한다."""
    tb = TargetTable(FREQS, stale_s=STALE_S)
    for d in PEERS:
        tb.update_position(d, 0.0)
    return {p.freq: d for d, p in tb.peers.items()}


DEV = device_of()


def eeg_rms(x, fs) -> float:
    y = sosfiltfilt(butter(4, [1.0, 45.0], btype="bandpass", fs=fs, output="sos"), x, axis=1)
    return float(np.median(y.std(axis=1)))


def score_all(x, fs, hop):
    """판별 시각(0.1초마다)별로 세 주파수의 점수를 한 번만 계산해 둔다. 후보가 바뀌어도 다시 계산하지 않는다."""
    sc = StreamScorer(fs, x.shape[0], window_s=WINDOW_S, notch_hz=50.0)
    sc.push(x)
    n_ticks = x.shape[1] // (2 * hop)
    S = np.zeros((n_ticks, len(FREQS)))
    for j in range(n_ticks):
        end = 2 * (j + 1) * hop
        if end >= sc.n_win:
            S[j] = sc.scores(FREQS, end)
    return S, sc.n_win


def emg_inputs(x, fs):
    t, rms = band_rms(x, fs, notch_hz=50.0)
    return t, np.stack([rms[:, LEFT].mean(axis=1), rms[:, RIGHT].mean(axis=1)], axis=1)


def tick_times(n_ticks, fs, hop):
    return 2 * (np.arange(n_ticks) + 1) * hop / fs


def label_ticks(tt, ev):
    """창 [t-2, t]가 통째로 한 상태에 들어갈 때만 정답을 준다. -1 모름, 0 휴식, 1~3 자극."""
    lab = np.full(tt.size, -1)
    stim = [(t, c) for t, c in ev if c in CODE_F]
    rest = [t for t, c in ev if c == 1]
    if rest and stim:
        lab[(tt - WINDOW_S >= rest[0] + 1.0) & (tt <= stim[0][0])] = 0
    for t, c in stim:
        lab[(tt - WINDOW_S >= t + 1.0) & (tt <= t + TRIAL_S)] = 1 + FREQS.index(CODE_F[c])
    return lab


def calibrate(S, lab):
    """첫 회차에서 임계값 고르기: 자극 창은 맞게 확신하고, 휴식 창은 확신하지 않게."""
    top = S.max(axis=1)
    arg = S.argmax(axis=1) + 1
    mar = np.array([relative_margin(s) for s in S])
    stim, rest = lab > 0, lab == 0
    best, best_p = -9.0, (0.0, 0.0)
    for ms in np.quantile(top[lab >= 0], np.linspace(0.0, 0.95, 20)):
        for mg in np.arange(0.0, 0.51, 0.05):
            conf = (top >= ms) & (mar >= mg)
            obj = (0.5 * np.mean(conf[stim] & (arg[stim] == lab[stim])) + 0.5 * np.mean(~conf[rest])
                   - np.mean(conf[stim] & (arg[stim] != lab[stim])))
            if obj > best:
                best, best_p = obj, (float(ms), float(mg))
    return best_p


def make_plan(ev, rng, duration_s):
    """장면 대본: 시행 중 확정(normal)과, 보던 사람이 가려진 직후의 확정(late)."""
    stim = [(t, c) for t, c in ev if c in CODE_F]
    clenches, hidden = [], defaultdict(list)
    quiet = False
    for k, (t, c) in enumerate(stim):
        if quiet:
            quiet = False
            continue
        dev = DEV[CODE_F[c]]
        if k == len(stim) - 1 or rng.random() < 0.6:
            latest = min(5.5, duration_s - t - 1.5)  # 기록이 끝나기 전에 판정까지 마쳐야 한다
            if latest < 3.5:
                continue
            clenches.append({"t": t + rng.uniform(3.0, latest), "d": rng.uniform(0.2, 0.5), "kind": "normal",
                             "intended": dev})
        else:
            t_next, c_next = stim[k + 1]
            hidden[dev].append((t_next - STALE_S, t_next + 1.5))  # 위치 정보가 끊기는 구간
            clenches.append({"t": t_next + rng.uniform(0.2, 1.0), "d": rng.uniform(0.2, 0.5), "kind": "late",
                             "hidden": dev, "looking": DEV[CODE_F[c_next]]})
            quiet = True
    return clenches, dict(hidden)


def inject(x, fs, clenches, level, ref, seed):
    """합성 근전도(+전극 흔들림)를 실제 뇌파에 더한다. 크기 = level x 뇌파 RMS."""
    rng = np.random.default_rng(seed)
    y = x.copy()
    for c in clenches:
        n0, n = int(round(c["t"] * fs)), int(round(c["d"] * fs))
        y[:, n0:n0 + n] += level * ref * emg_burst(rng, x.shape[0], n, fs)
        m = min(int(0.5 * fs), y.shape[1] - n0)
        y[:, n0:n0 + m] += 0.5 * level * ref * motion_artifact(rng, x.shape[0], m, fs)
    return y


def replay(mode, S, n_win, fs, hop, emg_t, emg_lv, hidden, params):
    over, aware = MODES[mode]
    cfg = SelectorConfig(window_s=WINDOW_S, min_score=params[0], margin=params[1], n_consecutive=N_CONSEC)
    for k, v in over.items():
        setattr(cfg, k, v)
    table = TargetTable(FREQS, stale_s=STALE_S)
    sel = PersonSelector(100, table, cfg)
    idx = {f: i for i, f in enumerate(FREQS)}

    def score_fn(t, freqs):
        j = int(round(t * fs / (2 * hop))) - 1
        if j < 0 or j >= S.shape[0] or 2 * (j + 1) * hop < n_win:
            return None
        return S[j, [idx[f] for f in freqs]]

    scene = Scene(peers=PEERS, hidden=hidden if aware else {})
    return run_replay(scene, sel, score_fn, emg_t, emg_lv, ClenchDetector())


def outcomes(res, clenches):
    out = Counter()
    used = set()
    for c in clenches:
        hit = [i for i, cmd in enumerate(res.commands) if c["t"] <= cmd.t <= c["t"] + c["d"] + 1.0]
        used.update(hit)
        target = res.commands[hit[0]].target if hit else None
        if c["kind"] == "normal":
            key = "none" if target is None else ("correct" if target == c["intended"] else "wrong")
            out["normal_" + key] += 1
            if target is None:  # 전달 안 됨: 확정이 검출되지 않았나, 선택된 사람이 없었나
                confirmed = any(e[0] == "confirm" and c["t"] <= e[1] <= c["t"] + c["d"] + 1.0 for e in res.clench)
                out["none_no_selection" if confirmed else "none_no_confirm"] += 1
        else:
            key = ("none" if target is None else "hidden" if target == c["hidden"]
                   else "new" if target == c["looking"] else "other")
            out["late_" + key] += 1
    out["unplanned"] = len(res.commands) - len(used)
    return out


def clean_metrics(res, ev, tt_states):
    """합성 근전도를 넣지 않은 재생에서: 휴식 중 명령·선택, 자극 중 선택 상태."""
    stim = [(t, c) for t, c in ev if c in CODE_F]
    rest_t = [t for t, c in ev if c == 1]
    r0, r1 = rest_t[0], stim[0][0]
    in_rest = (res.times >= r0 + 1.0) & (res.times < r1)
    m = {"rest_s": float(r1 - r0 - 1.0),
         "rest_commands": sum(1 for c in res.commands if r0 <= c.t < r1),
         "rest_confirms": sum(1 for e in res.clench if e[0] == "confirm" and r0 <= e[1] < r1),
         "rest_selected_frac": float(np.mean(res.selected[in_rest] != 0)),
         "confirms_total": sum(1 for e in res.clench if e[0] == "confirm"),
         "commands_total": len(res.commands), "total_s": float(res.times[-1])}
    ok, bad, none, first = [], [], [], []
    for t, c in stim:
        dev = DEV[CODE_F[c]]
        seg = res.selected[(res.times >= t + 3.0) & (res.times < t + TRIAL_S)]
        ok.append(np.mean(seg == dev))
        bad.append(np.mean((seg != dev) & (seg != 0)))
        none.append(np.mean(seg == 0))
        w = np.flatnonzero((res.times >= t) & (res.times < t + TRIAL_S) & (res.selected == dev))
        if w.size:
            first.append(float(res.times[w[0]] - t))
    m.update(stim_selected_correct=float(np.mean(ok)), stim_selected_wrong=float(np.mean(bad)),
             stim_selected_none=float(np.mean(none)), reached=len(first) / len(stim),
             first_correct_s=first)
    return m


def experiment_a(runs, scores, hop):
    """시선이 A에서 B로 옮겨간 뒤 시간에 따라, 누가 1위로 판별되는가."""
    n_d = 30
    per_subj = defaultdict(lambda: defaultdict(list))
    for (subj, run), r in runs.items():
        S, n_win = scores[(subj, run)]
        fs = r["fs"]
        stim = [(t, c) for t, c in r["ev"] if c in CODE_F]
        for (ta, ca), (tb, cb) in zip(stim, stim[1:]):
            a, b = FREQS.index(CODE_F[ca]), FREQS.index(CODE_F[cb])
            j0 = int(round(tb * fs / (2 * hop)))  # 전환 시각의 판별 번호
            if j0 + n_d >= S.shape[0]:
                continue
            seg = S[j0:j0 + n_d + 1]
            base = seg.argmax(axis=1)
            masked = seg.copy()
            masked[:, a] = -1.0  # 본 방법: 사라진 A는 후보가 아니다
            ours = masked.argmax(axis=1)
            per_subj[subj]["base_stale"].append(base == a)
            per_subj[subj]["base_new"].append(base == b)
            per_subj[subj]["ours_new"].append(ours == b)
    dt = 2 * hop / next(iter(runs.values()))["fs"]
    curves = {k: np.array([np.mean(per_subj[s][k], axis=0) for s in sorted(per_subj)])
              for k in ("base_stale", "base_new", "ours_new")}
    n_trans = sum(len(v["base_stale"]) for v in per_subj.values())
    return np.arange(n_d + 1) * dt, curves, n_trans


def main() -> int:
    if not DATA.exists():
        print("데이터가 없다. 먼저 scripts/download_kalunga2016.py를 실행한다.")
        return 1
    OUT.mkdir(parents=True, exist_ok=True)
    runs = load_runs()
    fs = next(iter(runs.values()))["fs"]
    hop = max(1, int(round(0.05 * fs)))
    subjects = sorted({s for s, _ in runs})

    clean = {}
    for key, r in runs.items():
        clean[key] = score_all(r["x"], fs, hop)
    print("scored clean runs:", len(clean))

    # ---- A
    delays, curves, n_trans = experiment_a(runs, clean, hop)

    # ---- 임계값: 사람마다 첫 회차
    params = {}
    for s in subjects:
        S, _ = clean[(s, 1)]
        params[s] = calibrate(S, label_ticks(tick_times(S.shape[0], fs, hop), runs[(s, 1)]["ev"]))

    # ---- B, C: 평가 회차
    rows, clean_rows = [], []
    first_correct = []
    example = None
    for (subj, run), r in sorted(runs.items()):
        if run == 1:
            continue
        x, ev = r["x"], r["ev"]
        ref = eeg_rms(x, fs)
        rng = np.random.default_rng(1000 * subj + run)
        clenches, hidden = make_plan(ev, rng, x.shape[1] / fs)
        # 근전도를 넣지 않은 재생(휴식·선택 상태 지표)
        S0, n_win = clean[(subj, run)]
        et, el = emg_inputs(x, fs)
        res0 = replay("ours", S0, n_win, fs, hop, et, el, {}, params[subj])
        cm = clean_metrics(res0, ev, None)
        first_correct += cm.pop("first_correct_s")
        clean_rows.append({"subject": subj, "run": run, **cm})
        for level in LEVELS:
            xc = inject(x, fs, clenches, level, ref, seed=7 * subj + run)
            S, n_win = score_all(xc, fs, hop)
            et, el = emg_inputs(xc, fs)
            modes = MODES if level == NOMINAL else ("ours", "no_freeze", "per_window")
            for mode in modes:
                res = replay(mode, S, n_win, fs, hop, et, el, hidden, params[subj])
                o = outcomes(res, clenches)
                rows.append({"subject": subj, "run": run, "level": level, "mode": mode,
                             **{k: o.get(k, 0) for k in ("normal_correct", "normal_wrong", "normal_none",
                                                         "none_no_confirm", "none_no_selection",
                                                         "late_hidden", "late_new", "late_other", "late_none",
                                                         "unplanned")}})
            if level == NOMINAL and (subj, run) == EXAMPLE:
                example = {m: replay(m, S, n_win, fs, hop, et, el, hidden, params[subj])
                           for m in ("ours", "no_tracking_rule")}
                example["plan"] = (clenches, hidden, ev)
        print(f"  replayed subject {subj:02d} run {run}")

    write_csv(OUT / "person_replay.csv", rows)
    write_csv(OUT / "person_clean.csv", clean_rows)
    summary = summarize(rows, clean_rows, first_correct, delays, curves, n_trans, params, subjects)
    (OUT / "person_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    plot(summary, delays, curves)
    if example:
        plot_example(example)
    print(json.dumps({k: summary[k] for k in ("A", "B1", "B2", "B3", "selection_state", "clean_replay")},
                     ensure_ascii=False, indent=1))
    print(json.dumps(summary["C"], ensure_ascii=False))
    return 0


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def pooled(rows, keys, **flt):
    sel = [r for r in rows if all(r[k] == v for k, v in flt.items())]
    tot = {k: sum(r[k] for r in sel) for k in keys}
    n = sum(tot.values())
    return {"n": n, **{k: tot[k] for k in keys}, **{k + "_rate": round(tot[k] / n, 4) if n else None for k in keys}}


def per_subject_rate(rows, num, keys, **flt):
    """사람별 비율의 평균과 표준편차."""
    by = defaultdict(lambda: [0, 0])
    for r in rows:
        if all(r[k] == v for k, v in flt.items()):
            by[r["subject"]][0] += r[num]
            by[r["subject"]][1] += sum(r[k] for k in keys)
    v = np.array([a / b for a, b in by.values() if b])
    return [round(float(v.mean()), 4), round(float(v.std(ddof=1)), 4)]


def summarize(rows, clean_rows, first_correct, delays, curves, n_trans, params, subjects):
    nk = ("normal_correct", "normal_wrong", "normal_none")
    lk = ("late_hidden", "late_new", "late_other", "late_none")

    def at(curve, sec):
        i = int(np.argmin(np.abs(delays - sec)))
        return [round(float(curves[curve][:, i].mean()), 4), round(float(curves[curve][:, i].std(ddof=1)), 4)]

    def first_stable(curve, level=0.75):
        m = curves[curve].mean(axis=0)
        i = np.flatnonzero(m >= level)
        return round(float(delays[i[0]]), 2) if i.size else None

    def by_subject(num, keys, **flt):
        by = defaultdict(lambda: [0, 0])
        for r in rows:
            if all(r[k] == v for k, v in flt.items()):
                by[r["subject"]][0] += r[num]
                by[r["subject"]][1] += sum(r[k] for k in keys)
        return {str(s): round(a / b, 4) for s, (a, b) in sorted(by.items()) if b}

    def total(key, mode):
        return sum(r[key] for r in rows if r["level"] == NOMINAL and r["mode"] == mode)

    rest_s = sum(r["rest_s"] for r in clean_rows)
    summary = {
        "subjects": len(subjects),
        "settings": {"window_s": WINDOW_S, "n_consecutive": N_CONSEC, "stale_s": STALE_S, "select_timeout_s": 3.0,
                     "freeze_margin_s": 0.2, "clench_k": [3.0, 5.0], "clench_duration_s": [0.15, 0.6],
                     "emg_levels": list(LEVELS), "nominal_level": NOMINAL,
                     "thresholds": {str(s): [round(p, 4) for p in params[s]] for s in subjects}},
        "A": {
            "transitions": n_trans,
            "note": "시선이 A에서 B로 옮겨간 뒤 경과 시간별, 1위로 판별된 대상의 비율(12명 평균, 표준편차). 임계값 없음.",
            "stale_top_baseline": {f"{s:g}s": at("base_stale", s) for s in (0.3, 0.5, 1.0, 1.5, 2.0)},
            "stale_top_ours": 0.0,
            "new_top_baseline": {f"{s:g}s": at("base_new", s) for s in (0.5, 1.0, 1.5, 2.0)},
            "new_top_ours": {f"{s:g}s": at("ours_new", s) for s in (0.5, 1.0, 1.5, 2.0)},
            "new_top_reaches_75pct_s": {"baseline": first_stable("base_new"), "ours": first_stable("ours_new")},
        },
        "B1": {m: {**pooled(rows, nk, level=NOMINAL, mode=m),
                   "correct_by_subject": per_subject_rate(rows, "normal_correct", nk, level=NOMINAL, mode=m),
                   "none_no_confirm": total("none_no_confirm", m),
                   "none_no_selection": total("none_no_selection", m)}
               for m in MODES},
        "B1_ours_each_subject": by_subject("normal_correct", nk, level=NOMINAL, mode="ours"),
        "clean_replay": {
            "minutes": round(sum(r["total_s"] for r in clean_rows) / 60, 1),
            "confirm_detections": sum(r["confirms_total"] for r in clean_rows),
            "commands": sum(r["commands_total"] for r in clean_rows),
            "note": "턱 힘주기를 넣지 않은 재생 전체(평가 회차). 여기서 나온 확정 검출과 명령은 모두 의도하지 않은 것이다.",
        },
        "B2": {m: pooled(rows, lk, level=NOMINAL, mode=m) for m in MODES},
        "B3": {"rest_minutes": round(rest_s / 60, 1),
               "commands": sum(r["rest_commands"] for r in clean_rows),
               "confirm_detections": sum(r["rest_confirms"] for r in clean_rows),
               "selected_time_frac": round(float(np.mean([r["rest_selected_frac"] for r in clean_rows])), 4)},
        "selection_state": {
            "correct": round(float(np.mean([r["stim_selected_correct"] for r in clean_rows])), 4),
            "wrong": round(float(np.mean([r["stim_selected_wrong"] for r in clean_rows])), 4),
            "none": round(float(np.mean([r["stim_selected_none"] for r in clean_rows])), 4),
            "reached": round(float(np.mean([r["reached"] for r in clean_rows])), 4),
            "first_correct_s_median": round(float(np.median(first_correct)), 2),
            "note": "근전도를 넣지 않은 재생. 시선 전환 3초 뒤부터 시행 끝까지의 선택 상태 비율.",
        },
        "unplanned_commands_nominal": {m: sum(r["unplanned"] for r in rows if r["level"] == NOMINAL and r["mode"] == m)
                                       for m in MODES},
        "C": {f"{lv:g}": {m: pooled(rows, nk, level=lv, mode=m) for m in ("ours", "no_freeze", "per_window")}
              for lv in LEVELS},
    }
    return summary


def plot(summary, delays, curves) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    blue, gray, red, ink = "#2F6BFF", "#AEB6C1", "#E5484D", "#17202B"
    plt.rcParams.update({"font.family": ["Malgun Gothic", "DejaVu Sans"], "axes.unicode_minus": False,
                         "figure.dpi": 150, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": gray, "text.color": ink, "axes.labelcolor": ink,
                         "xtick.color": ink, "ytick.color": ink})
    credit = "뇌파: Kalunga et al. 2016 (CC-BY-4.0) · 12명 평균"

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    ax = axes[0]
    ax.plot(delays, curves["base_stale"].mean(axis=0), color=red, lw=2.5, label="기준 방식: 사라진 사람이 1위")
    ax.plot(delays, np.zeros_like(delays), color=blue, lw=2.5, label="본 방법: 후보에서 제외(0%)")
    ax.set(title="사라진 사람이 판별 1위로 남는 비율", xlabel="시선을 옮긴 뒤 지난 시간 (초)", ylabel="비율", ylim=(-0.03, 1))
    ax.legend(frameon=False, fontsize=9)
    ax.grid(alpha=0.25)
    ax = axes[1]
    ax.plot(delays, curves["base_new"].mean(axis=0), color=gray, lw=2.5, label="기준 방식")
    ax.plot(delays, curves["ours_new"].mean(axis=0), color=blue, lw=2.5, label="본 방법")
    ax.set(title="새로 바라본 사람이 판별 1위가 되는 비율", xlabel="시선을 옮긴 뒤 지난 시간 (초)", ylim=(0, 1))
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.grid(alpha=0.25)
    fig.text(0.99, 0.01, credit, ha="right", fontsize=7, color="gray")
    fig.tight_layout()
    fig.savefig(OUT / "person_stale.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    ax = axes[0]
    b2 = summary["B2"]
    names = ["no_tracking_rule", "ours"]
    vals = [b2[m]["late_hidden_rate"] or 0 for m in names]
    bars = ax.bar(["기준 방식\n(추적 끊김 처리 없음)", "본 방법"], vals, color=[red, blue], width=0.55)
    for b, m in zip(bars, names):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.02,
                f"{b2[m]['late_hidden']}/{b2[m]['n']}건", ha="center", fontsize=11, fontweight="bold")
    ax.set(title="가려진 사람에게 전달된 명령", ylabel="비율", ylim=(0, 1.05))
    ax = axes[1]
    b1 = summary["B1"]["ours"]
    parts = [b1["normal_correct_rate"], b1["normal_wrong_rate"], b1["normal_none_rate"]]
    bars = ax.bar(["맞는 사람에게", "다른 사람에게", "전달 안 됨"], parts, color=[blue, red, gray], width=0.55)
    for b, v in zip(bars, parts):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.02, f"{v * 100:.1f}%", ha="center",
                fontsize=11, fontweight="bold")
    ax.set(title=f"바라보며 확정했을 때 명령의 행방 (n={b1['n']})", ylim=(0, 1.05))
    fig.text(0.99, 0.01, credit + " · 턱 힘주기는 합성 근전도", ha="right", fontsize=7, color="gray")
    fig.tight_layout()
    fig.savefig(OUT / "person_commands.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.2, 4))
    lv = [float(k) for k in summary["C"]]
    for mode, color, label in (("ours", blue, "본 방법(선택 유지 + 고정)"), ("no_freeze", gray, "고정 없음(선택 유지만)"),
                               ("per_window", red, "매 창 판별(유지·고정 없음)")):
        ax.plot(lv, [summary["C"][f"{x:g}"][mode]["normal_correct_rate"] for x in lv], "o-", color=color, lw=2.5,
                label=label)
    ax.set(xscale="log", xticks=lv, xticklabels=[f"{x:g}배" for x in lv], ylim=(0, 1),
           xlabel="합성 근전도 크기 (뇌파 RMS 대비)", ylabel="맞는 사람에게 전달된 비율",
           title="확정 순간의 근전도와 명령 전달")
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    ax.grid(alpha=0.25)
    fig.text(0.99, 0.01, credit, ha="right", fontsize=7, color="gray")
    fig.tight_layout()
    fig.savefig(OUT / "person_freeze.png")
    plt.close(fig)


def plot_example(example) -> None:
    """한 회차의 한 장면: 누구를 보고 있었고, 시스템은 누구를 선택했고, 명령은 누구에게 갔는가."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    blue, red, ink = "#2F6BFF", "#E5484D", "#17202B"
    plt.rcParams.update({"font.family": ["Malgun Gothic", "DejaVu Sans"], "axes.unicode_minus": False})
    clenches, hidden, ev = example["plan"]
    late = [c for c in clenches if c["kind"] == "late"]
    if not late:
        return
    c0 = late[0]
    t0, t1 = c0["t"] - 9.0, c0["t"] + 6.0
    stim = [(t, c) for t, c in ev if c in CODE_F]
    names = {PEERS[0]: "A", PEERS[1]: "B", PEERS[2]: "C"}
    fig, axes = plt.subplots(2, 1, figsize=(10, 4.6), sharex=True)
    titles = ("기준 방식: 추적이 끊겨도 선택을 그대로 둔다", "본 방법: 추적이 끊기면 후보에서 빼고 선택을 취소한다")
    for ax, mode, title in zip(axes, ("no_tracking_rule", "ours"), titles):
        res = example[mode]
        for (ta, ca), nxt in zip(stim, stim[1:] + [(stim[-1][0] + TRIAL_S, 0)]):
            if nxt[0] < t0 or ta > t1:
                continue
            a, b = max(ta, t0), min(nxt[0], t1)
            ax.barh(1, b - a, left=a, height=0.5, color="#E3E8EF", edgecolor="white")
            ax.text((a + b) / 2, 1, names[DEV[CODE_F[ca]]], ha="center", va="center", fontsize=11)
        m = (res.times >= t0) & (res.times <= t1)
        tt, ss = res.times[m], res.selected[m]
        start = 0
        for i in range(1, len(ss) + 1):
            if i == len(ss) or ss[i] != ss[start]:
                if ss[start]:
                    ax.barh(0, tt[i - 1] - tt[start], left=tt[start], height=0.5, color=blue, edgecolor="white")
                    if tt[i - 1] - tt[start] > 0.6:
                        ax.text((tt[start] + tt[i - 1]) / 2, 0, names[int(ss[start])], ha="center", va="center",
                                color="white", fontsize=11, fontweight="bold")
                start = i
        for dev, spans in hidden.items():
            for a, b in spans:
                if b > t0 and a < t1:
                    ax.axvspan(a + STALE_S, b, color=red, alpha=0.08)
                    ax.text(a + STALE_S + 0.05, 1.42, f"{names[dev]} 가려짐", color=red, fontsize=9, va="center")
        for c in clenches:
            if t0 <= c["t"] <= t1:
                ax.axvline(c["t"], color=ink, lw=1.2, ls="--")
                ax.text(c["t"] + 0.05, -0.58, "턱 힘주기", fontsize=9, va="center")
        for cmd in res.commands:
            if t0 <= cmd.t <= t1:
                bad = any(a <= cmd.t <= b for a, b in hidden.get(cmd.target, ()))
                ax.plot(cmd.t, -0.25, marker="v", color=red if bad else blue, ms=11)
                ax.text(cmd.t + 0.12, -0.25, f"명령 → {names[cmd.target]}" + (" (가려진 사람)" if bad else ""),
                        color=red if bad else blue, fontsize=10, va="center", fontweight="bold")
        ax.set(yticks=[1, 0], yticklabels=["바라본 사람", "선택 상태"], ylim=(-0.85, 1.6), xlim=(t0, t1))
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(left=False)
    axes[1].set_xlabel("시간 (초)")
    fig.text(0.99, 0.005, "뇌파: Kalunga et al. 2016 (CC-BY-4.0) · 가림과 턱 힘주기는 장면 대본", ha="right",
             fontsize=7, color="gray")
    fig.tight_layout()
    fig.savefig(OUT / "person_timeline.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())

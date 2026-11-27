"""뇌파로 고르고, 고개를 끄덕여 확정한다: 실제 뇌파와 실제 이어폰 동작 기록을 함께 재생한다.

- 뇌파: Kalunga2016(12명)의 평가 회차. 누구를 보는지는 실제 기록 그대로다(run_person_selection.py와 같음).
- 고개 동작: EarSet(이어폰 관성 센서)의 평가 참가자 20명. 확정할 때는 그 사람의 실제 끄덕임 한 번을,
  취소할 때는 실제 가로젓기 한 번을, 나머지 시간에는 앉아서 다른 동작(가만히·눈·눈썹·입·삼키기·씹기)을 하던 기록을 넣는다.
- 뇌파를 낸 사람과 고개를 움직인 사람은 서로 다른 사람이다. 실제로 끄덕일 때 뇌파에 생기는 잡음은 들어 있지 않다.

장면
- 바라보며 끄덕임: 보는 사람에게 명령이 가야 한다.
- 보던 사람이 가려진 직후 끄덕임: 가려진 사람에게 가면 안 된다.
- 바라보다 가로젓기: 선택이 취소되고 명령이 나가지 않아야 한다.
- 휴식: 명령이 나가지 않아야 한다.

먼저 run_earset_gestures.py를 돌려 인식 규칙의 값(docs/results/gesture_summary.json)을 만들어 둔다.
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_earset_gestures as G  # noqa: E402
import run_person_selection as P  # noqa: E402
from eegxr.motion import HeadGestureDetector, estimate_pitch_axis, head_frame_rates, to_confirm_events  # noqa: E402
from eegxr.replay import ScheduledDetector, Scene, run_replay  # noqa: E402
from eegxr.selector import PersonSelector, SelectorConfig  # noqa: E402
from eegxr.tracking import TargetTable  # noqa: E402

OUT = ROOT / "docs" / "results"
IMU_FS = 100.0
PAD_S = 0.3
EXAMPLE = (12, 3)


def wearer_clips(ds: G.EarSet, pid: int, ear: str = "left"):
    """한 착용자의 실제 끄덕임·가로젓기 조각들과, 앉아서 다른 동작을 하던 기록(머리 기준 각속도)."""
    t, acc, gyro = ds.load(pid, "nod", ear)
    axis = estimate_pitch_axis(gyro[t < G.CAL_S])
    clips = {}
    for act in ("nod", "shake"):
        t, acc, gyro = ds.load(pid, act, ear)
        rates = head_frame_rates(gyro, acc, axis, IMU_FS)
        out = []
        for a, b in G.bursts(t, gyro):
            if act == "nod" and a < G.CAL_S + 1.0:
                continue
            m = (t >= a - PAD_S) & (t <= b + PAD_S)
            if m.sum() > 10 and np.diff(t[m]).max() < 0.05 and b - a < 6.0:
                out.append(rates[m])
        clips[act] = out
    idle = []
    for group in G.SEATED:
        for act in G.NEG_GROUPS[group]:
            rec = ds.load(pid, act, ear)
            if rec is not None:
                t, acc, gyro = rec
                idle.append(head_frame_rates(gyro, acc, axis, IMU_FS))
    return clips, np.concatenate(idle)


def make_plan(ev, rng, duration_s):
    """끄덕여 확정(normal), 가려진 직후 끄덕임(late), 가로저어 취소(cancel)."""
    stim = [(t, c) for t, c in ev if c in P.CODE_F]
    plan, hidden = [], defaultdict(list)
    quiet = False
    for k, (t, c) in enumerate(stim):
        if quiet:
            quiet = False
            continue
        dev = P.DEV[P.CODE_F[c]]
        latest = min(5.0, duration_s - t - 3.0)
        u = rng.random()
        if k < len(stim) - 1 and u >= 0.8:
            t_next, c_next = stim[k + 1]
            hidden[dev].append((t_next - P.STALE_S, t_next + 1.5))
            plan.append({"t": t_next + rng.uniform(0.2, 0.8), "kind": "late", "gesture": "nod", "hidden": dev,
                         "looking": P.DEV[P.CODE_F[c_next]]})
            quiet = True
        elif latest >= 3.5:
            kind = "normal" if u < 0.6 else "cancel"
            plan.append({"t": t + rng.uniform(3.0, latest), "kind": kind,
                         "gesture": "nod" if kind == "normal" else "shake", "intended": dev})
    return plan, dict(hidden)


def imu_timeline(duration_s, plan, clips, idle, rng):
    n = int(duration_s * IMU_FS)
    reps = int(np.ceil(n / idle.shape[0]))
    start = int(rng.integers(0, idle.shape[0]))
    stream = np.roll(np.tile(idle, (reps, 1)), -start, axis=0)[:n].copy()
    for i, c in enumerate(plan):
        pool = clips[c["gesture"]]
        clip = pool[int(rng.integers(0, len(pool)))]
        a = int(c["t"] * IMU_FS)
        clip = clip[:max(0, n - a)]
        stream[a:a + clip.shape[0]] = clip
        c["d"] = clip.shape[0] / IMU_FS
    return np.arange(n) / IMU_FS, stream


def gesture_schedule(t, stream, params):
    """고개 동작 사건과, 그 사건을 알게 되는 시각."""
    det = HeadGestureDetector(**params)
    out = []
    for i in range(t.size):
        for e in to_confirm_events(det.update(float(t[i]), stream[i, 0], stream[i, 1], stream[i, 2])):
            out.append((float(t[i]), e))
    return out


def replay(S, n_win, fs, hop, n_hops, schedule, hidden, params, aware=True):
    cfg = SelectorConfig(window_s=P.WINDOW_S, min_score=params[0], margin=params[1], n_consecutive=P.N_CONSEC)
    table = TargetTable(P.FREQS, stale_s=P.STALE_S)
    sel = PersonSelector(100, table, cfg)
    idx = {f: i for i, f in enumerate(P.FREQS)}

    def score_fn(t, freqs):
        j = int(round(t * fs / (2 * hop))) - 1
        if j < 0 or j >= S.shape[0] or 2 * (j + 1) * hop < n_win:
            return None
        return S[j, [idx[f] for f in freqs]]

    times = (np.arange(n_hops) + 1) * hop / fs
    scene = Scene(peers=P.PEERS, hidden=hidden if aware else {})
    return run_replay(scene, sel, score_fn, times, np.zeros((n_hops, 1)), ScheduledDetector(schedule)), sel


def outcomes(res, plan, schedule):
    out = Counter()
    used = set()
    latency = []
    for c in plan:
        t0, t1 = c["t"], c["t"] + c["d"] + 1.5
        hit = [i for i, cmd in enumerate(res.commands) if t0 <= cmd.t <= t1]
        used.update(hit)
        target = res.commands[hit[0]].target if hit else None
        if c["kind"] == "normal":
            key = "none" if target is None else ("correct" if target == c["intended"] else "wrong")
            out["normal_" + key] += 1
            if target == c["intended"]:
                latency.append(res.commands[hit[0]].t - t0 - PAD_S)
            if target is None:
                seen = any(e[0] == "confirm" and t0 <= ts <= t1 for ts, e in schedule)
                out["none_no_selection" if seen else "none_no_gesture"] += 1
        elif c["kind"] == "late":
            key = ("none" if target is None else "hidden" if target == c["hidden"]
                   else "new" if target == c["looking"] else "other")
            out["late_" + key] += 1
        else:
            seen = any(e[0] == "cancel" and t0 <= ts <= t1 for ts, e in schedule)
            ok = seen and target is None
            out["cancel_ok" if ok else ("cancel_sent" if target is not None else "cancel_missed")] += 1
    out["unplanned"] = len(res.commands) - len(used)
    return out, latency


def main() -> int:
    if not P.DATA.exists() or not G.DATA.exists() or not (OUT / "gesture_summary.json").exists():
        print("먼저 두 데이터를 받고 run_earset_gestures.py를 실행한다.")
        return 1
    gparams = json.loads((OUT / "gesture_summary.json").read_text(encoding="utf-8"))["chosen_params"]
    runs = P.load_runs()
    fs = next(iter(runs.values()))["fs"]
    hop = max(1, int(round(0.05 * fs)))
    ds = G.EarSet(G.DATA)
    subjects = sorted({s for s, _ in runs})
    scores = {k: P.score_all(r["x"], fs, hop) for k, r in runs.items()}
    params = {s: P.calibrate(scores[(s, 1)][0],
                             P.label_ticks(P.tick_times(scores[(s, 1)][0].shape[0], fs, hop), runs[(s, 1)]["ev"]))
              for s in subjects}
    clip_cache = {}
    total, base_total = Counter(), Counter()
    latencies, rest_cmds, rest_min, example = [], 0, 0.0, None
    wearers = list(G.TEST)
    for (subj, run), r in sorted(runs.items()):
        if run == 1:
            continue
        for k in range(len(wearers)):  # 끄덕임·가로젓기 조각이 모자란 착용자는 건너뛴다
            pid = wearers[(subj * 7 + run + k) % len(wearers)]
            if pid not in clip_cache:
                clip_cache[pid] = wearer_clips(ds, pid)
            clips, idle = clip_cache[pid]
            if min(len(clips["nod"]), len(clips["shake"])) >= 5:
                break
        rng = np.random.default_rng(5000 * subj + run)
        duration = r["x"].shape[1] / fs
        plan, hidden = make_plan(r["ev"], rng, duration)
        t_imu, stream = imu_timeline(duration, plan, clips, idle, rng)
        schedule = gesture_schedule(t_imu, stream, gparams)
        S, n_win = scores[(subj, run)]
        n_hops = r["x"].shape[1] // hop
        res, _ = replay(S, n_win, fs, hop, n_hops, schedule, hidden, params[subj], aware=True)
        o, lat = outcomes(res, plan, schedule)
        total.update(o)
        latencies += lat
        res_b, _ = replay(S, n_win, fs, hop, n_hops, schedule, hidden, params[subj], aware=False)
        base_total.update(outcomes(res_b, plan, schedule)[0])
        rest = [t for t, c in r["ev"] if c == 1]
        first_stim = next(t for t, c in r["ev"] if c in P.CODE_F)
        rest_cmds += sum(1 for c in res.commands if rest[0] <= c.t < first_stim)
        rest_min += (first_stim - rest[0]) / 60
        if (subj, run) == EXAMPLE:
            example = (res, plan, t_imu, stream, r["ev"], pid)
        print(f"  replayed subject {subj:02d} run {run} with wearer P{pid}")

    def rates(c, prefix, keys):
        n = sum(c[prefix + k] for k in keys)
        return {"n": n, **{k: c[prefix + k] for k in keys}, **{k + "_rate": round(c[prefix + k] / n, 4) if n else None for k in keys}}

    summary = {
        "note": "실제 뇌파(Kalunga2016 평가 회차)와 실제 이어폰 동작(EarSet 평가 참가자)을 함께 재생. 두 기록의 사람은 다르다.",
        "gesture_params": gparams,
        "nod_confirm": {**rates(total, "normal_", ("correct", "wrong", "none")),
                        "none_no_selection": total["none_no_selection"], "none_no_gesture": total["none_no_gesture"],
                        "latency_s_median": round(float(np.median(latencies)), 2)},
        "after_hidden": {"ours": rates(total, "late_", ("hidden", "new", "other", "none")),
                         "no_tracking_rule": rates(base_total, "late_", ("hidden", "new", "other", "none"))},
        "shake_cancel": rates(total, "cancel_", ("ok", "sent", "missed")),
        "rest": {"minutes": round(rest_min, 1), "commands": rest_cmds},
        "unplanned_commands": total["unplanned"],
    }
    (OUT / "nod_confirm_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    if example:
        plot_example(example)
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0


def plot_example(example) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    blue, gray, red, ink = "#2F6BFF", "#AEB6C1", "#E5484D", "#17202B"
    plt.rcParams.update({"font.family": ["Malgun Gothic", "DejaVu Sans"], "axes.unicode_minus": False})
    res, plan, t_imu, stream, ev, pid = example
    normal = [c for c in plan if c["kind"] == "normal"]
    cancel = [c for c in plan if c["kind"] == "cancel"]
    if not normal:
        return
    c0 = normal[len(normal) // 2]
    t0, t1 = c0["t"] - 8.0, c0["t"] + 10.0
    names = {P.PEERS[0]: "A", P.PEERS[1]: "B", P.PEERS[2]: "C"}
    stim = [(t, c) for t, c in ev if c in P.CODE_F]
    fig, axes = plt.subplots(2, 1, figsize=(10, 4.8), sharex=True, gridspec_kw={"height_ratios": [1, 1.2]})
    ax = axes[0]
    for (ta, ca), nxt in zip(stim, stim[1:] + [(stim[-1][0] + P.TRIAL_S, 0)]):
        if nxt[0] < t0 or ta > t1:
            continue
        a, b = max(ta, t0), min(nxt[0], t1)
        ax.barh(1, b - a, left=a, height=0.5, color="#E3E8EF", edgecolor="white")
        ax.text((a + b) / 2, 1, names[P.DEV[P.CODE_F[ca]]], ha="center", va="center", fontsize=11)
    m = (res.times >= t0) & (res.times <= t1)
    tt, ss = res.times[m], res.selected[m]
    s0 = 0
    for i in range(1, len(ss) + 1):
        if i == len(ss) or ss[i] != ss[s0]:
            if ss[s0]:
                ax.barh(0, tt[i - 1] - tt[s0], left=tt[s0], height=0.5, color=blue, edgecolor="white")
                if tt[i - 1] - tt[s0] > 0.6:
                    ax.text((tt[s0] + tt[i - 1]) / 2, 0, names[int(ss[s0])], ha="center", va="center", color="white",
                            fontsize=11, fontweight="bold")
            s0 = i
    for cmd in res.commands:
        if t0 <= cmd.t <= t1:
            ax.plot(cmd.t, -0.55, marker="v", color=blue, ms=11)
            ax.text(cmd.t + 0.15, -0.55, f"명령 → {names[cmd.target]}", color=blue, fontsize=10, va="center",
                    fontweight="bold")
    ax.set(yticks=[1, 0], yticklabels=["바라본 사람 (뇌파 기록)", "선택 상태"], ylim=(-0.95, 1.5), xlim=(t0, t1))
    ax.set_title("뇌파로 고르고, 고개를 끄덕여 확정한다", loc="left", fontsize=11, fontweight="bold")
    ax = axes[1]
    mi = (t_imu >= t0) & (t_imu <= t1)
    ax.plot(t_imu[mi], np.degrees(stream[mi, 0]), color=ink, lw=1, label="끄덕이는 방향")
    ax.plot(t_imu[mi], np.degrees(stream[mi, 2]), color=gray, lw=1, label="가로젓는 방향")
    for c in plan:
        if t0 <= c["t"] <= t1:
            col = blue if c["gesture"] == "nod" else red
            ax.axvspan(c["t"], c["t"] + c["d"], color=col, alpha=0.12)
            ax.text(c["t"] + c["d"] / 2, ax.get_ylim()[1] * 0.8, "끄덕임" if c["gesture"] == "nod" else "가로젓기",
                    ha="center", fontsize=9, color=col, fontweight="bold")
    ax.set(ylabel="각속도 (도/초)", xlabel="시간 (초)")
    ax.set_title(f"이어폰 관성 센서 (EarSet 참가자 P{pid}의 실제 기록)", loc="left", fontsize=11, fontweight="bold")
    ax.legend(frameon=False, fontsize=8, loc="lower right", ncol=2)
    for a in axes:
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    fig.text(0.99, 0.005, "뇌파: Kalunga et al. 2016 · 동작: EarSet, Montanari et al. 2023 (둘 다 CC-BY-4.0, 서로 다른 사람)",
             ha="right", fontsize=7, color="gray")
    fig.tight_layout()
    fig.savefig(OUT / "nod_confirm_timeline.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())

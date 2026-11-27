"""발표 덱에 넣을 그림을 만든다. 숫자는 저장된 결과와 공개 기록에서 가져온다.

그림은 화면에 보일 크기의 두 배 해상도, 투명 배경으로 docs/presentation/deck/assets에 저장한다.
덱에 올릴 때는 이 파일들을 덱의 그림 저장소에 올리고 슬라이드에서 그 주소를 쓴다.

- accuracy.png: 창 길이별 판별 정확도(kalunga_summary.json)
- proof_timeline.png: 보던 사람이 가려진 직후에 확정한 한 장면(실제 뇌파 재생, 가림과 턱 힘주기는 장면 대본)
- motion_trace.png: 실제 에어팟 기록에서 끄덕임과 가로젓기를 인식한 구간
- switch_timeline.png: 턱 한 번은 명령, 턱 두 번은 화면 전환(실제 뇌파 재생, 턱 힘주기는 합성 근전도)
- how_scene.png, problem_scene.png, core_*.png: 방법과 문제를 설명하는 그림(자료가 아니라 설명용 그림이다)

사용법:
    python scripts/make_deck_figures.py [그림 이름 ...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
RESULTS = ROOT / "docs" / "results"
OUT = ROOT / "docs" / "presentation" / "deck" / "assets"

INK, SUB, MUTE, LINE, TINT = "#17202B", "#4E5968", "#8B95A1", "#E1E5EA", "#F2F4F7"
BLUE, BLUEBG, RED, REDBG = "#2F6BFF", "#EAF0FF", "#D93F45", "#FCECEC"
FS = 19   # 글자 크기(pt). 200dpi로 저장해 절반 크기로 보이므로 화면에서는 약 26px


def setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": ["Malgun Gothic", "DejaVu Sans"], "font.size": FS, "font.weight": "bold",
        "axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": LINE, "axes.linewidth": 2, "axes.labelcolor": SUB, "axes.labelweight": "bold",
        "text.color": INK, "xtick.color": SUB, "ytick.color": SUB, "xtick.major.size": 0, "ytick.major.size": 0,
        "xtick.major.pad": 10, "ytick.major.pad": 10,
    })
    return plt


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=200, transparent=True)
    print("saved", name)


# ---------------------------------------------------------------- 정확도
def accuracy(plt):
    k = json.loads((RESULTS / "kalunga_summary.json").read_text(encoding="utf-8"))["three_class"]
    w = [1, 2, 3, 4, 5]
    fb = [100 * k[f"FBCCA_{i}s"][0] for i in w]
    cca = [100 * k[f"CCA_{i}s"][0] for i in w]
    fig, ax = plt.subplots(figsize=(9.4, 5.31))
    ax.axhline(80, color=INK, lw=2, ls=(0, (5, 5)))
    ax.text(0.84, 81.2, "목표 80%", va="bottom", ha="left", color=INK, fontsize=FS - 2)
    ax.plot(w, cca, color=MUTE, lw=4, marker="o", ms=11, clip_on=False)
    ax.plot(w, fb, color=BLUE, lw=6, marker="o", ms=14, clip_on=False)
    ax.plot([2], [fb[1]], marker="o", ms=24, mfc="none", mec=BLUE, mew=3, clip_on=False)
    ax.text(2, fb[1] + 5.0, f"2초 {fb[1]:.1f}%", ha="center", va="bottom", color=BLUE, fontsize=FS + 6)
    ax.text(5.12, fb[-1] + 2.5, "FBCCA", va="center", ha="left", color=BLUE)
    ax.text(5.12, cca[-1] - 0.5, "기본 방법\n(CCA)", va="center", ha="left", color=MUTE, linespacing=1.15)
    ax.set(xlim=(0.8, 5.05), ylim=(50, 100), xticks=w, yticks=[50, 60, 70, 80, 90, 100])
    ax.set_xticklabels([f"{i}초" for i in w])
    ax.set_yticklabels([f"{v}%" for v in (50, 60, 70, 80, 90, 100)])
    ax.grid(axis="y", color=LINE, lw=1.5)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("바라본 시간", labelpad=12)
    fig.subplots_adjust(left=0.1, right=0.84, top=0.95, bottom=0.2)
    save(fig, "accuracy.png")


# ---------------------------------------------------------------- 재생 장면에 쓰는 도우미
def lanes(ax, t0, t1, rows):
    """rows: [(y, 이름)] 가로 띠를 그릴 자리와 왼쪽 이름."""
    ax.set(xlim=(t0, t1), ylim=(min(y for y, _ in rows) - 0.95, max(y for y, _ in rows) + 0.95))
    ax.set_yticks([y for y, _ in rows])
    ax.set_yticklabels([n for _, n in rows], color=SUB)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_visible(False)
    ax.set_xticks([])


def spans(ax, times, values, y, t0, t1, color_of, label_of, min_label_s=0.7, height=0.56):
    m = (times >= t0) & (times <= t1)
    tt, vv = times[m], values[m]
    start = 0
    for i in range(1, len(vv) + 1):
        if i == len(vv) or vv[i] != vv[start]:
            color = color_of(vv[start])
            if color:
                ax.barh(y, tt[i - 1] - tt[start], left=tt[start], height=height, color=color[0], edgecolor="none")
                if tt[i - 1] - tt[start] > min_label_s:
                    ax.text((tt[start] + tt[i - 1]) / 2, y, label_of(vv[start]), ha="center", va="center", color=color[1])
            start = i


def looked_at(ax, P, ev, y, t0, t1, names):
    stim = [(t, c) for t, c in ev if c in P.CODE_F]
    for (ta, ca), nxt in zip(stim, stim[1:] + [(stim[-1][0] + P.TRIAL_S, 0)]):
        a, b = max(ta, t0), min(nxt[0], t1)
        if b > a:
            ax.barh(y, b - a - 0.06, left=a + 0.03, height=0.56, color=LINE, edgecolor="none")
            ax.text((a + b) / 2, y, names[P.DEV[P.CODE_F[ca]]], ha="center", va="center", color=INK)


# ---------------------------------------------------------------- 가려진 직후에 확정한 장면
def proof_timeline(plt):
    import run_person_selection as P

    runs = P.load_runs()
    fs = next(iter(runs.values()))["fs"]
    hop = max(1, int(round(0.05 * fs)))
    subj, run = P.EXAMPLE
    S1, _ = P.score_all(runs[(subj, 1)]["x"], fs, hop)
    params = P.calibrate(S1, P.label_ticks(P.tick_times(S1.shape[0], fs, hop), runs[(subj, 1)]["ev"]))
    r = runs[(subj, run)]
    x, ev = r["x"], r["ev"]
    rng = np.random.default_rng(1000 * subj + run)
    clenches, hidden = P.make_plan(ev, rng, x.shape[1] / fs)
    xc = P.inject(x, fs, clenches, P.NOMINAL, P.eeg_rms(x, fs), seed=7 * subj + run)
    S, n_win = P.score_all(xc, fs, hop)
    et, el = P.emg_inputs(xc, fs)
    res = {m: P.replay(m, S, n_win, fs, hop, et, el, hidden, params) for m in ("no_tracking_rule", "ours")}
    c0 = [c for c in clenches if c["kind"] == "late"][0]
    t0, t1 = c0["t"] - 6.0, c0["t"] + 4.6
    names = {P.PEERS[0]: "A", P.PEERS[1]: "B", P.PEERS[2]: "C"}

    fig, axes = plt.subplots(2, 1, figsize=(8.6, 4.3), sharex=True)
    for ax, mode, title, color in zip(axes, ("no_tracking_rule", "ours"), ("기준 방식", "본 방법"), (RED, BLUE)):
        rr = res[mode]
        lanes(ax, t0, t1, [(1, "바라본 사람"), (0, "선택된 사람")])
        looked_at(ax, P, ev, 1, t0, t1, names)
        spans(ax, rr.times, rr.selected, 0, t0, t1, lambda v: (BLUE, "white") if v else None, lambda v: names[int(v)])
        for dev, sp in hidden.items():
            for a, b in sp:
                if b > t0 and a < t1:
                    ax.axvspan(a + P.STALE_S, b, color=RED, alpha=0.10, lw=0)
                    ax.text(c0["t"] + 0.14, 1.72, f"{names[dev]}가 가려짐", color=RED, va="center", fontsize=FS - 2)
        ax.axvline(c0["t"], color=INK, lw=2.5, ls=(0, (4, 4)))
        ax.text(c0["t"] - 0.14, -0.66, "턱에 힘", va="center", ha="right", fontsize=FS - 2)
        bad = [cmd for cmd in rr.commands
               if t0 <= cmd.t <= t1 and any(a <= cmd.t <= b for a, b in hidden.get(cmd.target, ()))]
        if bad:
            ax.text(c0["t"] + 0.14, -0.66, f"가려진 {names[bad[0].target]}에게 명령", color=RED, va="center")
        elif mode == "ours":
            ax.text(c0["t"] + 0.14, -0.66, "선택 취소, 명령 없음", color=BLUE, va="center")
        ax.text(t0, 1.72, title, color=color, va="center", ha="left", fontsize=FS + 2)
    fig.subplots_adjust(left=0.2, right=0.99, top=0.97, bottom=0.03, hspace=0.12)
    save(fig, "proof_timeline.png")


# ---------------------------------------------------------------- 턱 한 번과 두 번
def switch_timeline(plt):
    import run_mode_switch as M
    P = M.P

    runs = P.load_runs()
    fs = next(iter(runs.values()))["fs"]
    hop = max(1, int(round(0.05 * fs)))
    subj, run = M.EXAMPLE
    S1, _ = P.score_all(runs[(subj, 1)]["x"], fs, hop)
    params = P.calibrate(S1, P.label_ticks(P.tick_times(S1.shape[0], fs, hop), runs[(subj, 1)]["ev"]))
    r = runs[(subj, run)]
    x, ev = r["x"], r["ev"]
    plan = M.make_plan(ev, np.random.default_rng(5000 * subj + run), x.shape[1] / fs)
    xc = P.inject(x, fs, M.bursts_of(plan), P.NOMINAL, P.eeg_rms(x, fs), seed=11 * subj + run)
    S, n_win = P.score_all(xc, fs, hop)
    et, el = P.emg_inputs(xc, fs)
    res = M.replay(S, n_win, fs, hop, et, el, params, trace=True)
    doubles = [c for c in plan if c["kind"] == "double" and c["looking"] is not None]
    singles = [c for c in plan if c["kind"] == "single"]
    _, d, s = min(((abs(d["t"] - s["t"]), d, s) for d in doubles for s in singles), key=lambda p: p[0])
    t0, t1 = min(d["t"], s["t"]) - 3.2, max(d["t"], s["t"]) + 4.2
    times, sel, mode = np.array(res["times"]), np.array(res["selected"]), np.array(res["mode"])
    names = {P.PEERS[0]: "A", P.PEERS[1]: "B", P.PEERS[2]: "C"}

    fig, ax = plt.subplots(figsize=(8.8, 3.89))
    lanes(ax, t0, t1, [(2, "바라본 사람"), (1, "선택된 사람"), (0, "화면")])
    looked_at(ax, P, ev, 2, t0, t1, names)
    spans(ax, times, sel, 1, t0, t1, lambda v: (BLUE, "white") if v else None, lambda v: names[int(v)])
    spans(ax, times, mode, 0, t0, t1, lambda v: (INK, "white") if v else (LINE, INK),
          lambda v: "몰입 화면" if v else "바깥 화면", min_label_s=1.6)
    for c in plan:
        if t0 <= c["t"] <= t1:
            for b in M.bursts_of([c]):
                ax.axvspan(b["t"], b["t"] + b["d"], ymin=0.03, ymax=0.86, color=RED, alpha=0.22, lw=0)
            ax.text(c["t"] - 0.1, 2.72, "턱 한 번" if c["kind"] == "single" else "턱 두 번", color=RED, ha="left", va="center")
    for t, target in res["commands"]:
        if t0 <= t <= t1:
            ax.plot(t, 1.44, marker="v", color=BLUE, ms=15, clip_on=False)
            ax.text(t + 0.3, 1.5, f"{names[target]}에게 명령", color=BLUE, va="center")
    for t in res["switches"]:
        if t0 <= t <= t1:
            ax.plot(t, 0.44, marker="v", color=INK, ms=15, clip_on=False)
            ax.text(t + 0.3, 0.5, "화면 전환", color=INK, va="center")
    fig.subplots_adjust(left=0.2, right=0.99, top=0.98, bottom=0.03)
    save(fig, "switch_timeline.png")


# ---------------------------------------------------------------- 실제 에어팟 기록
def motion_trace(plt):
    import run_airpods_real as A
    from eegxr.motion import body_motion_rms, was_moving_before

    earset = json.loads((RESULTS / "gesture_summary.json").read_text(encoding="utf-8"))
    params, gate = earset["chosen_params"], earset["gate_g"]
    picked = None
    for path in sorted(p for p in A.DATA.iterdir() if (p / "airpods.csv").exists()):
        if path.name == A.DEV or not path.name.endswith("_ht_core"):
            continue
        d, t, steps = A.load_session(path)
        motion = body_motion_rms(d["accel"], 1.0 / float(np.median(np.diff(t))))
        found = [g for g in A.detect(t, d["gyro"], params) if not was_moving_before(t, motion, g.t_start, gate)]
        want = {}
        for s0, dur, text in steps:
            cat = A.category(text)
            hits = [g for g in found if s0 <= g.t_start < s0 + dur]
            if cat == "nod_fast" and any(g.kind == "nod" for g in hits):
                want.setdefault("nod", (s0, dur))
            if cat == "shake" and any(g.kind == "shake" for g in hits):
                want.setdefault("shake", (s0, dur))
        if len(want) == 2:
            picked = (d, t, found, want)
            break
    d, t, found, want = picked
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.64))
    for ax, key, title, axis, color in zip(axes, ("nod", "shake"), ("끄덕이기", "가로젓기"), (0, 2), (BLUE, INK)):
        s0, dur = want[key]
        a, b = s0 - 1.0, s0 + min(dur, 7.0) + 1.0
        m = (t >= a) & (t <= b)
        rate = np.degrees(d["gyro"][m, axis])
        top = float(np.ceil(np.abs(rate).max() / 50.0) * 50.0)
        ax.axhline(0, color=LINE, lw=1.5)
        ax.plot(t[m] - a, rate, color=color, lw=3)
        ax.axvspan(s0 - a, min(s0 + dur, b) - a, color=TINT, lw=0, zorder=0)
        for g in found:
            if g.kind == key and a <= g.t_start <= b:
                ax.plot([g.t_start - a, g.t_end - a], [1.18 * top, 1.18 * top], color=BLUE, lw=9, solid_capstyle="round")
                ax.text((g.t_start + g.t_end) / 2 - a, 1.27 * top, "인식", ha="center", va="bottom", color=BLUE, fontsize=FS - 2)
        ax.set(xlim=(0, b - a), ylim=(-1.15 * top, 1.6 * top), yticks=[-top, 0, top])
        ax.set_yticklabels([f"{int(-top)}", "0", f"{int(top)}"])
        ax.set_xticks(np.arange(0, b - a + 0.01, 4))
        ax.set_xticklabels([f"{int(v)}초" for v in np.arange(0, b - a + 0.01, 4)])
        ax.set_title(f"지시: {title}", loc="left", fontsize=FS + 1, color=INK, pad=14, fontweight="bold")
        ax.spines["left"].set_visible(False)
        ax.grid(axis="y", color=LINE, lw=1.2)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("회전 속도 (도/초)", labelpad=10)
    fig.subplots_adjust(left=0.15, right=0.99, top=0.84, bottom=0.16, wspace=0.3)
    save(fig, "motion_trace.png")


# ---------------------------------------------------------------- 설명용 그림(자료가 아니다)
SKIN, SOFT = "#DCE1E7", "#B9C3D0"


def person(ax, x, y, s=1.0, body=LINE, visor=INK, tag=None, tag_color=INK):
    """머리, 어깨, 헤드셋으로 된 사람 그림. 머리 가운데의 y좌표를 돌려준다."""
    from matplotlib.patches import Circle, FancyBboxPatch

    w, h = 1.7 * s, 1.5 * s
    ax.add_patch(FancyBboxPatch((x - w / 2, y), w, h, boxstyle=f"round,pad=0,rounding_size={0.6 * s}",
                                fc=body, ec="none", zorder=2))
    cy = y + h + 0.36 * s
    ax.add_patch(Circle((x, cy), 0.52 * s, fc=SKIN, ec="none", zorder=3))
    ax.add_patch(FancyBboxPatch((x - 0.58 * s, cy - 0.08 * s), 1.16 * s, 0.34 * s,
                                boxstyle=f"round,pad=0,rounding_size={0.14 * s}", fc=visor, ec="none", zorder=4))
    if tag:
        ax.text(x, y + 0.62 * s, tag, ha="center", va="center", color=tag_color, fontsize=FS + 12, zorder=5)
    return cy


def wave_pill(ax, x, y, cycles, color, w=1.5, h=0.56):
    """사람마다 다른 빠르기로 깜빡이는 표시자: 알약 모양 안에 물결을 그린다."""
    from matplotlib.patches import FancyBboxPatch

    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle=f"round,pad=0,rounding_size={h / 2}",
                                fc=color, ec="none", zorder=4))
    xs = np.linspace(x - w / 2 + 0.22, x + w / 2 - 0.22, 200)
    ax.plot(xs, y + 0.13 * np.sin(2 * np.pi * cycles * (xs - xs[0]) / (xs[-1] - xs[0])), color="white", lw=3.5, zorder=5,
            solid_capstyle="round")


def badge(ax, x, y, n):
    from matplotlib.patches import Circle

    ax.add_patch(Circle((x, y), 0.31, fc=BLUE, ec="none", zorder=6))
    ax.text(x, y - 0.01, str(n), ha="center", va="center", color="white", fontsize=FS + 3, zorder=7)


def canvas(plt, w, h):
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, w), ylim=(0, h))
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def how_scene(plt):
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    fig, ax = canvas(plt, 16.64, 4.5)
    me_y = person(ax, 1.75, -0.25, 1.35, body=BLUEBG, tag="나", tag_color=BLUE)
    xs = (9.9, 12.5, 15.1)
    for x, tag, cycles, sel in zip(xs, "ABC", (2, 3, 4), (True, False, False)):
        person(ax, x, -0.25, 1.0, body=BLUE if sel else LINE, tag=tag, tag_color="white" if sel else SUB)
        wave_pill(ax, x, 3.72, cycles, BLUE if sel else SOFT)
    # 1. 바라본다: 나의 눈에서 A의 표시자로
    ax.plot([2.62, xs[0] - 0.95], [me_y + 0.12, 3.72], color=BLUE, lw=3.5, ls=(0, (2.2, 2.2)), zorder=1)
    badge(ax, 5.2, me_y + 0.12 + (3.72 - me_y - 0.12) * (5.2 - 2.62) / (xs[0] - 0.95 - 2.62) + 0.42, 1)
    # 2. 뇌파에 같은 빠르기가 나타난다
    ax.add_patch(FancyBboxPatch((3.55, 1.1), 3.9, 0.95, boxstyle="round,pad=0,rounding_size=0.28", fc="white", ec=LINE,
                                lw=2.5, zorder=2))
    wx = np.linspace(3.95, 7.05, 300)
    ax.plot(wx, 1.575 + 0.25 * np.sin(2 * np.pi * 2 * 2.2 * (wx - wx[0]) / (wx[-1] - wx[0])), color=BLUE, lw=4, zorder=3,
            solid_capstyle="round")
    badge(ax, 3.55, 2.05, 2)
    ax.text(7.65, 1.575, "뇌파", ha="left", va="center", color=SUB, fontsize=FS + 3)
    # 3. 턱에 힘 -> 명령
    bx = np.linspace(4.0, 5.2, 120)
    rng = np.random.default_rng(3)
    burst = 0.13 * rng.standard_normal(bx.size) * np.hanning(bx.size)
    ax.plot(bx, 0.52 + burst, color=RED, lw=3, zorder=3)
    badge(ax, 3.55, 0.52, 3)
    ax.text(5.35, 0.52, "턱에 힘", ha="left", va="center", color=RED, fontsize=FS + 3)
    ax.add_patch(FancyArrowPatch((7.25, 0.52), (xs[0] - 0.98, 0.52), arrowstyle="-|>", mutation_scale=34, lw=4.5, color=BLUE,
                                 zorder=3, shrinkA=0, shrinkB=0))
    ax.text((7.25 + xs[0] - 0.98) / 2, 0.92, "명령", ha="center", va="center", color=BLUE, fontsize=FS + 3)
    save(fig, "how_scene.png")


def problem_scene(plt):
    from matplotlib.patches import Circle, FancyBboxPatch

    fig, ax = canvas(plt, 7.8, 5.6)
    me_y = person(ax, 1.75, -0.4, 1.45, body=BLUEBG, tag=None)
    # 두 손이 도구를 들고 있다
    ax.add_patch(FancyBboxPatch((0.55, 0.55), 2.4, 0.5, boxstyle="round,pad=0,rounding_size=0.16", fc=SUB, ec="none", zorder=5))
    for hx in (0.72, 2.78):
        ax.add_patch(Circle((hx, 0.8), 0.3, fc=SKIN, ec="white", lw=3, zorder=6))
    others = ((4.55, 2.9, 0.78), (6.55, 2.45, 0.86), (5.55, -0.2, 1.0))
    for x, y, sc in others:
        cy = person(ax, x, y, sc, body=LINE)
        tx, ty = x - 0.62 * sc, cy
        ax.plot([2.62, tx], [me_y + 0.1, ty], color=SOFT, lw=3, ls=(0, (2.2, 2.2)), zorder=1)
    for qx, qy in ((3.45, 3.05), (4.55, 1.95), (3.85, 1.2)):
        ax.add_patch(Circle((qx, qy), 0.3, fc="white", ec=BLUE, lw=3, zorder=6))
        ax.text(qx, qy - 0.02, "?", ha="center", va="center", color=BLUE, fontsize=FS + 4, zorder=7)
    save(fig, "problem_scene.png")


def core_hidden(plt):
    """안 보이는 사람은 후보에서 뺀다: 보이는 사람의 표시자는 켜지고, 벽 뒤 사람의 표시자는 꺼진다."""
    from matplotlib.patches import FancyBboxPatch

    fig, ax = canvas(plt, 4.45, 1.9)
    person(ax, 1.0, -0.35, 0.62, body=BLUE)
    wave_pill(ax, 1.0, 1.55, 2, BLUE, w=1.1, h=0.42)
    person(ax, 3.0, -0.35, 0.62, body=LINE)
    ax.add_patch(FancyBboxPatch((2.9, -0.3), 1.4, 1.5, boxstyle="round,pad=0,rounding_size=0.12", fc="#9AA6B5", ec="none", zorder=6))
    ax.add_patch(FancyBboxPatch((2.45, 1.34), 1.1, 0.42, boxstyle="round,pad=0,rounding_size=0.21", fc="none", ec=SOFT, lw=3,
                                ls=(0, (2.4, 2.0)), zorder=4))
    save(fig, "core_hidden.png")


def core_freeze(plt):
    """힘이 들어가는 동안에는 판별 결과를 고정한다."""
    from matplotlib.patches import FancyBboxPatch

    fig, ax = canvas(plt, 4.45, 1.9)
    y, h = 1.2, 0.46
    for x0, x1, fc in ((0.15, 2.05, BLUE), (2.05, 3.35, INK), (3.35, 4.3, BLUE)):
        ax.add_patch(FancyBboxPatch((x0 + 0.03, y), x1 - x0 - 0.06, h, boxstyle="round,pad=0,rounding_size=0.1", fc=fc, ec="none"))
    ax.text(1.1, y + h / 2, "A", ha="center", va="center", color="white")
    ax.text(2.7, y + h / 2, "고정", ha="center", va="center", color="white")
    ax.text(3.82, y + h / 2, "A", ha="center", va="center", color="white")
    xs = np.linspace(0.15, 4.3, 500)
    rng = np.random.default_rng(5)
    env = np.exp(-0.5 * ((xs - 2.7) / 0.3) ** 6)
    ax.plot(xs, 0.5 + 0.015 * rng.standard_normal(xs.size) + 0.14 * env * rng.standard_normal(xs.size), color=RED, lw=2.2)
    ax.plot([2.05, 2.05], [0.1, y + h + 0.12], color=INK, lw=2.5, ls=(0, (3, 3)))
    save(fig, "core_freeze.png")


def core_dose(plt):
    """깜빡임의 총량에 상한을 둔다: 넘으면 가장자리의 표시자부터 줄인다."""
    from matplotlib.patches import FancyBboxPatch

    fig, ax = canvas(plt, 4.45, 1.9)
    for i, x in enumerate((0.52, 1.37, 2.22, 3.07, 3.92)):
        if i in (0, 4):
            ax.add_patch(FancyBboxPatch((x - 0.37, 1.22), 0.74, 0.42, boxstyle="round,pad=0,rounding_size=0.21", fc="none", ec=SOFT,
                                        lw=3, ls=(0, (2.4, 2.0))))
        else:
            ax.add_patch(FancyBboxPatch((x - 0.37, 1.22), 0.74, 0.42, boxstyle="round,pad=0,rounding_size=0.21", fc=BLUE, ec="none"))
    ax.add_patch(FancyBboxPatch((0.15, 0.36), 4.15, 0.34, boxstyle="round,pad=0,rounding_size=0.17", fc=LINE, ec="none"))
    ax.add_patch(FancyBboxPatch((0.15, 0.36), 2.9, 0.34, boxstyle="round,pad=0,rounding_size=0.17", fc=BLUE, ec="none"))
    ax.plot([3.05, 3.05], [0.2, 0.86], color=INK, lw=3.5)
    ax.text(3.2, 0.98, "상한", ha="left", va="center", color=INK)
    save(fig, "core_dose.png")


FIGURES = {"accuracy": accuracy, "proof_timeline": proof_timeline, "switch_timeline": switch_timeline,
           "motion_trace": motion_trace, "how_scene": how_scene, "problem_scene": problem_scene,
           "core_hidden": core_hidden, "core_freeze": core_freeze, "core_dose": core_dose}


def main() -> int:
    plt = setup()
    for name in (sys.argv[1:] or list(FIGURES)):
        FIGURES[name](plt)
        plt.close("all")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

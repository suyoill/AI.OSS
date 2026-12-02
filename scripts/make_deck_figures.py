"""발표 덱에 넣을 그림을 만든다. 숫자는 저장된 결과와 공개 기록에서 가져온다.

그림은 화면에 보일 크기의 두 배 해상도, 투명 배경으로 docs/presentation/deck/assets에 저장한다.
docs/presentation은 발표 준비 폴더라 저장소에 올리지 않는다(.gitignore).
덱에 올릴 때는 이 파일들을 덱의 그림 저장소에 올리고 슬라이드에서 그 주소를 쓴다.
결과 그래프 네 장은 한 장에 두 결과를 나란히 놓는 카드(좁은 카드 560x290, 넓은 카드 912x290)에 맞춘 크기다.

- accuracy.png: 창 길이별 판별 정확도(kalunga_summary.json)
- proof_timeline.png: 보던 사람이 가려진 직후에 확정한 한 장면(실제 뇌파 재생, 가림과 턱 힘주기는 장면 대본)
- motion_trace.png: 실제 에어팟 기록에서 끄덕임을 인식한 구간
- switch_timeline.png: 턱 한 번은 명령, 턱 두 번은 화면 전환(실제 뇌파 재생, 턱 힘주기는 합성 근전도)
- how_scene.png, core_*.png: 방법을 설명하는 그림(자료가 아니라 설명용 그림이다)
- use_scene.png: 활용 예시. 드론 FPV에서 당황하면 드론을 세우고 옆 사람에게 조종을 넘기는 장면(구상 그림이다)
- car_scene.png: 자동차 구상. 부딪힌 뒤에도 가속 페달을 밟을 때 지금(또 부딪힌다)과 구상(가속을 끊어 선다)의 갈래(구상 그림이다)
- accuracy_chance.png: accuracy.png와 같은 자료에 세로축을 30% 아래부터 보이고 "찍으면 33%" 기준선을 더한 판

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
GRAY, GRID = "#D3D9E1", "#D9DEE5"   # 흰 카드와 옅은 회색 카드 양쪽에서 보이는 중립색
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
    fig, ax = plt.subplots(figsize=(5.6, 2.9))
    ax.axhline(80, color=INK, lw=2, ls=(0, (5, 5)))
    ax.text(5.0, 78.0, "목표 80%", va="top", ha="right", color=INK, fontsize=FS - 3)
    ax.plot(w, cca, color=MUTE, lw=3.5, marker="o", ms=9, clip_on=False)
    ax.plot(w, fb, color=BLUE, lw=5, marker="o", ms=12, clip_on=False)
    ax.plot([2], [fb[1]], marker="o", ms=21, mfc="none", mec=BLUE, mew=3, clip_on=False)
    ax.text(1.84, fb[1] + 2.0, f"{fb[1]:.1f}%", ha="right", va="bottom", color=BLUE)
    ax.text(5.18, fb[-1] + 2.0, "FBCCA", va="center", ha="left", color=BLUE, fontsize=FS - 3)
    ax.text(5.18, cca[-1] - 2.0, "기본 CCA", va="center", ha="left", color=MUTE, fontsize=FS - 3)
    ax.set(xlim=(0.8, 5.05), ylim=(50, 100), xticks=w, yticks=[60, 80, 100])
    ax.set_xticklabels([f"{i}초" for i in w])
    ax.set_yticklabels(["60%", "80%", "100%"])
    ax.tick_params(labelsize=FS - 2)
    ax.grid(axis="y", color=GRID, lw=1.5)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    fig.subplots_adjust(left=0.15, right=0.77, top=0.93, bottom=0.17)
    save(fig, "accuracy.png")


def accuracy_chance(plt):
    """accuracy()와 같은 자료와 모양. 세로축을 30% 아래부터 보이고, 셋 중 하나를 찍을 때의 33% 기준선을 더했다."""
    k = json.loads((RESULTS / "kalunga_summary.json").read_text(encoding="utf-8"))["three_class"]
    w = [1, 2, 3, 4, 5]
    fb = [100 * k[f"FBCCA_{i}s"][0] for i in w]
    cca = [100 * k[f"CCA_{i}s"][0] for i in w]
    chance = 100 / 3   # 세 가지 가운데 하나를 찍어서 맞힐 비율
    gap = 2.9          # 꼬리표와 선 사이. 세로축이 넓어진 만큼 키워서 accuracy()의 2.0과 화면에서 같은 거리다
    fig, ax = plt.subplots(figsize=(5.6, 2.9))
    ax.axhline(80, color=INK, lw=2, ls=(0, (5, 5)))
    ax.text(5.0, 80 - gap, "목표 80%", va="top", ha="right", color=INK, fontsize=FS - 3)
    ax.axhline(chance, color=MUTE, lw=2, ls=(0, (5, 5)))
    ax.text(5.18, chance, "찍으면 33%", va="center", ha="left", color=SUB, fontsize=FS - 3)
    ax.plot(w, cca, color=MUTE, lw=3.5, marker="o", ms=9, clip_on=False)
    ax.plot(w, fb, color=BLUE, lw=5, marker="o", ms=12, clip_on=False)
    ax.plot([2], [fb[1]], marker="o", ms=21, mfc="none", mec=BLUE, mew=3, clip_on=False)
    ax.text(1.835, fb[1] + gap, f"{fb[1]:.1f}%", ha="right", va="bottom", color=BLUE)
    ax.text(5.18, fb[-1] + 3.2, "FBCCA", va="center", ha="left", color=BLUE, fontsize=FS - 3)
    ax.text(5.18, cca[-1] + 0.5, "기본 CCA", va="center", ha="left", color=MUTE, fontsize=FS - 3)   # 80% 점선 끝보다 위에 둔다
    ax.set(xlim=(0.8, 5.05), ylim=(28, 100), xticks=w, yticks=[40, 60, 80, 100])
    ax.set_xticklabels([f"{i}초" for i in w])
    ax.set_yticklabels(["40%", "60%", "80%", "100%"])
    ax.tick_params(labelsize=FS - 2)
    ax.grid(axis="y", color=GRID, lw=1.5)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    fig.subplots_adjust(left=0.15, right=0.755, top=0.93, bottom=0.17)   # 오른쪽 꼬리표가 길어져 accuracy()보다 조금 좁다
    save(fig, "accuracy_chance.png")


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
            ax.barh(y, b - a - 0.06, left=a + 0.03, height=0.56, color=GRAY, edgecolor="none")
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

    # 한 그림에 세 줄: 바라본 사람, 기준 방식이 고른 사람, 본 방법이 고른 사람
    fig, ax = plt.subplots(figsize=(9.12, 2.9))
    lanes(ax, t0, t1, [(2, "바라본 사람"), (1, "기준 방식 선택"), (0, "본 방법 선택")])
    ax.tick_params(labelsize=FS - 2)
    looked_at(ax, P, ev, 2, t0, t1, names)
    for dev, sp in hidden.items():
        for a, b in sp:
            if b > t0 and a < t1:
                ax.axvspan(a + P.STALE_S, b, color=RED, alpha=0.10, lw=0)
                ax.text(c0["t"] + 0.14, 2.64, f"{names[dev]}가 가려짐", color=RED, va="center", fontsize=FS - 3)
    ax.axvline(c0["t"], color=INK, lw=2.5, ls=(0, (4, 4)))
    ax.text(c0["t"] - 0.14, 2.64, "턱에 힘", va="center", ha="right", fontsize=FS - 3)
    for y, mode in ((1, "no_tracking_rule"), (0, "ours")):
        rr = res[mode]
        spans(ax, rr.times, rr.selected, y, t0, t1, lambda v: (BLUE, "white") if v else None, lambda v: names[int(v)])
        bad = [cmd for cmd in rr.commands
               if t0 <= cmd.t <= t1 and any(a <= cmd.t <= b for a, b in hidden.get(cmd.target, ()))]
        if bad:
            ax.text(c0["t"] + 0.14, y - 0.52, f"가려진 {names[bad[0].target]}에게 명령", color=RED, va="center", fontsize=FS - 3)
        elif mode == "ours":
            ax.text(c0["t"] + 0.14, y - 0.52, "선택 취소, 명령 없음", color=BLUE, va="center", fontsize=FS - 3)
    labels = ax.get_yticklabels()
    labels[1].set_color(RED)
    labels[2].set_color(BLUE)
    fig.subplots_adjust(left=0.2, right=0.99, top=0.99, bottom=0.01)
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

    fig, ax = plt.subplots(figsize=(9.12, 2.9))
    lanes(ax, t0, t1, [(2, "바라본 사람"), (1, "선택된 사람"), (0, "화면")])
    ax.tick_params(labelsize=FS - 2)
    looked_at(ax, P, ev, 2, t0, t1, names)
    spans(ax, times, sel, 1, t0, t1, lambda v: (BLUE, "white") if v else None, lambda v: names[int(v)])
    spans(ax, times, mode, 0, t0, t1, lambda v: (INK, "white") if v else (GRAY, INK),
          lambda v: "몰입 화면" if v else "바깥 화면", min_label_s=1.6)
    for c in plan:
        if t0 <= c["t"] <= t1:
            for b in M.bursts_of([c]):
                ax.axvspan(b["t"], b["t"] + b["d"], ymin=0.03, ymax=0.86, color=RED, alpha=0.22, lw=0)
            ax.text(c["t"] - 0.1, 2.66, "턱 한 번" if c["kind"] == "single" else "턱 두 번", color=RED, ha="left", va="center",
                    fontsize=FS - 3)
    for t, target in res["commands"]:
        if t0 <= t <= t1:
            ax.plot(t, 1.44, marker="v", color=BLUE, ms=13, clip_on=False)
            ax.text(t + 0.3, 1.5, f"{names[target]}에게 명령", color=BLUE, va="center", fontsize=FS - 3)
    for t in res["switches"]:
        if t0 <= t <= t1:
            ax.plot(t, 0.44, marker="v", color=INK, ms=13, clip_on=False)
            ax.text(t + 0.3, 0.5, "화면 전환", color=INK, va="center", fontsize=FS - 3)
    fig.subplots_adjust(left=0.2, right=0.99, top=0.99, bottom=0.01)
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
    # 좁은 카드에 맞춰 끄덕임 구간 하나만 그린다(가로젓기 구간은 결과 문서에 있다)
    s0, dur = want["nod"]
    a, b = s0 - 1.0, s0 + min(dur, 7.0) + 1.0
    m = (t >= a) & (t <= b)
    rate = np.degrees(d["gyro"][m, 0])
    top = float(np.ceil(np.abs(rate).max() / 50.0) * 50.0)
    fig, ax = plt.subplots(figsize=(5.6, 2.9))
    ax.axhline(0, color=GRID, lw=1.5)
    ax.plot(t[m] - a, rate, color=BLUE, lw=3)
    for g in found:
        if g.kind == "nod" and a <= g.t_start <= b:
            ax.plot([g.t_start - a, g.t_end - a], [1.2 * top, 1.2 * top], color=BLUE, lw=9, solid_capstyle="round")
            ax.text((g.t_start + g.t_end) / 2 - a, 1.3 * top, "인식", ha="center", va="bottom", color=BLUE, fontsize=FS - 3)
    ax.set(xlim=(0, b - a), ylim=(-1.15 * top, 1.8 * top), yticks=[-top, 0, top])
    ax.set_yticklabels([f"{int(-top)}", "0", f"{int(top)}"])
    xt = np.arange(0, b - a + 0.01, 2)
    ax.set_xticks(xt)
    ax.set_xticklabels([f"{int(v)}초" for v in xt])
    ax.tick_params(labelsize=FS - 2)
    ax.set_title("실제 에어팟 기록 · 끄덕이라는 지시", loc="left", fontsize=FS - 2, color=SUB, pad=8, fontweight="bold")
    ax.set_ylabel("회전 속도 (도/초)", labelpad=6, fontsize=FS - 3)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.grid(axis="y", color=GRID, lw=1.2)
    ax.set_axisbelow(True)
    fig.subplots_adjust(left=0.21, right=0.98, top=0.86, bottom=0.17)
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

    ax.add_patch(Circle((x, y), 0.4, fc=BLUE, ec="none", zorder=6))
    ax.text(x, y - 0.01, str(n), ha="center", va="center", color="white", fontsize=FS + 9, zorder=7)


def canvas(plt, w, h):
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, w), ylim=(0, h))
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def how_scene(plt):
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    lab = FS + 11   # 슬라이드에서 폭 1000px(60%)로 줄여 보이므로 글자를 키워 둔다(화면에서 약 25px)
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
    ax.text(7.4, 2.42, "뇌파", ha="right", va="center", color=SUB, fontsize=lab)
    # 3. 턱에 힘 -> 명령
    bx = np.linspace(4.0, 5.2, 120)
    rng = np.random.default_rng(3)
    burst = 0.13 * rng.standard_normal(bx.size) * np.hanning(bx.size)
    ax.plot(bx, 0.52 + burst, color=RED, lw=3, zorder=3)
    badge(ax, 3.55, 0.52, 3)
    ax.text(5.35, 0.52, "턱에 힘", ha="left", va="center", color=RED, fontsize=lab)
    ax.add_patch(FancyArrowPatch((7.25, 0.52), (xs[0] - 0.98, 0.52), arrowstyle="-|>", mutation_scale=34, lw=4.5, color=BLUE,
                                 zorder=3, shrinkA=0, shrinkB=0))
    ax.text((7.25 + xs[0] - 0.98) / 2, 0.98, "명령", ha="center", va="center", color=BLUE, fontsize=lab)
    save(fig, "how_scene.png")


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


def drone(ax, x, y, s=1.0, color=INK, rotor="white"):
    """위에서 본 쿼드콥터: X자 팔, 프로펠러 넷, 가운데 몸통."""
    from matplotlib.patches import Circle, FancyBboxPatch

    arm = 0.36 * s
    for dx, dy in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
        ax.plot([x, x + arm * dx], [y, y + arm * dy], color=color, lw=4, solid_capstyle="round", zorder=4)
        ax.add_patch(Circle((x + arm * dx, y + arm * dy), 0.2 * s, fc=rotor, ec=color, lw=2.5, zorder=5))
    ax.add_patch(FancyBboxPatch((x - 0.16 * s, y - 0.16 * s), 0.32 * s, 0.32 * s,
                                boxstyle=f"round,pad=0,rounding_size={0.08 * s}", fc=color, ec="none", zorder=6))


def mode_pill(ax, x, y, text, dark):
    """지금 보는 화면: 몰입 화면(FPV)은 어둡게, 바깥이 보이는 화면(AR)은 밝게."""
    from matplotlib.patches import FancyBboxPatch

    w, h = 1.0, 0.44
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle=f"round,pad=0,rounding_size={h / 2}",
                                fc=INK if dark else BLUEBG, ec="none", zorder=6))
    ax.text(x, y - 0.01, text, ha="center", va="center", color="white" if dark else BLUE, fontsize=FS - 1, zorder=7)


def speed_lines(ax, x, y, color, n=3, length=0.5, gap=0.17):
    for k in range(n):
        yy = y + (k - (n - 1) / 2) * gap
        ax.plot([x - length, x], [yy, yy], color=color, lw=3.5, solid_capstyle="round", zorder=2)


def use_scene(plt):
    """활용 예시: 당황하면 드론을 세우고, 바깥 화면에서 옆 사람에게 조종을 넘긴다(구상 그림이다)."""
    from matplotlib.patches import Circle, Ellipse

    fig, ax = canvas(plt, 16.64, 2.64)
    y0 = -0.15   # 사람 그림의 바닥(아래가 조금 잘린다)
    # 1. FPV로 조종하다 당황한다
    a1 = person(ax, 1.25, y0, 0.78, body=LINE)
    mode_pill(ax, 1.25, a1 + 0.78, "FPV", True)
    ax.add_patch(Circle((2.05, a1 + 0.5), 0.24, fc=RED, ec="none", zorder=6))
    ax.text(2.05, a1 + 0.49, "!", ha="center", va="center", color="white", fontsize=FS + 2, zorder=7)
    drone(ax, 3.35, 1.35, 0.9)
    speed_lines(ax, 2.75, 1.35, SOFT)
    # 2. 드론은 조작 없이 그 자리에 떠 있다
    drone(ax, 6.24, 1.45, 0.9)
    ax.add_patch(Circle((6.24, 1.45), 0.78, fc="none", ec=BLUE, lw=2.5, ls=(0, (3, 3)), zorder=3))
    ax.add_patch(Ellipse((6.24, 0.15), 1.1, 0.2, fc=LINE, ec="none", zorder=1))
    # 3. 바깥 화면으로 바꾸고, 옆 사람을 보고 넘긴다
    a3 = person(ax, 9.2, y0, 0.78, body=LINE)
    mode_pill(ax, 9.2, a3 + 0.78, "AR", False)
    b3 = person(ax, 11.7, y0, 0.78, body=BLUE)
    wave_pill(ax, 11.7, b3 + 0.78, 2, BLUE, w=1.0, h=0.44)
    ax.plot([9.7, 11.15], [a3 + 0.05, b3 + 0.7], color=BLUE, lw=3, ls=(0, (2, 2)), zorder=1)
    # 4. 받은 사람이 FPV로 들어가 이어받는다
    b4 = person(ax, 13.65, y0, 0.78, body=BLUE)
    mode_pill(ax, 13.65, b4 + 0.78, "FPV", True)
    drone(ax, 15.75, 1.35, 0.9)
    speed_lines(ax, 15.15, 1.35, BLUE)
    # 화살표는 아래 네 칸(슬라이드의 단계 설명) 사이 경계에 둔다
    for x in (4.08, 8.32, 12.56):
        ax.text(x, 1.2, "›", ha="center", va="center", color=SOFT, fontsize=FS + 22, zorder=1)
    save(fig, "use_scene.png")


def round_poly(points, r):
    """모서리를 둥글린 다각형의 경로. r은 둥글리는 길이(하나, 또는 꼭짓점마다 하나)."""
    from matplotlib.path import Path as MPath

    pts = np.asarray(points, float)
    rs = np.broadcast_to(np.asarray(r, float), len(pts))
    verts, codes = [], []
    for i in range(len(pts)):
        p0, p1, p2 = pts[i - 1], pts[i], pts[(i + 1) % len(pts)]
        d0, d2 = np.linalg.norm(p0 - p1), np.linalg.norm(p2 - p1)
        verts += [p1 + (p0 - p1) * min(rs[i], d0 / 2) / d0, p1, p1 + (p2 - p1) * min(rs[i], d2 / 2) / d2]
        codes += [MPath.LINETO if i else MPath.MOVETO, MPath.CURVE3, MPath.CURVE3]
    return MPath(verts + [verts[0]], codes + [MPath.CLOSEPOLY])


def car(ax, x, y, s=1.0, color=INK):
    """옆에서 본 자동차(오른쪽이 앞): 몸통, 지붕과 창, 바퀴 둘. (x, y)는 바닥 가운데, 길이 1.2s, 높이 0.6s."""
    from matplotlib.patches import Circle, PathPatch

    def shape(points, r, fc, z):
        ax.add_patch(PathPatch(round_poly([(x + s * a, y + s * b) for a, b in points], s * np.asarray(r)), fc=fc, ec="none",
                               zorder=z))

    def arch(cx):   # 바퀴 둘레의 틈: 몸통 아래쪽을 바퀴보다 조금 크게 파낸다
        return [(cx + 0.185 * np.cos(a), 0.15 + 0.185 * np.sin(a)) for a in np.radians(np.linspace(-6.2, 186.2, 25))]

    top = [(-0.6, 0.13), (-0.6, 0.37), (-0.43, 0.4), (-0.27, 0.6), (0.08, 0.6), (0.28, 0.41), (0.56, 0.37), (0.6, 0.3), (0.6, 0.13)]
    cut = arch(0.36) + arch(-0.36)
    shape(top + cut, [0.08] * len(top) + [0.02] * len(cut), color, 4)
    shape([(-0.356, 0.42), (-0.252, 0.55), (-0.1, 0.55), (-0.1, 0.42)], 0.03, "white", 5)
    shape([(-0.045, 0.42), (-0.045, 0.55), (0.068, 0.55), (0.204, 0.42)], 0.03, "white", 5)
    for cx in (-0.36, 0.36):
        ax.add_patch(Circle((x + s * cx, y + 0.15 * s), 0.15 * s, fc=color, ec="none", zorder=5))
        ax.add_patch(Circle((x + s * cx, y + 0.15 * s), 0.06 * s, fc="white", ec="none", zorder=6))


def block(ax, x, y, w=0.32, h=0.7):
    """장애물: 회색 블록. (x, y)는 왼쪽 아래."""
    from matplotlib.patches import FancyBboxPatch

    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.08", fc=MUTE, ec="none", zorder=3))


def bang(ax, x, y):
    """빨간 원 안의 흰 느낌표(use_scene의 것과 같다)."""
    from matplotlib.patches import Circle

    ax.add_patch(Circle((x, y), 0.24, fc=RED, ec="none", zorder=8))
    ax.text(x, y - 0.01, "!", ha="center", va="center", color="white", fontsize=FS + 2, zorder=9)


def tag_pill(ax, x, y, text, fc, color, w=1.0):
    """알약 꼬리표(mode_pill과 같은 높이와 글자 크기, 색과 너비만 고른다)."""
    from matplotlib.patches import FancyBboxPatch

    h = 0.44
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle=f"round,pad=0,rounding_size={h / 2}",
                                fc=fc, ec="none", zorder=6))
    ax.text(x, y - 0.01, text, ha="center", va="center", color=color, fontsize=FS - 1, zorder=7)


def car_scene(plt):
    """자동차 구상: 부딪힌 뒤에도 가속 페달을 밟을 때, 지금은 또 부딪히고 구상에서는 가속을 끊어 선다(구상 그림이다)."""
    from matplotlib.patches import Circle, PathPatch
    from matplotlib.path import Path as MPath

    fig, ax = canvas(plt, 11.0, 3.4)
    mid = 0.3                              # 자동차 바닥에서 가운데까지
    g0, g1, g2 = 1.32, 2.25, 0.63          # 바닥 높이: 가운데 줄, 위 갈래, 아래 갈래
    wall = 10.35                           # 두 갈래의 다음 장애물은 같은 자리에 있다
    # 1. 부딪힌다
    car(ax, 0.9, g0)
    block(ax, 1.5, g0)
    bang(ax, 1.5, g0 + 0.7)
    ax.text(2.37, g0 + mid, "›", ha="center", va="center", color=SOFT, fontsize=FS + 22, zorder=1)
    # 2. 가속 페달을 계속 밟는다
    car(ax, 4.14, g0)
    speed_lines(ax, 3.42, g0 + mid, RED)
    tag_pill(ax, 4.14, g0 + 0.94, "가속", REDBG, RED)
    # 갈래: 옅은 화살표가 위아래로 갈라져 꼬리표를 가리킨다
    for y1 in (g1 + mid, g2 + mid):
        ax.add_patch(PathPatch(MPath([(4.95, g0 + mid), (5.19, g0 + mid), (5.19, y1), (5.43, y1), (5.59, y1)],
                                     [MPath.MOVETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4, MPath.LINETO]),
                               fc="none", ec=SOFT, lw=3.5, capstyle="round", zorder=1))
        ax.plot([5.49, 5.59, 5.49], [y1 + 0.1, y1, y1 - 0.1], color=SOFT, lw=3.5, solid_capstyle="round",
                solid_joinstyle="round", zorder=1)
    # 위 갈래. 지금: 그대로 달려 다음 장애물에 또 부딪힌다
    tag_pill(ax, 6.2, g1 + mid, "지금", MUTE, "white")
    car(ax, wall - 0.6, g1)
    speed_lines(ax, wall - 1.32, g1 + mid, RED)
    block(ax, wall, g1)
    bang(ax, wall, g1 + 0.7)
    # 아래 갈래. 구상: 가속을 끊어 그 자리에 서고, 다음 장애물에 닿지 않는다
    tag_pill(ax, 6.2, g2 + mid, "구상", BLUE, "white")
    car(ax, 7.7, g2)
    ax.add_patch(Circle((7.7, g2 + mid), 0.73, fc="none", ec=BLUE, lw=2.5, ls=(0, (3, 3)), zorder=3))
    tag_pill(ax, 7.7, g2 + mid + 0.73 + 0.32, "가속 차단", BLUEBG, BLUE, w=1.6)
    block(ax, wall, g2)
    save(fig, "car_scene.png")


FIGURES = {"accuracy": accuracy, "proof_timeline": proof_timeline, "switch_timeline": switch_timeline,
           "motion_trace": motion_trace, "how_scene": how_scene,
           "core_hidden": core_hidden, "core_freeze": core_freeze, "core_dose": core_dose, "use_scene": use_scene,
           "car_scene": car_scene, "accuracy_chance": accuracy_chance}


def main() -> int:
    plt = setup()
    for name in (sys.argv[1:] or list(FIGURES)):
        FIGURES[name](plt)
        plt.close("all")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

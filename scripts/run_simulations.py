"""합성 신호와 루프백으로 파이프라인을 검증하는 시뮬레이션 3종.

1. accuracy: 창 길이·SNR별 정확도와 ITR (CCA vs FBCCA)
2. no_control: 쉬는 상태에서의 오선택과 선택 규칙 임계값(보정 구간과 평가 구간을 나눈다)
3. stream: 보드 에뮬레이터 → UDP(127.0.0.1) → 수신기. 손실을 넣고 검출 수가 맞는지, 지연은 얼마인지

합성 신호 결과는 "파이프라인이 맞게 도는가"를 보는 것이다. 성능 수치는 run_kalunga2016.py(실제 뇌파)로 본다.

사용법: python scripts/run_simulations.py [--quick]
"""
from __future__ import annotations

import argparse
import csv
import json
import socket
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from eegxr.emulator import BoardEmulator, LossyLink, header_fields, noise_source  # noqa: E402
from eegxr.itr import itr_bits_per_min  # noqa: E402
from eegxr.receiver import StreamAssembler, UdpReceiver  # noqa: E402
from eegxr.ssvep import CCAClassifier, FBCCAClassifier, SelectionRule, relative_margin  # noqa: E402
from eegxr.synth import SsvepSynth  # noqa: E402

FS = 250.0
FREQS = (9.0, 10.0, 11.25, 90 / 7)  # 90Hz 화면에서 10·9·8·7프레임 주기
OUT = ROOT / "docs" / "results"
GAZE_SHIFT_S = 0.5  # ITR 계산 때 더하는 시선 이동 시간


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def sim_accuracy(n_per_class: int, seed: int = 0) -> list[dict]:
    windows = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0)
    snrs = (-25, -20, -15, -10, -5)
    clfs = {"CCA": CCAClassifier(FREQS, FS), "FBCCA": FBCCAClassifier(FREQS, FS)}
    rows = []
    for snr in snrs:
        synth = SsvepSynth(fs=FS, seed=seed + 1000 + snr)
        trials = [(k, synth.trial(FREQS[k], max(windows), snr)) for k in range(4) for _ in range(n_per_class)]
        for w in windows:
            n = int(w * FS)
            for name, clf in clfs.items():
                acc = float(np.mean([clf.predict(x[:, :n]) == k for k, x in trials]))
                rows.append({"snr_db": snr, "window_s": w, "method": name, "accuracy": round(acc, 4),
                             "itr_bpm": round(itr_bits_per_min(4, acc, w + GAZE_SHIFT_S), 2),
                             "n_trials": len(trials)})
        print(f"  accuracy snr={snr} dB done")
    return rows


def _stream(synth: SsvepSynth, schedule: list[tuple[int | None, float]], snr_db: float):
    """(표적 번호 또는 None, 길이 s) 목록대로 이어 붙인 연속 신호와 샘플별 정답."""
    parts, labels = [], []
    for k, dur in schedule:
        x = synth.trial(None if k is None else FREQS[k], dur, snr_db)
        parts.append(x)
        labels.append(np.full(x.shape[1], -1 if k is None else k))
    return np.concatenate(parts, axis=1), np.concatenate(labels)


def _sliding_scores(clf, x: np.ndarray, win_s: float = 2.0, step_s: float = 0.1):
    n, step = int(win_s * FS), int(step_s * FS)
    ends = np.arange(n, x.shape[1] + 1, step)
    return ends, np.array([clf.scores(x[:, e - n:e]) for e in ends])


REFRACTORY_S = 1.0  # 선택한 뒤 다시 고르지 않는 시간


WIN_S = 2.0


def _apply_rule(scores, ends, labels, min_score, margin, n_consecutive=2):
    """선택 사건 목록 (창 끝 샘플, 고른 표적, 창 끝의 정답, 창 전체가 휴식인가)."""
    rule = SelectionRule(margin=margin, n_consecutive=n_consecutive, min_score=min_score)
    n = int(WIN_S * FS)
    events, blocked_until = [], -1
    for e, s in zip(ends, scores):
        if e < blocked_until:
            continue
        sel = rule.update(s)
        if sel is not None:
            events.append((e, sel, labels[e - 1], bool(np.all(labels[e - n:e] == -1))))
            blocked_until = e + int(REFRACTORY_S * FS)
    return events


def _evaluate(events, schedule, labels):
    # 과제가 끝난 직후의 창에는 직전 자극이 섞여 있으므로, 창 전체가 휴식일 때만 오선택으로 센다
    n = int(WIN_S * FS)
    rest_windows = sum(1 for e in range(n, len(labels) + 1) if labels[e - n] == -1 and labels[e - 1] == -1)
    rest_min = max(rest_windows, 1) / FS / 60
    fp = sum(1 for e, sel, lab, pure in events if pure)
    events = [(e, sel, lab) for e, sel, lab, pure in events]
    tasks, t = [], 0.0
    for k, d in schedule:
        if k is not None:
            tasks.append((t, t + d, k))
        t += d
    first = []
    for a, b, k in tasks:
        ev = [(e / FS - a, sel) for e, sel, lab in events if a * FS < e <= b * FS]
        first.append(ev[0] if ev else None)
    ok = [f for f, (a, b, k) in zip(first, tasks) if f and f[1] == k]
    return {"false_per_min": round(fp / rest_min, 3),
            "task_success": round(len(ok) / len(tasks), 3),
            "task_wrong": round(sum(1 for f, (a, b, k) in zip(first, tasks) if f and f[1] != k) / len(tasks), 3),
            "task_miss": round(sum(1 for f in first if f is None) / len(tasks), 3),
            "first_selection_s_median": round(float(np.median([f[0] for f in ok])), 2) if ok else None}


def sim_no_control(snr_db: float, seed: int = 0) -> tuple[list[dict], dict]:
    """휴식과 과제를 번갈아 이어 붙인 연속 신호에서 선택 규칙을 시험한다.

    보정 구간(A)에서 오선택·오답 없이 과제 성공이 가장 높은 임계값을 고르고, 평가 구간(B)에서 확인한다.
    """
    clf = FBCCAClassifier(FREQS, FS)
    schedule = []
    for _ in range(3):
        for k in range(4):
            schedule += [(None, 10.0), (k, 8.0)]
    results = {}
    for part, s in (("A", seed + 11), ("B", seed + 22)):
        synth = SsvepSynth(fs=FS, seed=s)
        x, labels = _stream(synth, schedule, snr_db)
        ends, scores = _sliding_scores(clf, x)
        results[part] = (ends, scores, labels)

    top_a = results["A"][1].max(axis=1)
    min_scores = np.round(np.quantile(top_a, np.linspace(0, 0.98, 25)), 4)
    margins = np.round(np.arange(0.0, 0.61, 0.05), 2)
    rows = []
    for ms in min_scores:
        for m in margins:
            row = {"min_score": float(ms), "margin": float(m)}
            for part, (ends, scores, labels) in results.items():
                for key, val in _evaluate(_apply_rule(scores, ends, labels, ms, m), schedule, labels).items():
                    row[f"{part}_{key}"] = val
            rows.append(row)

    safe = [r for r in rows if r["A_false_per_min"] == 0 and r["A_task_wrong"] == 0]
    chosen = max(safe, key=lambda r: (r["A_task_success"], -r["min_score"], -r["margin"])) if safe else None
    summary = {"snr_db": snr_db, "refractory_s": REFRACTORY_S, "n_consecutive": 2,
               "found_zero_false_setting": chosen is not None,
               "rest_minutes_per_part": round((results["B"][2] == -1).sum() / FS / 60, 2),
               "tasks_per_part": sum(1 for k, d in schedule if k is not None)}
    if chosen:
        summary.update({k: chosen[k] for k in ("min_score", "margin")})
        summary.update({k: v for k, v in chosen.items() if k.startswith("B_")})
    return rows, summary


def sim_stream(seconds: float, realtime_seconds: float, seed: int = 0) -> tuple[list[dict], dict]:
    rows = []
    n_packets = int(seconds * FS / 5)
    for loss in (0.0, 0.001, 0.01, 0.05):
        emu = BoardEmulator(noise_source(seed=seed))
        link = LossyLink(loss=loss, duplicate=0.005, reorder=0.005, seed=seed + 7)
        sent = list(link.apply(emu.packets(n_packets)))
        got = []
        with UdpReceiver(StreamAssembler(), timeout_s=0.05) as rx:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

            def sender():
                for i, d in enumerate(sent):
                    sock.sendto(d, ("127.0.0.1", rx.port))
                    if i % 200 == 0:
                        time.sleep(0.002)  # 수신 버퍼가 넘치지 않게 조금씩 쉰다

            th = threading.Thread(target=sender)
            th.start()
            rx.run(lambda c, t: got.append(c), idle_stop_s=0.5)
            th.join()
            sock.close()
            st = rx.assembler.stats
        last_first = max(header_fields(d)[0] for d in sent)
        injected = sum(5 for f in link.stats.dropped_first_samples if f < last_first)
        rows.append({"loss_setting": loss, "packets_generated": n_packets,
                     "injected_missing_samples": injected, "detected_missing_samples": st.missing_samples,
                     "injected_duplicates": link.stats.duplicated, "detected_duplicates": st.duplicates,
                     "late_dropped": st.late_dropped, "measured_loss_pct": round(100 * st.loss_ratio, 3),
                     "match": injected == st.missing_samples and link.stats.duplicated == st.duplicates})
        print(f"  stream loss={loss} match={rows[-1]['match']}")

    # 실제 속도(250SPS)로 보내며 패킷 지연을 잰다. 보내는 쪽과 받는 쪽이 같은 PC라 같은 시계를 쓴다.
    emu = BoardEmulator(noise_source(seed=seed))
    lat = []
    n_rt = int(realtime_seconds * FS / 5)
    with UdpReceiver(StreamAssembler(), timeout_s=0.05) as rx:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

        def rt_sender():
            start = time.perf_counter()
            for i in range(n_rt):
                wait = start + i * 5 / FS - time.perf_counter()
                if wait > 0:
                    time.sleep(wait)
                sock.sendto(emu.next_packet(t0_us=int(time.perf_counter() * 1e6)), ("127.0.0.1", rx.port))

        th = threading.Thread(target=rt_sender)
        th.start()
        rx.run(lambda c, t: lat.append(t - c.t0_us / 1e6) if c.t0_us is not None else None, idle_stop_s=0.5)
        th.join()
        sock.close()
    lat_ms = np.array(lat) * 1000
    latency = {"packets": int(lat_ms.size), "p50_ms": round(float(np.percentile(lat_ms, 50)), 3),
               "p95_ms": round(float(np.percentile(lat_ms, 95)), 3), "max_ms": round(float(lat_ms.max()), 3),
               "seconds": realtime_seconds}
    np.save(OUT / "stream_latency_ms.npy", lat_ms)
    return rows, latency


def plot_all(acc_rows, nc_rows, nc_summary, stream_latency) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": ["Malgun Gothic", "DejaVu Sans"], "axes.unicode_minus": False,
                         "figure.dpi": 150})

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, snr in zip(axes, (-20, -15)):
        for method, style in (("CCA", "o--"), ("FBCCA", "s-")):
            pts = [(r["window_s"], r["accuracy"]) for r in acc_rows if r["snr_db"] == snr and r["method"] == method]
            ax.plot(*zip(*pts), style, label=method)
        ax.axhline(0.25, color="gray", lw=0.8, ls=":", label="우연 수준")
        ax.set(title=f"합성 신호, SNR {snr} dB", xlabel="판별 창 길이 (초)", ylabel="정확도", ylim=(0, 1.02))
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle("창 길이별 정확도 (표적 4개: 9, 10, 11.25, 12.86 Hz)")
    fig.tight_layout()
    fig.savefig(OUT / "sim_accuracy_window.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 4))
    for method, style in (("CCA", "o--"), ("FBCCA", "s-")):
        pts = [(r["snr_db"], r["accuracy"]) for r in acc_rows if r["window_s"] == 2.0 and r["method"] == method]
        ax.plot(*zip(*pts), style, label=method)
    ax.axhline(0.25, color="gray", lw=0.8, ls=":")
    ax.set(title="SNR별 정확도 (창 2초, 합성 신호)", xlabel="SNR (dB)", ylabel="정확도", ylim=(0, 1.02))
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "sim_accuracy_snr.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.8, 4))
    for m, color in ((0.0, "tab:red"), (0.2, "tab:orange"), (0.4, "tab:green")):
        sub = [r for r in nc_rows if r["margin"] == m]
        ax.plot([r["A_false_per_min"] for r in sub], [r["A_task_success"] for r in sub], "o-", ms=3,
                color=color, label=f"1·2위 차이 ≥ {m}")
    if nc_summary.get("found_zero_false_setting"):
        ax.plot([nc_summary["B_false_per_min"]], [nc_summary["B_task_success"]], "k*", ms=12,
                label="고른 설정의 평가 구간 결과")
    ax.set(xlabel="휴식 중 오선택 (회/분)", ylabel="과제 성공률 (첫 선택이 정답)",
           title=f"선택 규칙의 절충 (합성 신호, SNR {nc_summary['snr_db']} dB)\n점은 최고 점수 하한을 바꾼 것")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "sim_no_control.png")
    plt.close(fig)

    lat = np.load(OUT / "stream_latency_ms.npy")
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.hist(lat, bins=60, color="tab:blue")
    ax.axvline(stream_latency["p95_ms"], color="r", ls="--", label=f"p95 {stream_latency['p95_ms']:.2f} ms")
    ax.set(title="에뮬레이터→UDP→수신기 패킷 지연 (같은 PC)", xlabel="지연 (ms)", ylabel="패킷 수")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "sim_stream_latency.png")
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="시행 수를 줄여 빨리 돌린다")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    print("1/3 accuracy")
    acc = sim_accuracy(n_per_class=10 if args.quick else 30)
    write_csv(OUT / "sim_accuracy.csv", acc)
    print("2/3 no-control")
    nc_rows, nc_summary = sim_no_control(snr_db=-10)
    write_csv(OUT / "sim_no_control.csv", nc_rows)
    print("3/3 stream")
    st_rows, latency = sim_stream(seconds=20 if args.quick else 120, realtime_seconds=5 if args.quick else 30)
    write_csv(OUT / "sim_stream.csv", st_rows)

    plot_all(acc, nc_rows, nc_summary, latency)
    summary = {"no_control": nc_summary, "stream_latency": latency,
               "stream_all_match": all(r["match"] for r in st_rows),
               "fbcca_2s_snr-15": next(r["accuracy"] for r in acc if r["snr_db"] == -15 and r["window_s"] == 2.0 and r["method"] == "FBCCA"),
               "cca_2s_snr-15": next(r["accuracy"] for r in acc if r["snr_db"] == -15 and r["window_s"] == 2.0 and r["method"] == "CCA"),
               "runtime_s": round(time.time() - t0, 1), "quick": args.quick}
    (OUT / "sim_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

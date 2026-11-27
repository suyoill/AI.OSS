"""실제 에어팟 동작 기록(headtrack-desktop, 데이터 CC BY 4.0)을 내려받는다.

에어팟 맥스 2의 동작 센서(애플 CMHeadphoneMotionManager)를 맥에서 기록한 12회분이다. 회차마다
airpods.csv(동작), events.csv(화면에 띄운 지시와 그 시각), session.json만 받는다(합쳐서 약 40MB).
데이터는 저장소에 넣지 않는다.

사용법:
    python scripts/download_headtrack.py [--out data/headtrack]

출처:
    Tarigan, J. T., Nababan, A. M., Zendrato, N. (2026). Consumer head trackers for desktop spatial audio:
    recorder, analysis and data. https://github.com/jttarigan/headtrack-desktop
    코드 MIT, runs/의 기록 CC BY 4.0. 아래 커밋의 파일을 받는다.
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

COMMIT = "198e6b8cddab1031fc63a9544fed1d9bae093bf7"
RAW = f"https://raw.githubusercontent.com/jttarigan/headtrack-desktop/{COMMIT}/"
FILES = ("airpods.csv", "events.csv", "session.json", "headphones.json")
# 논문의 회차 목록(sessions.json)에 없는 나머지 기록 폴더
EXTRA = ("runs/20261023T075304Z_ht_core", "runs/20261023T082015Z_ht_core",
         "runs/20261023T083336Z_ht_core", "runs/20261023T085519Z_ht_core")


def fetch(path: str) -> bytes:
    with urllib.request.urlopen(RAW + path, timeout=300) as resp:
        return resp.read()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="data/headtrack", help="저장할 폴더")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    sessions = json.loads(fetch("headtrack/paper/sessions.json"))
    (out / "sessions.json").write_text(json.dumps(sessions, ensure_ascii=False, indent=1), encoding="utf-8")
    listed = {s["path"] for s in sessions["sessions"]}
    todo = sessions["sessions"] + [{"label": f"X{i + 1}", "path": p, "condition": "목록에 없는 기록"}
                                    for i, p in enumerate(EXTRA) if p not in listed]
    for s in todo:
        name = s["path"].split("/")[-1]
        (out / name).mkdir(exist_ok=True)
        for f in FILES:
            target = out / name / f
            if target.exists() and target.stat().st_size > 0:
                continue
            try:
                target.write_bytes(fetch(f"{s['path']}/{f}"))
            except Exception as e:  # 회차에 따라 없는 파일이 있을 수 있다
                print(f"skip  {name}/{f}: {e}", file=sys.stderr)
        print(f"ok    {s['label']:>3} {name} ({s.get('condition', '')})")
    print(f"done: {len(todo)} sessions in {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

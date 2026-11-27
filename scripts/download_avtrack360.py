"""VR 헤드셋을 쓰고 360도 영상을 보는 동안의 머리 회전 공개 기록(AVTrack360)을 내려받는다.

48명이 HTC Vive로 30초짜리 영상 20개를 본 기록이다(사람당 10분, 모두 8시간). 0.1초마다 pitch, yaw, roll 각도(도)가 있다.
사람별 JSON 48개(약 46MB)만 받는다. 저장소에 함께 들어 있는 재생 프로그램 같은 실행 파일은 받지 않는다.
데이터는 이 저장소에 넣지 않는다.

사용법:
    python scripts/download_avtrack360.py [--out data/avtrack360]

출처:
    Fremerey, S., Singla, A., Meseberg, K., Raake, A. (2018). AVTrack360: An open dataset and software recording
    people's head rotations watching 360° videos on an HMD. ACM Multimedia Systems Conference (MMSys '18).
    https://github.com/Telecommunication-Telemedia-Assessment/AVTrack360 (Zenodo 10.5281/zenodo.1220403, 데이터 CC BY 4.0)
    아래 커밋의 파일을 받는다.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = "Telecommunication-Telemedia-Assessment/AVTrack360"
COMMIT = "b0585d61feaf2935e26700b258cd616634531212"
RAW = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/"
TREE = f"https://api.github.com/repos/{REPO}/git/trees/{COMMIT}?recursive=1"
PATTERN = re.compile(r"^AVTrack360_dataset/Head_rotation/(\d+)\.json$")


def fetch(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=300) as resp:
        return resp.read()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="data/avtrack360", help="저장할 폴더")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tree = json.loads(fetch(TREE))["tree"]
    files = sorted((int(m.group(1)), e["path"], e["size"]) for e in tree if (m := PATTERN.match(e["path"])))

    def get(item) -> str:
        label, path, size = item
        target = out / f"{label}.json"
        if not (target.exists() and target.stat().st_size == size):
            target.write_bytes(fetch(RAW + path))
        return "ok" if target.stat().st_size == size else f"FAILED {path}"

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(get, files))
    bad = [r for r in results if r != "ok"]
    for r in bad:
        print(r, file=sys.stderr)
    print(f"done: {len(results) - len(bad)}/{len(results)} files in {out}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())

"""변조 깊이를 낮춘 자극과 빠른 깜빡임의 SSVEP 공개 데이터(Zenodo 5907009)를 내려받는다.

데이터는 저장소에 넣지 않는다. 이 스크립트로 각자 내려받아 쓴다.
라이선스가 CC BY-NC-SA 4.0(비상업, 같은 조건으로 공유)이다. 이 저장소에서는 판별기를 평가하는 데에만 쓰고,
데이터와 그것을 가공한 파일을 저장소에 올리지 않는다. 상업적인 용도로는 쓸 수 없다.

받는 파일(96개, 약 1.76GB)
- 변조 깊이 실험: P1~P4, 자극 12·14·16·18Hz, 변조 깊이 100·80·60·50·40·30% (P{n}_low_{깊이}.set/.fdt)
- 주파수 실험: P1~P12, 낮은 주파수 묶음(P{n}_low)과 높은 주파수 묶음(P{n}_high)
높은 주파수의 변조 깊이 실험 파일(P{n}_high_{깊이})은 받지 않는다.

사용법:
    python scripts/download_ladouce2022.py [--out data/ladouce2022] [--parts depth,freq]

출처:
    Ladouce, S., Darmet, L., Torre Tresols, J. J., Velut, S., Ferraro, G., & Dehais, F. (2022).
    Improving user experience of SSVEP BCI through low amplitude depth and high frequency stimuli design.
    Scientific Reports, 12, 8865. https://doi.org/10.1038/s41598-022-12733-0
    데이터: https://doi.org/10.5281/zenodo.5907009 (CC BY-NC-SA 4.0)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

RECORD_API = "https://zenodo.org/api/records/5907009"
PATTERNS = {
    "depth": re.compile(r"P\d+_low_\d+\.(set|fdt)$"),
    "freq": re.compile(r"P\d+_(low|high)\.(set|fdt)$"),
}


def md5_of(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def get_one(f: dict, out: Path) -> str:
    """파일 하나를 받아 검사합(md5)을 확인한다. 결과: 'skip', 'ok', 또는 오류 설명."""
    target = out / f["key"]
    algo, _, expected = f.get("checksum", "").partition(":")
    if target.exists() and target.stat().st_size == f["size"] and (algo != "md5" or md5_of(target) == expected):
        return "skip"
    part = target.with_suffix(target.suffix + ".part")
    last = ""
    for attempt in range(3):
        try:
            h = hashlib.md5()
            with urllib.request.urlopen(f["links"]["self"], timeout=300) as resp, part.open("wb") as dst:
                for block in iter(lambda: resp.read(1 << 20), b""):
                    h.update(block)
                    dst.write(block)
            if part.stat().st_size != f["size"]:
                last = "크기가 다르다"
            elif algo == "md5" and h.hexdigest() != expected:
                last = "검사합이 다르다"
            else:
                part.replace(target)
                return "ok"
        except Exception as e:  # 연결이 끊기면 잠시 뒤 다시 받는다
            last = repr(e)
        time.sleep(3 * (attempt + 1))
    part.unlink(missing_ok=True)
    return "실패: " + last


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="data/ladouce2022", help="저장할 폴더")
    parser.add_argument("--parts", default="depth,freq", help="받을 묶음(depth, freq)")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(RECORD_API, timeout=60) as resp:
        record = json.load(resp)
    print(f"record: {record['metadata']['title']} / license: {record['metadata'].get('license', {}).get('id')}")
    print("비상업 조건의 데이터다. 평가에만 쓰고 저장소에 올리지 않는다.")

    wanted = [PATTERNS[p] for p in args.parts.split(",") if p in PATTERNS]
    files = sorted((f for f in record["files"] if any(w.match(f["key"]) for w in wanted)), key=lambda f: f["key"])
    total = sum(f["size"] for f in files)
    print(f"{len(files)} files, {total / 1e6:.0f} MB", flush=True)

    failed = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for f, res in zip(files, pool.map(lambda f: get_one(f, out), files)):
            print(f"{res:5s} {f['key']} ({f['size'] / 1e6:.1f} MB)", flush=True)
            if res not in ("ok", "skip"):
                failed.append(f["key"])
    if failed:
        print(f"받지 못한 파일 {len(failed)}개: {failed}", file=sys.stderr)
        return 1
    print(f"done: {len(files)} files in {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

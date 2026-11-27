"""눈을 뜬 뇌파와 감은 뇌파의 공개 기록(PhysioNet EEG Motor Movement/Imagery Dataset)을 내려받는다.

109명, 64채널, 160Hz. 사람마다 1분짜리 기록 두 개만 받는다: R01(눈 뜨고 가만히), R02(눈 감고 가만히).
합쳐서 약 280MB다. 받은 파일은 공개된 SHA-256 값과 맞는지 확인한다. 데이터는 저장소에 넣지 않는다.

사용법:
    python scripts/download_eegbci.py [--out data/eegbci] [--subjects 109]

출처(ODC Attribution License v1.0):
    Schalk, G., McFarland, D. J., Hinterberger, T., Birbaumer, N., Wolpaw, J. R. (2004). BCI2000: A General-Purpose
    Brain-Computer Interface (BCI) System. IEEE Transactions on Biomedical Engineering 51(6), 1034-1043.
    Goldberger, A. L. et al. (2000). PhysioBank, PhysioToolkit, and PhysioNet. Circulation 101(23), e215-e220.
    https://doi.org/10.13026/C28G6P
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = "https://physionet.org/files/eegmmidb/1.0.0/"
RUNS = (1, 2)   # 1 = 눈 뜸, 2 = 눈 감음


def fetch(path: str) -> bytes:
    with urllib.request.urlopen(BASE + path, timeout=300) as resp:
        return resp.read()


def verified(target: Path, sha: str) -> bool:
    return target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() == sha


def get_one(out: Path, rel: str, sha: str) -> str:
    """파일 하나를 받아 SHA-256을 확인한다. 세 번까지 다시 받는다."""
    target = out / rel.split("/")[-1]
    why = "checksum mismatch"
    for _ in range(3):
        if verified(target, sha):
            return "ok"
        try:
            target.write_bytes(fetch(rel))
        except Exception as e:
            why = str(e)
    return "ok" if verified(target, sha) else f"FAILED {rel}: {why}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="data/eegbci", help="저장할 폴더")
    parser.add_argument("--subjects", type=int, default=109, help="앞에서부터 받을 사람 수")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    wanted = {f"S{s:03d}/S{s:03d}R{r:02d}.edf" for s in range(1, args.subjects + 1) for r in RUNS}
    sums = {}
    for line in fetch("SHA256SUMS.txt").decode("utf-8").splitlines():
        sha, _, rel = line.partition(" ")
        if rel.strip() in wanted:
            sums[rel.strip()] = sha
    missing = wanted - set(sums)
    if missing:
        print("목록에 없는 파일:", sorted(missing)[:5], file=sys.stderr)
        return 1
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda kv: get_one(out, *kv), sorted(sums.items())))
    bad = [r for r in results if r != "ok"]
    for r in bad:
        print(r, file=sys.stderr)
    print(f"done: {len(results) - len(bad)}/{len(results)} files in {out}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())

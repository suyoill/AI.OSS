"""EarSet 공개 데이터셋(Zenodo 8142332, CC-BY-4.0)을 내려받는다. 326MB 압축 파일 하나다.

귀 안에 넣는 장치의 관성 센서(가속도·자이로, 양쪽 귀, 약 100Hz)로 30명이 고개·얼굴 동작과 걷기·달리기를
2분씩 한 기록이다. 데이터는 저장소에 넣지 않는다. 압축은 풀지 않고 그대로 읽는다.

사용법:
    python scripts/download_earset.py [--out data/earset]

출처:
    Montanari, A., Ferlini, A., Balaji, A. N., Mascolo, C., Kawsar, F. (2023).
    EarSet: A Multi-Modal Dataset for Studying the Impact of Head and Facial Movements on In-Ear PPG Signals.
    Scientific Data 10, 850. 데이터: https://doi.org/10.5281/zenodo.8142332 (CC-BY-4.0)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

RECORD_API = "https://zenodo.org/api/records/8142332"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="data/earset", help="저장할 폴더")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    with urllib.request.urlopen(RECORD_API, timeout=60) as resp:
        record = json.load(resp)
    print(f"record: {record['metadata']['title']} / license: {record['metadata'].get('license', {}).get('id')}")
    for f in record["files"]:
        target = out / f["key"]
        if target.exists() and target.stat().st_size == f["size"]:
            print(f"skip  {f['key']}")
            continue
        print(f"get   {f['key']} ({f['size'] / 1e6:.1f} MB)")
        md5 = hashlib.md5()
        with urllib.request.urlopen(f["links"]["self"], timeout=600) as resp, target.open("wb") as dst:
            while chunk := resp.read(1 << 20):
                md5.update(chunk)
                dst.write(chunk)
        algo, _, expected = f.get("checksum", "").partition(":")
        if algo == "md5" and md5.hexdigest() != expected:
            print(f"checksum mismatch: {f['key']}", file=sys.stderr)
            return 1
    print(f"done: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

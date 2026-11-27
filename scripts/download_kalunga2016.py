"""Kalunga2016 SSVEP 공개 데이터셋(Zenodo 2392979, CC-BY-4.0)을 내려받는다.

데이터는 저장소에 넣지 않는다. 이 스크립트로 각자 내려받아 쓴다.

사용법:
    python scripts/download_kalunga2016.py [--out data/kalunga2016]

출처:
    Kalunga, E. K., Chevallier, S., Barthélemy, Q., et al. (2016).
    Online SSVEP-based BCI using Riemannian geometry. Neurocomputing, 191, 55-68.
    https://doi.org/10.1016/j.neucom.2016.01.007
    데이터: https://zenodo.org/records/2392979 (CC-BY-4.0)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

RECORD_API = "https://zenodo.org/api/records/2392979"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="data/kalunga2016", help="저장할 폴더")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    with urllib.request.urlopen(RECORD_API, timeout=60) as resp:
        record = json.load(resp)

    license_id = record["metadata"].get("license", {}).get("id")
    print(f"record: {record['metadata']['title']} / license: {license_id}")

    files = sorted(record["files"], key=lambda f: f["key"])
    for f in files:
        target = out / f["key"]
        if target.exists() and target.stat().st_size == f["size"]:
            print(f"skip  {f['key']}")
            continue
        print(f"get   {f['key']} ({f['size'] / 1e6:.1f} MB)")
        with urllib.request.urlopen(f["links"]["self"], timeout=300) as resp:
            data = resp.read()
        algo, _, expected = f.get("checksum", "").partition(":")
        if algo == "md5" and hashlib.md5(data).hexdigest() != expected:
            print(f"checksum mismatch: {f['key']}", file=sys.stderr)
            return 1
        target.write_bytes(data)

    print(f"done: {len(files)} files in {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

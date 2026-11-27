import os
from pathlib import Path

# LSL 시험은 이 PC 안에서만 스트림을 찾게 한다(pylsl을 불러오기 전에 정해야 한다)
os.environ.setdefault("LSLAPICFG", str(Path(__file__).resolve().parents[1] / "config" / "lsl_api.cfg"))

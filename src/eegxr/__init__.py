"""eegxr: XR 헤드셋용 오픈소스 뇌파 수집·SSVEP 입력 툴킷.

모듈
- packet: 보드와 노트북 사이의 UDP 패킷 형식
- emulator: 보드가 없을 때 같은 패킷을 보내는 보드 에뮬레이터
- receiver: 패킷 수신, 중복·역순 정리, 누락 검출
- lsl_out: Lab Streaming Layer로 내보내기(pylsl이 있을 때)
- synth: 시험용 SSVEP 합성 뇌파
- ssvep: CCA·FBCCA 판별과 선택 규칙
- itr: 정보 전송률(ITR) 계산
"""

__version__ = "0.1.0"

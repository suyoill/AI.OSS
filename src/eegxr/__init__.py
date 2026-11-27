"""eegxr: 뇌파로 사람을 선택하는 XR 협동 입력 오픈소스 툴킷.

사람 선택
- tracking: 상대 사용자 표, 자극 주파수 배정, 추적 끊김 처리
- selector: 사람 선택 상태 기계(후보 한정, 판별 고정, 명령), 상호 선택
- confirm: 뇌파 전극으로 턱 힘주기 검출
- motion: 이어폰·헤드셋 관성 센서로 고개 끄덕임·가로젓기 인식
- modes: 손을 쓰지 않는 화면 전환(VR·AR·FPV). 턱 한 번·두 번 구분, 전환 규칙
- streaming: 연속 뇌파용 FBCCA(후보만 계산)
- riemann: 보정 기록으로 학습하는 판별 모델(공분산 행렬의 리만 거리)
- stimulus: 정현파 자극, 변조 깊이·자극량 상한, 늦은 프레임, 묶음 표시자
- clock: 측정 회로 시계와 처리부 시계 맞추기
- quality: 전극 접촉 품질과 판별 보류
- replay: 장면 대본과 뇌파를 함께 재생

수집·판별
- packet: 보드와 노트북 사이의 UDP 패킷 형식
- emulator: 보드가 없을 때 같은 패킷을 보내는 보드 에뮬레이터
- receiver: 패킷 수신, 중복·역순 정리, 누락 검출
- lsl_out: Lab Streaming Layer로 내보내기(pylsl이 있을 때)
- synth: 시험용 SSVEP 합성 뇌파
- ssvep: CCA·FBCCA 판별과 선택 규칙
- itr: 정보 전송률(ITR) 계산
"""

__version__ = "0.4.0"

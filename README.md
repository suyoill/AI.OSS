# eegxr: XR 헤드셋용 오픈소스 뇌파 수집·SSVEP 입력 툴킷

[![tests](https://github.com/suyoill/AI.OSS/actions/workflows/tests.yml/badge.svg)](https://github.com/suyoill/AI.OSS/actions/workflows/tests.yml)

대전대학교 2026 AI·OSS 프로젝트 동아리 활동 저장소. 활동분야: OSS 활용 · OSS 기여 · 융합·창업 연계

저가 뇌파 보드(TI ADS1299 + ESP32-S3)와 XR 기기를 잇는 **수집 → 정리 → 기록 → 판별** 파이프라인을 오픈소스로 만들고,
**실제 공개 뇌파 12명 데이터**로 검증한다. 보드가 나오기 전에는 같은 패킷을 내는 에뮬레이터로 개발한다.

## 한눈에 보기

```
[보드 ADS1299+ESP32-S3]           [노트북]
   또는 보드 에뮬레이터  --UDP-->  수신기(중복·역순 정리, 결측 NaN·집계) --> LSL 기록
                                          |
                                          +--> SSVEP 판별(CCA·FBCCA) --> 선택 규칙 --> XR 앱
```

| 모듈 | 하는 일 | 시험 |
|---|---|---|
| `packet` | 26바이트 헤더 + 24비트 샘플 패킷 만들기·읽기 | 길이·경계값·오류 패킷 |
| `emulator` | 보드와 같은 패킷 생성, 손실·중복·역순 일부러 넣기 | 수신기 시험에 사용 |
| `receiver` | 샘플 번호로 순서 맞춤, 중복 제거, 결측을 NaN으로 남기고 셈 | 넣은 결측 = 찾은 결측 |
| `lsl_out` | Lab Streaming Layer로 내보내기 | 같은 PC 안에서 주고받기 |
| `synth` | 시험용 SSVEP 합성 뇌파 | - |
| `ssvep` | CCA, FBCCA, 선택 규칙(최고 점수 하한 + 1·2위 차이 + 연속 일치) | 알려진 사인파 판별 |
| `itr` | 정보 전송률(Wolpaw) | 손 계산 값과 비교 |

## 결과 요약

자세한 내용과 그림: [docs/results](docs/results/README.md)

| 확인한 것 | 결과 |
|---|---|
| 실제 뇌파, 자극 3종 판별 (12명 평균) | FBCCA **2초 85.3%**, **4초 92.2%** (CCA 2초 69.4%) |
| 실제 뇌파, 휴식 포함 4종 (보정 회차와 평가 회차 분리) | 4초 창: 정확도 80.6%, **휴식 중 오선택 8.7%** (아직 0이 아님) |
| 무선 손실 흉내 (0~5%) | 넣은 결측 수 = 찾은 결측 수 (4가지 조건 모두 일치) |
| 같은 PC 안 패킷 지연 | 중앙값 0.44ms, p95 0.75ms |
| 시험 | 33개 통과 (GitHub Actions에서 Python 3.11·3.12로 자동 실행) |

## 빠른 시작

```bash
python -m venv .venv
.venv/Scripts/activate          # 맥·리눅스: source .venv/bin/activate
pip install -e ".[dev,lsl,analysis]"
pytest -q                        # 시험
python scripts/run_simulations.py            # 시뮬레이션 3종 (약 1~2분)
python scripts/download_kalunga2016.py       # 공개 뇌파 110MB 받기
python scripts/run_kalunga2016.py            # 실제 뇌파 평가
```

```python
from eegxr.ssvep import FBCCAClassifier, SelectionRule
clf = FBCCAClassifier(freqs=(9.0, 10.0, 11.25, 90/7), fs=250.0)
rule = SelectionRule(min_score=1.0, margin=0.1, n_consecutive=2)
choice = rule.update(clf.scores(eeg_window))   # eeg_window: (채널, 샘플) µV
```

## 폴더

```
src/eegxr/        툴킷
tests/            시험(pytest)
scripts/          시뮬레이션, 공개 데이터 받기·평가
docs/             패킷 형식, 결과, 활동 기록, 동아리 소개 초안
config/           시험용 LSL 설정(이 PC 안에서만 찾기)
```

## 지금 상태와 다음 단계

| 항목 | 상태 |
|---|---|
| 수집·정리·LSL·판별 소프트웨어 | 완료, 시험 통과 |
| 실제 공개 뇌파 검증 | 완료 (휴식 오선택은 남은 과제) |
| ADS1299 + ESP32-S3 보드·펌웨어 | 다음 단계 (패킷 규격과 에뮬레이터는 준비됨) |
| Unity·Quest 화면 자극과 실시간 데모 | 다음 단계 |
| 업스트림 기여 (BrainFlow, LSL4Unity) | 초안 준비, 재현 뒤 제출 → [CONTRIBUTIONS.md](CONTRIBUTIONS.md) |

이 툴킷을 바탕으로 한 응용 기술은 특허 출원을 준비 중이다. 출원 전까지 해당 응용은 이 저장소에 넣지 않는다.

## 안전

- 깜빡이는 시각 자극은 광과민성 발작을 일으킬 수 있다. 사용 전에 광과민성 여부를 확인하고, 발표·시연 장소에서는 자극 화면을 띄우지 않는다.
- 자작 뇌파 보드는 배터리로만 구동하고, 전극 모사 부하 시험과 전기 안전 점검을 통과한 뒤에만 사람이 착용한다.

## 기록과 협업

- 할 일은 Issue로 나누고, 변경은 브랜치 → Pull Request → 자동 시험 통과 뒤 병합한다.
- 활동 기록: [docs/activity-log.md](docs/activity-log.md) · AI 사용과 검증: [AI_USAGE.md](AI_USAGE.md)
- 사용한 오픈소스·데이터와 라이선스: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)

## 라이선스

MIT. 공개 데이터(Kalunga2016)는 CC-BY-4.0이며 이 저장소에 넣지 않는다.

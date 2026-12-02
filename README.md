# eegxr: 뇌파로 사람을 선택하는 XR 협동 입력 오픈소스 툴킷

[![tests](https://github.com/suyoill/AI.OSS/actions/workflows/tests.yml/badge.svg)](https://github.com/suyoill/AI.OSS/actions/workflows/tests.yml)

대전대학교 2026 AI·OSS 프로젝트 동아리 · 팀 수요일 · 활동분야: AI 활용 · OSS 활용 · OSS 기여(MIT 공개, 다른 프로젝트 개선 제안 정리) · 융합·창업 연계

**바라본 사람을 뇌파로 선택하고, 턱에 힘을 주어 확정하면, 그 사람의 XR 기기로 명령이 간다.**
이 저장소는 그 방법의 구현과 검증 결과, 그리고 이를 받치는 뇌파 수집·판별 툴킷을 담는다.
보드와 헤드셋이 나오기 전이라, 보드는 같은 패킷을 내는 에뮬레이터로, 뇌파는 **실제 공개 뇌파 12명 데이터**로 확인했다. 가림은 장면 대본으로, 턱 힘주기는 합성 근전도로 넣었다.
같은 입력으로 손을 쓰지 않고 VR·AR·드론 FPV 화면을 오가는 기능도 넣었다(턱 두 번, 고개 기울이기).

## 한눈에 보기

```mermaid
flowchart LR
    A[상대 위치 갱신] --> B[사람마다 다른<br>자극 주파수]
    B --> C[뇌파 판별<br>지금 보이는 사람만 후보]
    C --> D[선택 상태]
    D --> E[턱 힘주기 시작<br>판별 결과 고정]
    E --> F[확정<br>그 사람의 기기로 명령]
    A -. 0.5초 넘게 끊김 .-> G[후보 제외<br>선택 취소]
```

```
[보드 ADS1299+ESP32-S3]           [노트북·헤드셋]
   또는 보드 에뮬레이터  --UDP-->  수신기(중복·역순 정리, 결측 표시) --> LSL 기록
                                          |
                                          +--> 연속 FBCCA 판별 --> 사람 선택 상태 기계 --> 명령
```

## 핵심 기술

사람은 메뉴와 달리 움직이고 가려진다. 그때 생기는 문제를 다음 장치로 푼다. 자세한 설명: [docs/technology.md](docs/technology.md)

| 문제 | 장치 |
|---|---|
| 가려진 사람이 선택된다 | 위치가 0.5초 넘게 끊기면 표시자·판별 후보·선택에서 함께 뺀다. 다시 나타나면 그 뒤의 뇌파만 쓴다 |
| 확정 동작(턱 힘주기)의 근전도가 판별을 흔든다 | 선택과 확정을 나누고, 힘이 들어가는 순간부터 판별 결과를 고정한다. 센서는 뇌파 전극 그대로 |
| 사람이 늘면 깜빡임도 는다 | 정현파 변조, 변조 깊이와 총량(면적 × 깊이) 상한, 깜빡임 없는 대체 선택 방식 |
| 두 사람이 서로를 고른다 | 확정 시각을 같은 시계로 맞춰 2초 안이면 공동 명령 |
| 턱을 쓰기 어렵다 | 이어폰 동작 센서로 고개 끄덕임(확정)과 가로젓기(취소)를 인식한다 |
| 두 손이 조종기에 묶여 화면을 바꿀 수 없다 | 턱 두 번으로 VR·AR·FPV 화면을 오간다(한 번은 사람에게 명령). 나갈 때는 고개 기울이기로도 된다 |

## AI 활용

이 프로젝트에서 AI는 신호에서 사용자의 의도를 알아내는 데 쓴다.

| 쓰는 곳 | 방법 | 확인한 기록 |
|---|---|---|
| 뇌파에서 바라보는 대상 판별 | CCA, FBCCA (학습 데이터가 필요 없다) | 실제 공개 뇌파 12명, 2초 창 85.3% |
| 턱 힘주기 인식 | 뇌파 전극의 30~90Hz 세기와 지속 시간 | 실제 뇌파 + 합성 근전도 |
| 고개 동작 인식 | 관성 센서의 회전 방향이 번갈아 바뀌는 규칙 | 실제 이어폰 기록 30명 가운데 10명으로 값을 정하고 다른 20명으로 평가, 끄덕임 90.7% |

값은 일부 기록으로 정하고 다른 기록으로만 평가했다. 사용자별 보정 기록으로 학습하는 판별 모델과도 견줬고, 평균은 학습 없는 방식이 높았다(아래 결과 요약).

## 결과 요약

자세한 내용과 그림: [docs/results](docs/results/README.md)

| 확인한 것 | 결과 |
|---|---|
| 실제 뇌파, 자극 3종 판별 (12명 평균) | FBCCA **2초 85.3%**, 4초 92.2% (CCA 2초 69.4%) |
| 가려진 사람에게 전달된 명령 (145번, 가림은 장면 대본, 턱은 합성 근전도) | 기준 방식 100건(69.0%) → 본 방법 **0건** |
| 바라보며 턱으로 확정 (286번, 턱은 합성 근전도) | 맞는 사람에게 **80.8%**, 다른 사람에게 7.3%, 전달 안 됨 11.9% |
| 휴식 17.9분 동안 잘못 나간 명령 | **0건** |
| 보정 2분으로 학습한 판별 모델과 견주기 | 평균은 학습 없는 방식이 높다(2초 창 82.8% 대 69.2%). 이 82.8%는 사람마다 첫 회차(학습에 쓴 회차)를 뺀 평가 회차만 센 값이라, 전체 회차로 낸 위의 85.3%와 다르다. 반응이 약한 한 사람은 학습 모델을 쓰면 전달률 8.3% → 58.3% |
| 눈에 덜 거슬리는 자극 (다른 공개 뇌파) | 밝기가 변하는 폭을 30%로 줄여도 2초 창 95.0% → 90.4%(4명). 빠른 깜빡임은 61.5% → 50.3%(12명, 12종) |
| 확정 순간의 창으로 새로 판별하면 (턱은 합성 근전도) | 전달률 1.0% (결과를 붙잡아 두면 80.8%) |
| 이어폰 동작 센서로 고개 동작 인식 (실제 기록 30명 가운데 10명으로 값을 정하고 다른 20명으로 평가) | 끄덕임 **90.7%**, 가로젓기 **99.5%**, 서로 혼동 0건 |
| 뇌파로 고르고 끄덕여 확정 (281번) | 맞는 사람에게 **75.4%**, 가로저어 취소 99.1% |
| 실제 에어팟 기록 (공개 데이터, 한 사람, 받은 12회분 88분 가운데 평가에 쓴 11회) | 빠른 끄덕임 14번 중 13번, 가로젓기 8번 중 7번 인식 |
| 턱 두 번으로 화면 전환 (295번, 턱은 합성 근전도) | **99.3%** 전환, 전환하려다 사람에게 나간 명령 2건(미루지 않으면 197건) |
| 고개 기울이기로 화면 전환 (869번) | 80.8% 인식. VR 영상을 본 7.9시간에 잘못 인식 14번(가로젓기 281번) |
| 뇌파만으로 화면 전환 | 표시자 2초 응시 72.4%, 눈 감기는 5초 안 43.0%(보조 수단) |
| 깜빡임 총량 상한 (무작위 장면 1만 개) | 상한 초과 10.6% → 0% |
| 수신기가 결측을 맞게 세는지 (같은 PC 안 UDP에 결측을 일부러 0~5% 넣음) | 넣은 결측 수 = 찾은 결측 수 (4조건 모두) |
| 자동 시험 | 로컬에서 125개 통과. GitHub Actions(Python 3.11·3.12)는 numpy·scipy·pytest만 설치하므로 pylsl이 필요한 LSL 시험 1개는 건너뛴다 |

뇌파와 시선 전환은 실제 기록이고, 가림과 턱 힘주기는 가정(장면 대본, 합성 근전도)이다. 고개 동작은 실제 이어폰 기록이다.
화면 전환은 이 기록들과 VR 헤드셋의 머리 움직임 기록(48명), 눈을 뜨고 감은 뇌파(109명)를 재생해 쟀다. 실제 헤드셋과 드론으로 한 실험은 아니다.
남은 문제도 그대로 적었다. 턱 힘주기를 넣지 않은 141.6분 재생에서 근육 잡음 때문에 의도하지 않은 명령이 5건 나갔고, 12명 중 한 명은 전달률이 8%였다.

![한 장면](docs/results/person_timeline.png)

## 모듈

| 모듈 | 하는 일 |
|---|---|
| `tracking` | 상대 사용자 표, 자극 주파수 배정·보존, 추적 끊김 처리, 머리 방향 대체 선택 |
| `selector` | 사람 선택 상태 기계(후보 한정, 선택 상태, 판별 고정, 명령), 상호 선택 |
| `confirm` | 뇌파 전극의 30~90Hz로 턱 힘주기 검출(두 임계값, 지속 시간, 좌우) |
| `motion` | 이어폰·헤드셋 관성 센서로 고개 끄덕임·가로젓기 인식, 에어팟 동작 기록(CSV) 읽기 |
| `modes` | 화면 전환(VR·AR·FPV): 턱 한 번·두 번 구분, 전환 규칙, 표시자 응시, 끊긴 영상에서 돌아오기 |
| `streaming` | 연속 뇌파용 FBCCA. 후보 주파수만 계산, 결측 구간 표시 |
| `riemann` | 보정 기록으로 학습하는 판별 모델(공분산 행렬의 리만 거리). 휴식도 하나의 상태로 학습 |
| `stimulus` | 정현파 자극, 변조 깊이·자극량 상한, 늦은 프레임 기록, 묶음 표시자 |
| `clock` | 측정 회로 시계를 처리부 시계로 변환(t_p = a × t_m + b) |
| `quality` | 전극 접촉 품질(이탈 신호, 전원 잡음, 진폭)과 판별 보류 |
| `replay` | 장면 대본과 뇌파를 같은 시간축으로 재생 |
| `packet` | 26바이트 헤더 + 24비트 샘플 UDP 패킷 |
| `emulator` | 보드와 같은 패킷 생성, 손실·중복·역순 일부러 넣기 |
| `receiver` | 순서 맞춤, 중복 제거, 결측을 NaN으로 남기고 셈 |
| `lsl_out` | Lab Streaming Layer로 내보내기 |
| `ssvep` | CCA, FBCCA, 선택 규칙 |
| `synth` | 시험용 합성 뇌파, 합성 근전도 |
| `itr` | 정보 전송률(Wolpaw) |

## 빠른 시작

```bash
python -m venv .venv
.venv/Scripts/activate          # 맥·리눅스: source .venv/bin/activate
pip install -e ".[dev,lsl,analysis]"
pytest -q                                    # 시험 125개
python scripts/download_kalunga2016.py       # 공개 뇌파 110MB 받기
python scripts/run_kalunga2016.py            # 판별기 평가
python scripts/run_person_selection.py       # 사람 선택 재생 실험 (약 12분)
python scripts/download_earset.py            # 공개 이어폰 동작 기록 326MB 받기
python scripts/run_earset_gestures.py        # 고개 동작 인식 평가 (약 10분)
python scripts/run_nod_confirm.py            # 뇌파로 고르고 끄덕여 확정
python scripts/download_headtrack.py         # 공개된 실제 에어팟 동작 기록 41MB 받기
python scripts/run_airpods_real.py           # 실제 에어팟 기록으로 확인
python scripts/run_mode_switch.py            # 화면 전환: 턱 두 번, 표시자 응시 (약 12분)
python scripts/download_avtrack360.py        # 공개 VR 헤드셋 머리 회전 기록 46MB 받기
python scripts/run_head_switch.py            # 화면 전환: 고개 기울이기
python scripts/download_eegbci.py            # 눈 뜬·감은 공개 뇌파 280MB 받기
python scripts/run_eyes_closed.py            # 화면 전환: 눈 감기
python scripts/run_trained_decoder.py        # 보정 기록으로 학습한 판별 모델과 견주기 (약 15분)
python scripts/download_ladouce2022.py       # 덜 거슬리는 자극의 공개 뇌파 1.76GB 받기 (비상업 조건)
python scripts/run_stimulus_comfort.py       # 밝기 변화를 줄인 자극과 빠른 깜빡임 평가 (약 10분)
python scripts/run_logic_sims.py             # 깜빡임 총량, 상호 선택
python scripts/make_deck_figures.py          # 발표 그림 만들기(발표 자료 폴더는 저장소에 넣지 않음)
python scripts/run_simulations.py            # 합성 신호 시뮬레이션
```

```python
from eegxr.tracking import TargetTable
from eegxr.selector import PersonSelector, SelectorConfig
from eegxr.confirm import ClenchDetector

table = TargetTable(freqs=(13.0, 17.0, 21.0), stale_s=0.5)
selector = PersonSelector(device_id=100, table=table, config=SelectorConfig(min_score=0.45, margin=0.1))
detector = ClenchDetector()

table.update_position(201, t)                      # 카메라가 상대(장치 201)를 찾을 때마다
selector.tick(t)                                   # 추적이 끊긴 사람은 후보에서 빠지고 선택이 취소된다
freqs = [f for f, _ in selector.eligible(t)]       # 지금 판별에 쓸 주파수
selector.on_scores(t, freqs, scorer.scores(freqs)) # scorer: eegxr.streaming.StreamScorer
for event in detector.update(t, emg_left, emg_right):
    command = selector.on_clench(*event)           # 확정이면 Command(보낸 장치, 받을 장치)
```

화면 전환까지 쓰려면 턱 사건을 한 번·두 번으로 갈라 보낸다(위의 마지막 두 줄 대신).

```python
from eegxr.modes import ClenchPattern, ModeSwitch, dispatch_clench

pattern, view = ClenchPattern(), ModeSwitch(immersive="fpv")    # "vr" 또는 "fpv"
view.on_frame(t)                                   # 드론 영상의 새 프레임이 올 때마다
events = dispatch_clench(pattern.update(t, detector.update(t, emg_left, emg_right)), selector, view)
events += view.tick(t)                             # 영상이 0.5초 넘게 끊기면 바깥 화면으로 돌아온다
# 턱 한 번 -> ("command", t, Command), 턱 두 번 -> ("switch", t, 이전 화면, 이후 화면, 이유)
```

## 폴더

```
src/eegxr/        툴킷
tests/            시험(pytest)
scripts/          공개 데이터 받기, 평가, 재생 실험, 시뮬레이션
docs/             기술 설명, 결과, 결과보고서, 패킷 형식, 활동 기록
config/           시험용 LSL 설정(이 PC 안에서만 찾기)
```

## 지금 상태와 다음 단계

| 항목 | 상태 |
|---|---|
| 수집·정리·LSL·판별 소프트웨어 | 완료, 시험 통과 |
| 사람 선택 기술(추적 끊김, 판별 고정, 턱 확정, 상호 선택, 자극량 상한) | 구현. 추적 끊김은 실제 뇌파 재생으로 확인(가림은 장면 대본). 판별 고정과 턱 확정은 합성 근전도를 넣은 재생으로 동작을 확인. 상호 선택과 자극량 상한은 규칙 시뮬레이션으로 확인 |
| 실제 공개 뇌파로 판별기 평가 | 완료 (자극 3종 판별, 2초 창 85.3%) |
| 몸동작 입력(고개 끄덕임·가로젓기) | 구현. 실제 이어폰 기록 30명 가운데 10명으로 값을 정하고 다른 20명으로 평가. 공개된 실제 에어팟 기록(한 사람, 받은 12회분 가운데 11회)으로 확인 |
| 화면 전환(VR·AR·FPV): 턱 두 번, 고개 기울이기, 표시자 응시, 눈 감기 | 구현. 실제 뇌파와 실제 머리 움직임 기록을 재생해 확인(턱 두 번의 턱은 합성 근전도). 헤드셋·드론 연결은 다음 단계 |
| ADS1299 + ESP32-S3 보드·펌웨어 | 다음 단계 (패킷 규격과 에뮬레이터는 준비됨) |
| Unity·Quest 화면 표시자와 2인 데모 | 다음 단계 |
| 다른 오픈소스 개선 제안 | 제안 글 2건 정리(에어팟 동작 기록 앱의 센서 시각 열, BrainFlow 새 보드 문의) → [CONTRIBUTIONS.md](CONTRIBUTIONS.md) |

## 안전

- 깜빡이는 시각 자극은 광과민성 발작을 일으킬 수 있다. 사용 전에 광과민성 여부를 확인하고, 발표·시연 장소에서는 자극 화면을 띄우지 않는다.
- 자작 뇌파 보드는 배터리로만 구동하고, 전극 모사 부하 시험과 전기 안전 점검을 통과한 뒤에만 사람이 착용한다.
- 화면 전환 기능은 실제 드론으로 시험하지 않았다. 국내에서 드론을 맨눈으로 볼 수 없는 범위에서 날리려면 특별비행승인이 필요하다(항공안전법 제129조 제5항). 비행 전에 최신 기준을 확인한다.

## 기록과 협업

- 결과보고서: [docs/final-report.md](docs/final-report.md)
- 활동 기록: [docs/activity-log.md](docs/activity-log.md) · 개발 보조 AI 사용과 검증: [AI_USAGE.md](AI_USAGE.md)
- 사용한 오픈소스·데이터와 라이선스: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)
- 변경은 기능 단위로 나누어 올리고, GitHub Actions가 시험을 자동으로 돌린다. 개발 보조 AI가 만든 변경은 커밋에 표시한다.

## 특허와 라이선스

- 사람 선택 방법과 화면 전환 방법은 특허 출원을 준비 중이다(2026-11-27 기준, 아직 출원 전).
- 코드는 MIT. 공개 데이터(Kalunga2016, EarSet, headtrack-desktop 기록, AVTrack360은 CC-BY-4.0, PhysioNet 뇌파는 ODC-By 1.0, Ladouce 2022는 CC BY-NC-SA 4.0)는 이 저장소에 넣지 않는다. Ladouce 2022는 비상업 조건이라 평가에만 썼다.

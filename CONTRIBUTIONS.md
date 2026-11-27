# 외부 오픈소스 기여 기록

다른 오픈소스에 낸(또는 낼) Issue·PR을 모은다. 병합 여부와 관계없이 기록한다.

| 대상 | 내용 | 상태 | 링크 |
|---|---|---|---|
| BrainFlow (MIT) | ADS1299 + ESP32-S3 무선 보드 지원 추가(보드 클래스, CI용 에뮬레이터, 문서) | 준비 중: 보드가 나온 뒤 실측 데이터로 확인하고 제출 | - |
| BrainFlow (MIT) | 입문 이슈 #619 채널 재참조 기능 | 검토 중 | https://github.com/brainflow-dev/brainflow/issues/619 |
| LSL4Unity (MIT) | Android·Quest 빌드 문제(#50, #61, #70) 재현과 수정 또는 빌드 안내 문서 | 준비 중: Quest 빌드 단계에서 재현 | https://github.com/labstreaminglayer/LSL4Unity/issues |

우리 저장소의 사람 선택 모듈(`tracking`, `selector`, `confirm`)은 특정 보드에 묶이지 않게 만들었다.
BrainFlow로 받은 뇌파에도 그대로 붙일 수 있어, 보드 지원 PR과 함께 예제로 낼 수 있다.

## 왜 아직 내지 않았나

실제 보드와 Quest 빌드로 재현하지 않은 상태에서 PR을 내면 메인테이너가 검증할 수 없다.
이 저장소의 보드 에뮬레이터(`src/eegxr/emulator.py`)와 패킷 형식(`docs/packet-format.md`)은
BrainFlow의 "새 보드 추가" 절차에서 요구하는 CI용 에뮬레이터의 바탕으로 쓸 수 있게 만들었다.

## BrainFlow 제안 이슈 초안

> **Title:** Proposal: support for a DIY ADS1299 + ESP32-S3 board streaming over UDP
>
> We are building a low-cost 8/16-channel EEG board (TI ADS1299 + ESP32-S3) that streams raw
> 24-bit samples over Wi-Fi UDP (packet format: 26-byte header with device/boot id and sample
> counter, then 27 bytes per chip per sample). We already have a Python emulator and a receiver
> that detects lost/duplicated/reordered packets. Before opening a PR we would like to ask whether a
> new board id for this device would be welcome, and whether reusing the existing emulator pattern
> for CI is the preferred way.

## 진행 방식

1. Issue로 메인테이너와 방향을 먼저 맞춘다.
2. 작은 단위 PR을 내고, 리뷰 의견 반영까지 이 표에 기록한다.

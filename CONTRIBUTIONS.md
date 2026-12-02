# 다른 오픈소스 개선 제안

eegxr를 만들며 쓰고 살펴본 공개 프로젝트의 개선 제안을 정리했다.
올린 뒤에는 병합 여부와 관계없이 이 표에 기록한다.

| 대상 | 내용 | 상태 | 링크 |
|---|---|---|---|
| AirPodsPro-Motion-Sampler (MIT) | CSV에 센서 시각(`CMDeviceMotion.timestamp`) 열을 더하자는 제안 | 이슈 글 정리(아래). 근거는 두 시각을 함께 저장한 공개 실제 에어팟 기록(headtrack-desktop, 에어팟 맥스 2, 12회 88분)에서 찾은 표본 누락(평균 4.7%)과 끊김(1분에 약 14번). 올리는 것은 계정 주인이 한다 | https://github.com/tukuyo/AirPodsPro-Motion-Sampler |
| BrainFlow (MIT) | ADS1299 + ESP32-S3 무선 보드 지원(보드 클래스, CI용 에뮬레이터, 문서) | 새 보드를 받아 줄지 묻는 이슈 글 정리(아래). PR은 보드 실측 데이터와 함께 낸다 | - |
| LSL4Unity (MIT) | Android·Quest 빌드 문제(#50, #61, #70) 재현과 빌드 안내 문서 | 대상 이슈 조사. Quest 빌드 단계에서 재현한다 | https://github.com/labstreaminglayer/LSL4Unity/issues |
| LibrePods (GPL-3.0) | Linux 쪽 머리 동작 기능에 우리 인식 규칙을 보태는 방안 | 조사(GPL-3.0이라 코드를 가져오지 않음) | https://github.com/librepods-org/librepods |

우리 저장소의 사람 선택 모듈(`tracking`, `selector`, `confirm`)은 특정 보드에 묶이지 않게 만들어, BrainFlow로 받은 뇌파에도 붙일 수 있다.

## 올리는 순서

1. 기기가 없어도 되는 에어팟 동작 기록 앱 제안을 먼저 올린다. 근거 숫자는 `scripts/run_airpods_real.py`로 다시 만들 수 있다.
2. 보드나 헤드셋이 있어야 하는 BrainFlow 새 보드 지원과 LSL4Unity는 실제 보드와 Quest 빌드로 재현한 뒤 올려, 메인테이너가 검증할 수 있게 한다.

이 저장소의 보드 에뮬레이터(`src/eegxr/emulator.py`)와 패킷 형식(`docs/packet-format.md`)은
BrainFlow의 "새 보드 추가" 절차에서 선택 사항으로 권하는 CI용 에뮬레이터의 바탕으로 쓸 수 있게 만들었다.
BrainFlow에 넣을 때는 보드 클래스를 먼저 만들고 그쪽 에뮬레이터 형식에 맞춰 옮긴다.

## BrainFlow 제안 이슈 초안

> **Title:** Proposal: support for a planned DIY ADS1299 + ESP32-S3 board streaming over UDP
>
> We plan to build a low-cost 8/16-channel EEG board (TI ADS1299 + ESP32-S3) that will stream raw
> 24-bit samples over Wi-Fi UDP (packet format: 26-byte header with device/boot id and sample
> counter, then 27 bytes per chip per sample). The board is not built yet: so far we have written
> the packet format, a Python emulator that sends the same packets, and a receiver
> that detects lost/duplicated/reordered packets. Before opening a PR we would like to ask whether a
> new board id for this device would be welcome, and whether reusing the existing emulator pattern
> for CI is the preferred way.

## AirPodsPro-Motion-Sampler 제안 이슈 초안

> **Title:** Suggestion: also export `CMDeviceMotion.timestamp` in the CSV
>
> Thanks for this sampler. The CSV `Timestamp` column is `Date().timeIntervalSince1970` taken when each
> row is written (`CSVWriter.write`), so the spacing between rows follows the callback timing rather
> than the sensor clock.
>
> How much this matters can be seen in a public set of real AirPods Max 2 recordings that stores both
> times (headtrack-desktop, 12 sessions, 88 min, CC BY 4.0): samples arrive in bursts (arrival spacing
> is 0 ms at the 5th percentile and 59 ms at the 95th, while the sensor spacing is 20 ms), arrival lags
> the sensor time by 11 to 79 ms (5th to 95th percentile), on average 4.7% of samples are missing, and
> the stream stalls for more than 0.1 s about 14 times a minute (up to 0.86 s). With only the write time, bursts and dropped samples cannot be told apart,
> and integrating the rotation rate over the exported file gives wrong angles.
>
> Would you accept a PR that adds a `SensorTimestamp` column (`motion.timestamp`) at the end, keeping
> the existing columns unchanged for compatibility? This is separate from the write-time `Timestamp`
> column added in #6, which would stay as it is. I do not have a device to test the change on, so
> I can only offer the patch for review.
>
> Context: we read this CSV format in an open-source head-gesture detector (nod / shake).

에어팟이 없어도 낼 수 있는 제안이다. 근거 숫자는 `scripts/run_airpods_real.py`로 다시 만들 수 있다.
다른 사람의 저장소에 글을 올리는 일이라, 계정 주인이 직접 올리거나 올려도 된다고 한 뒤에 올린다.

## 진행 방식

1. Issue로 메인테이너와 방향을 먼저 맞춘다.
2. 작은 단위 PR을 내고, 리뷰 의견 반영까지 이 표에 기록한다.

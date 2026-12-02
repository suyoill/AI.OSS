# 사용한 오픈소스와 데이터

이 저장소는 아래 패키지를 **의존성으로 설치해서** 쓴다. 코드를 복사해 넣지 않았다.

| 이름 | 쓰는 곳 | 라이선스 |
|---|---|---|
| NumPy | 배열 계산 전반 | BSD-3-Clause |
| SciPy | 필터(체비셰프·버터워스), 신호 처리 | BSD-3-Clause |
| Matplotlib | 결과 그림 | Matplotlib License(PSF 기반) |
| MNE-Python | 공개 뇌파 파일(.fif, EDF, EEGLAB .set) 읽기와 자극 이벤트 추출 | BSD-3-Clause |
| pylsl / liblsl | Lab Streaming Layer 내보내기(선택) | MIT |
| pytest | 시험 | MIT |

라이선스 확인 방법: 각 프로젝트 저장소의 LICENSE 파일을 직접 열어 확인했다(2026-11-27).
자동 시험과 패키지 빌드에 쓰는 주변 도구(actions/checkout, actions/setup-python, setuptools)는 MIT다(2026-12-03에 각 저장소의 LICENSE 파일로 확인). 코드에서 불러 쓰지는 않는다.
GPL 계열 코드(예: MetaBCI)는 참고만 하고 섞지 않는다.

## 참고한 오픈소스 (코드를 가져오지 않음)

| 이름 | 무엇을 참고했나 | 라이선스 |
|---|---|---|
| AirPodsPro-Motion-Sampler | 에어팟 동작을 기록하는 CSV의 열 이름과 순서(`motion.read_airpods_csv`가 이 형식을 읽는다) | MIT |
| LibrePods | 에어팟 머리 추적 패킷에 대한 문서(이 저장소의 코드에는 쓰지 않음) | GPL-3.0 |
| headtrack-desktop | 에어팟 동작 기록 CSV의 열 이름(`motion.read_airpods_csv`가 이 형식도 읽는다) | 코드 MIT |

고개 동작 인식(`motion.py`)은 다른 저장소의 코드를 보기 전에 직접 만들었다.

## 알고리즘 출처

논문을 보고 직접 구현했다.

- CCA: Lin, Z., Zhang, C., Wu, W., Gao, X. (2006). Frequency recognition based on canonical correlation analysis for SSVEP-based BCIs. IEEE Trans. Biomed. Eng. 53(12), 2610-2614.
- FBCCA: Chen, X., Wang, Y., Gao, S., Jung, T.-P., Gao, X. (2015). Filter bank canonical correlation analysis for implementing a high-speed SSVEP-based brain-computer interface. J. Neural Eng. 12(4), 046008.
- ITR: Wolpaw, J. R. et al. (2002). Brain-computer interfaces for communication and control. Clin. Neurophysiol. 113(6), 767-791.
- 리만 거리로 판별(MDM): Barachant, A., Bonnet, S., Congedo, M., Jutten, C. (2012). Multiclass brain-computer interface classification by Riemannian geometry. IEEE Trans. Biomed. Eng. 59(4), 920-928. SSVEP에 쓰는 방법은 아래 Kalunga 등(2016)을 따랐다.
- 리만 평균: Moakher, M. (2005). A differential geometric approach to the geometric mean of symmetric positive-definite matrices. SIAM J. Matrix Anal. Appl. 26(3), 735-747.

## 공개 데이터

- Kalunga2016 SSVEP 데이터셋: Kalunga, E. K., Chevallier, S., Barthélemy, Q., et al. (2016). Online SSVEP-based BCI using Riemannian geometry. Neurocomputing 191, 55-68. https://doi.org/10.1016/j.neucom.2016.01.007
  - 데이터: https://zenodo.org/records/2392979 (CC-BY-4.0)
  - 데이터 파일은 이 저장소에 넣지 않는다. `scripts/download_kalunga2016.py`로 각자 받는다.
  - `docs/results`의 kalunga·person 그림과 표는 이 데이터로 계산한 결과이며, 그림마다 출처를 적었다.
  - 이 데이터의 파일은 진폭 단위가 맞지 않아(수 mV로 읽힘) 크기는 상대값으로만 썼다.
- 변조 깊이를 낮춘 자극과 빠른 깜빡임의 SSVEP 데이터: Ladouce, S., Darmet, L., Torre Tresols, J. J., Velut, S., Ferraro, G., Dehais, F. (2022). Improving user experience of SSVEP BCI through low amplitude depth and high frequency stimuli design. Scientific Reports 12, 8865. https://doi.org/10.1038/s41598-022-12733-0
  - 데이터: https://doi.org/10.5281/zenodo.5907009 (**CC BY-NC-SA 4.0, 비상업**). 변조 깊이 실험(4명)과 주파수 실험(12명)에서 뒤통수 쪽 8채널만 썼다.
  - 비상업 조건이므로 판별기를 평가하는 데에만 썼다. 데이터 파일과 그것을 가공한 신호는 이 저장소에 넣지 않는다. 상업적인 용도로는 쓸 수 없다.
  - `scripts/download_ladouce2022.py`로 각자 받고, 공개된 검사합(md5)으로 확인한다.
  - `docs/results`의 stimulus 그림과 표는 이 데이터로 계산한 판별 정확도이며, 그림에 출처를 적었다.
- EarSet 데이터셋: Montanari, A., Ferlini, A., Balaji, A. N., Mascolo, C., Kawsar, F. (2023). EarSet: A Multi-Modal Dataset for Studying the Impact of Head and Facial Movements on In-Ear PPG Signals. Scientific Data 10, 850.
  - 데이터: https://doi.org/10.5281/zenodo.8142332 (CC-BY-4.0). 귀 안 관성 센서 기록만 썼다.
  - 데이터 파일은 이 저장소에 넣지 않는다. `scripts/download_earset.py`로 각자 받는다.
  - `docs/results`의 gesture·nod_confirm 그림과 표는 이 데이터로 계산한 결과이며, 그림마다 출처를 적었다.
- headtrack-desktop의 기록: Tarigan, J. T., Nababan, A. M., Zendrato, N. (2026). Consumer head trackers for desktop spatial audio: recorder, analysis and data. https://github.com/jttarigan/headtrack-desktop
  - `runs/`의 기록은 CC BY 4.0. 에어팟 맥스 2의 동작 기록(airpods.csv)과 지시 구간 시각(events.csv)만 썼다.
  - 데이터 파일은 이 저장소에 넣지 않는다. `scripts/download_headtrack.py`로 각자 받는다(커밋 198e6b8 고정).
  - `docs/results`의 airpods 그림과 표는 이 데이터로 계산한 결과이며, 그림에 출처를 적었다. `airpods_steps.csv`의 지시 문구(text 열)는 이 기록의 것을 그대로 옮겼다.
- EEG Motor Movement/Imagery Dataset (PhysioNet): Schalk, G., McFarland, D. J., Hinterberger, T., Birbaumer, N., Wolpaw, J. R. (2004). BCI2000: A General-Purpose Brain-Computer Interface (BCI) System. IEEE Trans. Biomed. Eng. 51(6), 1034-1043. Goldberger, A. L. et al. (2000). PhysioBank, PhysioToolkit, and PhysioNet. Circulation 101(23), e215-e220.
  - 데이터: https://doi.org/10.13026/C28G6P (Open Data Commons Attribution License v1.0). 109명의 눈 뜬 기록(R01)과 눈 감은 기록(R02)에서 후두부 8채널만 썼다.
  - 데이터 파일은 이 저장소에 넣지 않는다. `scripts/download_eegbci.py`로 각자 받고, 공개된 SHA-256 값으로 확인한다.
  - `docs/results`의 mode_eyes 그림과 표는 이 데이터로 계산한 결과이며, 그림에 출처를 적었다.
- AVTrack360: Fremerey, S., Singla, A., Meseberg, K., Raake, A. (2018). AVTrack360: An open dataset and software recording people's head rotations watching 360° videos on an HMD. ACM Multimedia Systems Conference (MMSys '18).
  - 데이터: https://doi.org/10.5281/zenodo.1220403 (CC BY 4.0). 48명이 HTC Vive로 360도 영상을 보는 동안의 머리 회전 기록(JSON)만 썼다.
  - 같은 저장소의 기록·평가 프로그램(GPL-3.0)과 재생 프로그램은 받지도 쓰지도 않았다.
  - 데이터 파일은 이 저장소에 넣지 않는다. `scripts/download_avtrack360.py`로 각자 받는다(커밋 b0585d6 고정).
  - `docs/results/mode_head_summary.json`의 VR 시청 결과는 이 데이터로 계산한 것이다.

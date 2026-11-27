# 사용한 오픈소스와 데이터

이 저장소는 아래 패키지를 **의존성으로 설치해서** 쓴다. 코드를 복사해 넣지 않았다.

| 이름 | 쓰는 곳 | 라이선스 |
|---|---|---|
| NumPy | 배열 계산 전반 | BSD-3-Clause |
| SciPy | 필터(체비셰프·버터워스), 신호 처리 | BSD-3-Clause |
| Matplotlib | 결과 그림 | Matplotlib License(PSF 기반) |
| MNE-Python | 공개 데이터(.fif) 읽기 | BSD-3-Clause |
| pylsl / liblsl | Lab Streaming Layer 내보내기(선택) | MIT |
| pytest | 시험 | MIT |

라이선스 확인 방법: 각 프로젝트 저장소의 LICENSE 파일을 직접 열어 확인했다(2026-11-27).
GPL 계열 코드(예: MetaBCI)는 참고만 하고 섞지 않는다.

## 알고리즘 출처

논문을 보고 직접 구현했다.

- CCA: Lin, Z., Zhang, C., Wu, W., Gao, X. (2006). Frequency recognition based on canonical correlation analysis for SSVEP-based BCIs. IEEE Trans. Biomed. Eng. 53(12), 2610-2614.
- FBCCA: Chen, X., Wang, Y., Gao, S., Jung, T.-P., Gao, X. (2015). Filter bank canonical correlation analysis for implementing a high-speed SSVEP-based brain-computer interface. J. Neural Eng. 12(4), 046008.
- ITR: Wolpaw, J. R. et al. (2002). Brain-computer interfaces for communication and control. Clin. Neurophysiol. 113(6), 767-791.

## 공개 데이터

- Kalunga2016 SSVEP 데이터셋: Kalunga, E. K., Chevallier, S., Barthélemy, Q., et al. (2016). Online SSVEP-based BCI using Riemannian geometry. Neurocomputing 191, 55-68. https://doi.org/10.1016/j.neucom.2016.01.007
  - 데이터: https://zenodo.org/records/2392979 (CC-BY-4.0)
  - 데이터 파일은 이 저장소에 넣지 않는다. `scripts/download_kalunga2016.py`로 각자 받는다.
  - `docs/results`의 kalunga·person 그림과 표는 이 데이터로 계산한 결과이며, 그림마다 출처를 적었다.
  - 이 데이터의 파일은 진폭 단위가 맞지 않아(수 mV로 읽힘) 크기는 상대값으로만 썼다.

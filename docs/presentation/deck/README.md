# 발표 덱 원본

Claude Slides 덱 "AI·OSS 동아리 최종발표: eegxr"의 원본 파일이다. 본 발표 11장과 질의응답용 부록 9장.

- `deck.json`: 슬라이드 순서와 글꼴
- `deck.css`: 공통 스타일
- `slides/*.html`: 슬라이드 한 장씩. 맨 아래 `<aside>`가 발표 대본이다
- `assets/`: 슬라이드에 넣은 그림. 그래프와 설명 그림은 [`scripts/make_deck_figures.py`](../../../scripts/make_deck_figures.py)가 저장된 결과에서 만든다. `concept_*.jpg` 두 장은 만들려는 헤드셋의 구상 이미지다(실물 사진이 아니다)
- `assets/blobs.json`: 게시된 덱에서 각 그림을 불러오는 주소. 슬라이드의 `<img src="/_blob/...">`가 이 주소다. 그림을 다시 올리면 주소가 바뀐다

발표에는 덱에서 내려받은 PPTX·PDF를 쓴다. 대본과 예상 질문은 [../script.md](../script.md)에 있다.

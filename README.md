# Zero to 머신러닝 딥러닝 Master

**📘 [무료 교재(위키독스)](https://wikidocs.net/book/21464) · 🏠 [mldict.net](https://mldict.net) · ✍️ [티스토리(AI 따라잡기 노트)](https://mldict.tistory.com)**

> 수학 기초부터 딥러닝·LLM까지 **무료 교재 5권 164절**. 이 저장소에는 코드가 있는 **157개 절**의 실습 코드 **963블록**이 `.py` 스크립트와 `.ipynb` 노트북으로 정리되어 있고, 그중 **105개 절**은 CPU 환경에서 그대로 실행되는 것을 검증했습니다.
>
> 🎮 브라우저에서 바로 해 보는 체험: [mldict.net](https://mldict.net) — 학습률 슬라이더로 경사하강법 움직여 보기 · MNIST 손글씨 숫자 그려서 인식하기
>
> ✍️ 지은이: **otololism** (GitHub 계정: [otoloism](https://github.com/otoloism))

이 책은 WikiDocs와 연동된 GitHub 리포지토리입니다.

## Medium 시리즈 코드

책 **[Zero to 머신러닝 딥러닝 Master](https://wikidocs.net/book/21464)** 를 Medium 시리즈로 연재하며, 각 글의 실습 코드를 [`medium-series/`](medium-series/) 폴더에 정리합니다. 폴더마다 실행 스크립트(`.py`), 실행 결과가 담긴 노트북(`.ipynb`), `requirements.txt`, 설명 `README.md` 가 있습니다.

| # | 주제 | 코드 | Medium 글 | 책 원문 |
|---|---|---|---|---|
| 03 | 벡터 — 덧셈·Norm·내적·코사인 유사도 | [03-vectors](medium-series/03-vectors/) | [읽기](https://medium.com/p/9a7f826c3b2e) | [00-01](https://wikidocs.net/439839) |
| 04 | 행렬 — shape·행렬 곱셈·역행렬 | [04-matrices](medium-series/04-matrices/) | [Medium](https://medium.com/p/00aed694cc8d) | [00-02](https://wikidocs.net/439843) |
| 05 | 최소제곱법과 정규방정식 | [05-least-squares](medium-series/05-least-squares/) | [Medium](https://medium.com/p/933746f6a6a1) | [00-03](https://wikidocs.net/439841) |
| 06 · 1부 | 미분 — 수치미분·연쇄법칙·그래디언트 | [06-1-derivatives](medium-series/06-1-derivatives/) | [Medium](https://medium.com/p/3bc2cc884b93) | [00-04](https://wikidocs.net/439840) |
| 06 · 2부 | 경사하강법 — 학습률·선형회귀·자동미분 | [06-2-gradient-descent](medium-series/06-2-gradient-descent/) | [Medium](https://medium.com/p/746d28a12bdb) | [00-04](https://wikidocs.net/439840) |
| 07 · 1부 | 확률·조건부 확률·베이즈 정리 | [07-1-probability-bayes](medium-series/07-1-probability-bayes/) | [Medium](https://medium.com/p/4196de21816c) | [00-05](https://wikidocs.net/439838) |
| 07 · 2부 | 정규분포·소프트맥스·교차 엔트로피 | [07-2-normal-softmax-ce](medium-series/07-2-normal-softmax-ce/) | [Medium](https://medium.com/p/2e1e9ef32623) | [00-05](https://wikidocs.net/439838) |
| 08 · 1부 | 고유값·SVD·PCA | [08-1-eigen-svd-pca](medium-series/08-1-eigen-svd-pca/) | [Medium](https://medium.com/p/1e6b3f6a68d6) | [00-06](https://wikidocs.net/439842) |
| 08 · 2부 | SVD 추천 시스템·미니 신경망(XOR) | [08-2-svd-recsys-mini-nn](medium-series/08-2-svd-recsys-mini-nn/) | [Medium](https://medium.com/p/48039fdf6432) | [00-06](https://wikidocs.net/439842) |
| 10 | 왜 수학인가 — 환경 확인·20줄 맛보기 | [10-why-math](medium-series/10-why-math/) | [Medium](https://medium.com/p/ce75db4be2c0) | [01-01](https://wikidocs.net/439746) |
| 12 | 벡터 완전기초 — 노름·내적·코사인 유사도 | [12-vector-basics](medium-series/12-vector-basics/) | [Medium](https://medium.com/p/8b191394a4e5) | [01-03](https://wikidocs.net/439747) |
| 13 | 행렬의 두 얼굴 — 표와 변환, AB ≠ BA | [13-matrix-basics](medium-series/13-matrix-basics/) | [Medium](https://medium.com/p/65cc9a4d38e4) | [01-04](https://wikidocs.net/439753) |
| 14 | 내적·외적·유사도 행렬·어텐션 | [14-dot-cross-outer-similarity](medium-series/14-dot-cross-outer-similarity/) | [Medium](https://medium.com/p/18f28040516a) | [01-05](https://wikidocs.net/439750) |
| 15 | 텐서 — shape·reshape·PyTorch 자동미분 | [15-tensors](medium-series/15-tensors/) | [Medium](https://medium.com/p/baea13461077) | [01-05-01](https://wikidocs.net/439758) |
| 16 | 연립방정식·행렬식·역행렬 개요 | [16-linear-systems-det-inverse](medium-series/16-linear-systems-det-inverse/) | [Medium](https://medium.com/p/e4bcb9095a23) | [01-06](https://wikidocs.net/439752) |
| 17 | 연립방정식 풀이법 (SymPy) | [17-solving-systems](medium-series/17-solving-systems/) | [Medium](https://medium.com/p/4286d41c05eb) | [01-06-01](https://wikidocs.net/439759) |
| 18 | 행렬식(Determinant) | [18-determinant](medium-series/18-determinant/) | [Medium](https://medium.com/p/7baa1d55a977) | [01-06-02](https://wikidocs.net/439761) |
| 19 | 역행렬 — 가우스-조던·수반행렬·성질 | [19-inverse-matrix](medium-series/19-inverse-matrix/) | [Medium](https://medium.com/p/2be20cc74b45) | [01-06-03](https://wikidocs.net/439760) |
| 20 | 고유값·고유벡터·대각화·SVD | [20-eigen-diagonalization-svd](medium-series/20-eigen-diagonalization-svd/) | [Medium](https://medium.com/p/0a0c4a3eb6b7) | [01-07](https://wikidocs.net/439755) |
| 21 | 함수와 합성함수 — 층 쌓기·활성화 함수·연쇄법칙·기울기 소실 | [21-functions-composition](medium-series/21-functions-composition/) | [Medium](https://medium.com/p/3fe59908fc90) | [01-08](https://wikidocs.net/439745) |
| 22 | 미분 기초 — 순간 기울기·거듭제곱 규칙·골짜기 내려가기 | [22-derivative-basics](medium-series/22-derivative-basics/) | [Medium](https://medium.com/p/6dc119c4c961) | [01-09](https://wikidocs.net/439748) |
| 23 · 1부 | 편미분·그래디언트 — 경사하강법·옵티마이저 클래스 | [23-1-partial-derivative-gradient](medium-series/23-1-partial-derivative-gradient/) | [Medium](https://medium.com/p/62c7571f171a) | [01-10](https://wikidocs.net/439754) |
| 23 · 2부 | 학습률 비교·지역 최솟값·수치 그래디언트 | [23-2-learning-rate-local-minima](medium-series/23-2-learning-rate-local-minima/) | [Medium](https://medium.com/p/c1910d65c827) | [01-10](https://wikidocs.net/439754) |
| 24 · 1부 | 적분 — 시그마 for 문·SymPy 원시함수·검산 | [24-1-integral-riemann-ftc](medium-series/24-1-integral-riemann-ftc/) | [Medium](https://medium.com/p/9e299f2bd68e) | [01-11](https://wikidocs.net/439757) |
| 24 · 2부 | 적분 — 리만 합·사다리꼴·확률·기댓값·몬테카를로 | [24-2-integral-probability-expectation](medium-series/24-2-integral-probability-expectation/) | TODO: 게시 후 URL | [01-11](https://wikidocs.net/439757) |
| 25 · 1부 | 확률과 통계 — 평균·분산(ddof)·공분산·왜도·소프트맥스 | [25-1-descriptive-statistics](medium-series/25-1-descriptive-statistics/) | TODO: 게시 후 URL | [01-12](https://wikidocs.net/439756) |
| 25 · 2부 | 정규분포·MLE·t-검정·신뢰구간·데이터 진단 | [25-2-normal-bayes-mle-testing](medium-series/25-2-normal-bayes-mle-testing/) | TODO: 게시 후 URL | [01-12](https://wikidocs.net/439756) |
| 26 · 1부 | ML 수학 총정리 — NumPy 미니 신경망으로 XOR 풀기(순전파·손실·역전파·업데이트) | [26-1-xor-mini-neural-net](medium-series/26-1-xor-mini-neural-net/) | TODO: 게시 후 URL | [01-13](https://wikidocs.net/439749) |
| 26 · 2부 | NumPy 60줄 → PyTorch 15줄 (nn.Sequential·CrossEntropyLoss·backward) | [26-2-numpy-to-pytorch](medium-series/26-2-numpy-to-pytorch/) | TODO: 게시 후 URL | [01-13](https://wikidocs.net/439749) |
| 29 | 파이썬 자료형 — 변수는 이름표, int·list·dict·형변환 | [29-data-types](medium-series/29-data-types/) | TODO: 게시 후 URL | [02-02](https://wikidocs.net/439738) |
| 30 | 파이썬 흐름 제어 — if·while·for·컴프리헨션 | [30-control-flow](medium-series/30-control-flow/) | TODO: 게시 후 URL | [02-03](https://wikidocs.net/439740) |
| 31 | 파이썬 함수와 메모리 — 스코프·참조·클로저 | [31-functions-memory](medium-series/31-functions-memory/) | TODO: 게시 후 URL | [02-04](https://wikidocs.net/439736) |

- 📘 책 (WikiDocs): https://wikidocs.net/book/21464
- 🏠 홈페이지: https://mldict.net
- ✍️ 기술 블로그: https://wikidocs.net/blog/@mldict/


## 📘 책 단원별 소스코드 (`book/`)

책 **[Zero to 머신러닝 딥러닝 Master](https://wikidocs.net/book/21464)** 원고의 코드 블록을 단원(절)별로 추출해 [`book/`](book/) 폴더에 정리했습니다. 코드가 있는 절 157개마다 실행 스크립트(`.py`), 블록당 셀 1개인 노트북(`.ipynb`), 설명 `README.md` 가 있고, 공통 패키지는 [`book/requirements.txt`](book/requirements.txt) 에 있습니다. CPU 검증 결과 105개 절이 그대로 실행되며, 나머지는 외부 데이터·API 키·앞 절 코드가 필요한 경우로 각 README 에 이유를 적었습니다.

| 권 | 제목 | 코드가 있는 절 | 코드 블록 |
|---|---|---|---|
| 00 | [비전공자 처음부터 — 수포자 훑어보기](book/00-math-overview-for-beginners/) | 6 | 31 |
| 01 | [수포자들을 위한 머신러닝 수학 완전기초와 파이썬 맛보기](book/01-ml-math-basics-python/) | 17 | 176 |
| 02 | [🐍 헬로 파이썬 — 파이썬의 탄생부터 NumPy · Pandas · Plotly까지](book/02-hello-python/) | 9 | 140 |
| 03 | [초기(전통적) 머신러닝으로 기초 다지기](book/03-classic-ml/) | 62 | 353 |
| 04 | [신경망과 딥러닝 이론](book/04-neural-networks-deep-learning/) | 63 | 263 |

빠른 시작: `pip install -r book/requirements.txt` 후 원하는 절 폴더에서 `python <파일>.py` — 자세한 내용은 [`book/README.md`](book/README.md).

## 사용 방법

1. `TOC.md` 파일에서 목차 구조를 정의하세요.
2. `pages/` 디렉토리에 마크다운 파일을 추가하세요.
3. 변경사항을 push하면 WikiDocs에 자동으로 반영됩니다.

## 페이지 정렬 규칙 (중요!)

WikiDocs는 페이지를 **제목 알파벳순**으로 자동 정렬합니다.
원하는 순서를 유지하려면 제목에 **번호를 붙이세요**:

```markdown
# TOC.md 예시
* [01. 시작하기](pages/01-getting-started.md)
  * [01-1. 설치](pages/01-1-install.md)
  * [01-2. 환경설정](pages/01-2-config.md)
* [02. 기본 문법](pages/02-basics.md)
* [03. 심화 학습](pages/03-advanced.md)
```

## 이미지 사용

이미지는 `assets/` 디렉토리에 저장하고 상대 경로로 참조하세요:

```markdown
![이미지 설명](./assets/example.png)
```

## 🔁 재현하기 / 실행 방법

```bash
git clone https://github.com/otoloism/Zero_to_ML_Master.git
cd Zero_to_ML_Master
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # CPU 버전 PyTorch
pip install -r book/requirements.txt
cd book/03-classic-ml/03-02-parameter-learning/03-02-04-numpy-pytorch-autograd
python 03_02_04_numpy_pytorch_autograd.py
```

- 검증 환경은 Python 3.12 · CPU입니다. 자세한 패키지 버전과 절별 검증 상태는 [`book/README.md`](book/README.md) 에 있습니다.
- 각 절 폴더의 `.ipynb` 는 Jupyter · VS Code에서 열 수 있고, Google Colab에서는 **파일 → 노트 업로드** 로 올릴 수 있습니다. [`medium-series/`](medium-series/) 의 각 폴더 README에는 **Open in Colab** 버튼이 있습니다.
- 일부 절은 외부 데이터 파일(Kaggle 등), API 키, 특수 패키지가 필요하며 해당 절 README에 이유가 적혀 있습니다. 저장소에는 별도 데이터셋 파일을 두지 않았습니다.

## 🤝 기여 가이드 (Contributing)

1. 오타·코드 오류·질문은 [Issues](https://github.com/otoloism/Zero_to_ML_Master/issues) 에 책 절 번호(예: 03-02-04)와 함께 남겨 주세요.
2. 코드 수정은 해당 절의 `.py` 와 `.ipynb` 를 함께 고치고, 책 원문 코드와의 대응을 유지한 채 Pull Request로 보내 주세요.
3. 수정 후 해당 절의 `.py` 를 실행해 보고, 결과를 PR 설명에 적어 주시면 검토가 빨라집니다.

## 📄 라이선스

- 코드 예제: [MIT License](LICENSE)
- 교재 본문(설명·수식·시각화): [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) — [mldict.net](https://mldict.net) 라이선스 안내와 같습니다.

인용 정보는 [`CITATION.cff`](CITATION.cff) 를 참고해 주세요.

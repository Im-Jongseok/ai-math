---
title: "ai-math"
mission: "A2-1"
language: "ko"
---

<h1 align="center">AI Math</h1>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.8+-3776AB?style=flat-square&amp;logo=python&amp;logoColor=white" alt="Python 3.8 이상">
  <img src="https://img.shields.io/badge/NumPy-013243?style=flat-square&amp;logo=numpy&amp;logoColor=white" alt="NumPy">
  <img src="https://img.shields.io/badge/Matplotlib-11557C?style=flat-square" alt="Matplotlib">
</p>

AI가 어떻게 학습하는지 수학으로 이해하기. NumPy로 수학 연산을 구현하고 Matplotlib으로 시각화한다.

## 실행

저장소 루트에서 실행한다.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/linear_algebra.py
python src/calculus.py
python src/optimizer.py
```

면적비·고유값·SVD 복원 오차를 출력하고, 변환과 이미지 복원 그래프를 `outputs/`에 저장한다.

미적분 모듈은 수치 미분 오차를 출력하고, 등고선과 그래디언트를 `outputs/gradient_contours.png`에 저장한다.

최적화 모듈은 GD·Momentum의 원점 거리를 출력하고, 경로 비교와 학습률별 수렴·발산 그래프를 `outputs/`에 저장한다.

초기점 `(5, 5)`, 100회 갱신, Momentum `β=0.9`에서의 최종 원점 거리다. 함수별로 두 방법에 같은 학습률을 적용한다.

| 함수 | 학습률 | Vanilla GD | Momentum |
| --- | --- | --- | --- |
| `x²+y²` | 0.1 | 1.44e-9 | 0.0202 |
| `x²+10y²` | 0.02 | 0.0844 | 0.0311 |

이 조건에서 원형 함수는 GD가, 타원형 함수는 Momentum이 원점에 더 가깝다. 원문의 “학습률 0.5 이상에서 발산”은 `x²+y²`에 맞지 않아, `0.5`의 즉시 수렴·`1.0`의 반복 진동·`1.1`의 발산을 비교한다.

각 노트북은 아래 명령으로 열고 모든 셀을 순서대로 실행한다.

```bash
python -m notebook notebooks/backprop_derivation.ipynb
python -m notebook notebooks/probability_loss.ipynb
```

SVD 입력은 [OpenCV 샘플의 Lena 이미지](https://github.com/opencv/opencv/blob/4.x/samples/data/lena.jpg)를 64×64 흑백으로 변환한 `data/lena_64.png`다. `k=10, 50, 100`을 비교하며, 최대 64개 성분을 갖는 이미지이므로 `k=100`은 64개를 사용한다.

## 수행 사항

| 단계 | 수행 사항 | 파일 | 상태 |
| --- | --- | --- | --- |
| 1 | 회전·스케일링·전단 시각화, 행렬식과 면적비 검증 | `src/linear_algebra.py` | 완료 |
| 2 | Power Iteration 구현, NumPy 고유값 비교 | `src/linear_algebra.py` | 완료 |
| 3 | Lena 이미지 SVD 압축·복원 비교 | `src/linear_algebra.py` | 완료 |
| 4 | 중심차분 수치 미분, 등고선과 그래디언트 시각화 | `src/calculus.py` | 완료 |
| 5 | 순전파·역전파 유도, 손계산과 NumPy 검증 | `notebooks/backprop_derivation.ipynb` | 완료 |
| 6 | GD·Momentum 구현, 수렴·발산 경로 비교 | `src/optimizer.py` | 완료 |
| 7 | 확률분포 시각화, 소프트맥스 구현, 손실 함수와 MLE 유도 | `notebooks/probability_loss.ipynb` | 완료 |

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
```

회전·스케일링·전단의 면적비 오차를 출력하고, 비교 그래프를 `outputs/matrix_transforms.png`에 저장한다.

학습용 설명과 그래프는 `notebooks/linear_algebra.ipynb`에서 확인한다. 모듈과 노트북은 같은 그래프 생성 함수를 사용한다.

```bash
python -m notebook notebooks/linear_algebra.ipynb
```

## 수행 사항

| 단계 | 수행 사항 | 파일 | 상태 |
| --- | --- | --- | --- |
| 1 | 회전·스케일링·전단 시각화, 행렬식과 면적비 검증 | `src/linear_algebra.py`, `notebooks/linear_algebra.ipynb` | 검토 중 |
| 2 | Power Iteration 구현, NumPy 고유값 비교 | `src/linear_algebra.py` | 예정 |
| 3 | Lena 이미지 SVD 압축·복원 비교 | `src/linear_algebra.py` | 예정 |
| 4 | 중심차분 수치 미분, 등고선과 그래디언트 시각화 | `src/calculus.py` | 예정 |
| 5 | 순전파·역전파 유도, 손계산과 NumPy 검증 | `notebooks/backprop_derivation.ipynb` | 예정 |
| 6 | GD·Momentum 구현, 수렴·발산 경로 비교 | `src/optimizer.py` | 예정 |
| 7 | 확률분포 시각화, 소프트맥스 구현, 손실 함수와 MLE 유도 | `notebooks/probability_loss.ipynb` | 예정 |

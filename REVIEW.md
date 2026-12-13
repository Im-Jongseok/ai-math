---
title: "평가 항목 1 검토"
mission: "A2-1"
language: "ko"
---

# 평가 항목 1

## 선형대수

| 평가 내용 | 구현·검증 위치 | 결과 |
| --- | --- | --- |
| 회전·스케일링·전단 그래프 3종 | [행렬 변환 시각화](src/linear_algebra.py#L83-L108) | [변환 그래프](outputs/matrix_transforms.png) |
| 행렬식과 면적비 오차 1% 이내 | [면적비 계산](src/linear_algebra.py#L48-L57) · [오차 출력·검증](src/linear_algebra.py#L198-L204) | 최대 상대 오차 `2.22e-16` |
| Power Iteration과 NumPy 고유값 오차 5% 이내 | [Power Iteration](src/linear_algebra.py#L111-L131) · [NumPy 비교](src/linear_algebra.py#L134-L146) | 고유값 `4.61803399`, 상대 오차 `1.79e-12` |
| SVD의 k=10·50·100 복원 결과 비교 | [압축·복원](src/linear_algebra.py#L149-L159) · [비교 시각화](src/linear_algebra.py#L162-L189) | [SVD 복원 그래프](outputs/svd_reconstruction.png) |

## 미적분

| 평가 내용 | 구현·검증 위치 | 결과 |
| --- | --- | --- |
| 수치 미분과 해석해 오차 1e-4 이내 | [중심차분](src/calculus.py#L9-L12) · [오차 출력·검증](src/calculus.py#L60-L65) | 절대 오차 `3.93e-11` |
| 등고선에 수직인 Gradient 화살표 | [등고선·Gradient 시각화](src/calculus.py#L15-L53) | [Gradient 그래프](outputs/gradient_contours.png) |

## 역전파

| 평가 내용 | 구현·검증 위치 | 결과 |
| --- | --- | --- |
| 필수 고정 예제의 손계산 | [고정 예제](notebooks/backprop_derivation.ipynb?plain=1#L43-L63) · [순전파 손계산](notebooks/backprop_derivation.ipynb?plain=1#L71-L87) · [역전파 손계산](notebooks/backprop_derivation.ipynb?plain=1#L145-L182) | 입력·가중치·Sigmoid·BCE 및 단계별 shape 명시 |
| 손계산과 NumPy 결과 소수점 4자리 일치 | [NumPy 역전파](notebooks/backprop_derivation.ipynb?plain=1#L213-L231) · [손계산 상수 비교](notebooks/backprop_derivation.ipynb?plain=1#L280-L304) | 순전파 4개·역전파 6개 값 검증 통과 |

## 최적화

| 평가 내용 | 구현·검증 위치 | 결과 |
| --- | --- | --- |
| Vanilla GD: lr=0.1, 100회 후 원점 반경 1 이내 | [GD 갱신](src/optimizer.py#L10-L19) · [반복 계산](src/optimizer.py#L55-L65) · [반경 검증](src/optimizer.py#L180) | 원점 거리 `1.44e-9`, 반경 `0.1` 기준도 통과 |
| lr=0.5 이상에서 발산 현상 비교 | [학습률별 경로](src/optimizer.py#L125-L162) · [수렴·진동·발산 검증](src/optimizer.py#L191-L193) | [학습률 비교·발산 그래프](outputs/learning_rate_divergence.png) |
| Momentum과 Vanilla GD 경로를 하나의 Figure에 비교 | [Momentum 갱신](src/optimizer.py#L22-L38) · [경로 비교](src/optimizer.py#L99-L122) | [비교 그래프 왼쪽: 원형 함수](outputs/optimizer_comparison.png) |
| 타원형 함수 x²+10y²에서 두 경로 비교 | [타원형 함수 실험 설정·실행](src/optimizer.py#L107-L120) | [비교 그래프 오른쪽: 타원형 함수](outputs/optimizer_comparison.png) |

## 확률·통계

| 평가 내용 | 구현·검증 위치 | 결과 |
| --- | --- | --- |
| 정규분포 PDF 2종·베르누이 PMF 2종 비교 | [정규분포](notebooks/probability_loss.ipynb?plain=1#L87-L107) · [베르누이 분포](notebooks/probability_loss.ipynb?plain=1#L152-L177) | [정규분포 그래프](outputs/normal_distributions.png) · [베르누이 그래프](outputs/bernoulli_distributions.png) |
| Softmax 출력 합과 1의 차이 1e-6 이내 | [Softmax 구현·검증](notebooks/probability_loss.ipynb?plain=1#L221-L234) | 합 오차 `1.11e-16` |
| MSE-MLE·Cross-Entropy-MLE 수식 유도 | [MSE와 정규분포 MLE](notebooks/probability_loss.ipynb?plain=1#L242-L281) · [BCE와 베르누이 MLE](notebooks/probability_loss.ipynb?plain=1#L324-L342) · [CE와 카테고리 MLE](notebooks/probability_loss.ipynb?plain=1#L383-L400) | 각 유도 뒤 NumPy 계산으로 관계 검증 |

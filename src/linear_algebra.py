"""행렬 변환과 면적비를 검증하고 Power Iteration으로 고유값을 구한다."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def polygon_area(points):
    """열마다 꼭짓점 (x, y)을 담은 다각형의 넓이를 구한다."""
    x, y = points
    next_x = np.roll(x, -1)
    next_y = np.roll(y, -1)

    # 신발끈 공식: area = |Σ(x_i y_{i+1} - y_i x_{i+1})| / 2
    signed_area = (x @ next_y - y @ next_x) / 2

    return abs(signed_area)


def rotation_matrix(theta):
    """라디안 각도 theta만큼 반시계 방향으로 회전하는 행렬을 반환한다."""
    c = np.cos(theta)
    s = np.sin(theta)

    return np.array([
        [c, -s],
        [s, c],
    ])


def scaling_matrix(sx, sy):
    """x축과 y축을 각각 주어진 배율로 늘리는 행렬을 반환한다."""
    return np.array([
        [sx, 0.0],
        [0.0, sy],
    ])


def shear_matrix(k):
    """x좌표를 k·y만큼 이동하는 전단 행렬을 반환한다."""
    return np.array([
        [1.0, k],
        [0.0, 1.0],
    ])


def plot_transform(ax, X, A, title):
    """ax에 X(2, n)의 A(2, 2) 변환을 그리고 행렬식·면적비·오차를 반환한다."""
    # A (2, 2) @ X (2, n) = Y (2, n)
    Y = A @ X
    p = np.array([0.0, 1.0])
    q = A @ p

    det = np.linalg.det(A)
    ratio = polygon_area(Y) / polygon_area(X)
    error = abs(ratio - abs(det)) / abs(det)

    X_closed = np.column_stack((X, X[:, 0]))
    Y_closed = np.column_stack((Y, Y[:, 0]))

    ax.plot(*Y_closed, color="tab:red", label="Transformed")
    ax.plot(*X_closed, "--", color="tab:blue", label="Original")
    ax.scatter(*p, color="tab:blue", zorder=3)
    ax.scatter(*q, color="tab:red", zorder=3)

    ax.set_title(
        f"{title}\n"
        f"|det A| = {abs(det):.2f}, area ratio = {ratio:.2f}"
    )
    ax.set(
        xlabel="x",
        ylabel="y",
        xlim=(-2.25, 2.25),
        ylim=(-1.6, 1.6),
    )
    ax.set_aspect("equal")
    ax.grid(alpha=0.25)

    return det, ratio, error


def plot_matrix_transforms():
    """단위 원의 회전·스케일링·전단 그래프와 면적 검증 결과를 반환한다."""
    theta = np.linspace(0, 2 * np.pi, 100, endpoint=False)
    X = np.stack((np.cos(theta), np.sin(theta)))

    transforms = [
        ("Rotation (45 degrees)", rotation_matrix(np.pi / 4)),
        ("Scaling (2, 0.5)", scaling_matrix(2.0, 0.5)),
        ("Shear (k = 0.75)", shear_matrix(0.75)),
    ]
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(11, 4),
        constrained_layout=True,
    )

    results = []

    for ax, (name, A) in zip(axes, transforms):
        det, ratio, error = plot_transform(ax, X, A, name)
        results.append((name, det, ratio, error))

    axes[0].legend(fontsize=8, loc="lower left")

    return fig, results


def power_iteration(A, tol=1e-6, max_iter=1000):
    """대칭행렬 A의 지배 고유값·단위 고유벡터·반복 횟수를 반환한다."""
    A = np.asarray(A, dtype=float)
    v = np.random.standard_normal(A.shape[0])
    v /= np.linalg.norm(v)

    Av = A @ v
    lam = v @ Av
    n_iter = 0

    for n_iter in range(1, max_iter + 1):
        v = Av / np.linalg.norm(Av)

        Av = A @ v
        lam = v @ Av
        residual = np.linalg.norm(Av - lam * v)

        if residual <= tol * np.linalg.norm(Av):
            break

    return float(lam), v, n_iter


def verify_power_iteration(A):
    """직접 구한 지배 고유값과 np.linalg.eig 결과의 상대 오차를 검증한다."""
    lam, v, n_iter = power_iteration(A)

    # np.linalg.eig는 결과를 검증할 때만 사용한다.
    values, _ = np.linalg.eig(A)
    lam_ref = float(values[np.argmax(np.abs(values))].real)
    error = abs(lam - lam_ref) / abs(lam_ref)

    print(f"Power Iteration: lambda={lam:.8f}, v={v}, iterations={n_iter}")
    print(f"NumPy eig: lambda={lam_ref:.8f}, relative error={error:.3e}")

    assert error <= 0.05


def main():
    """행렬 변환과 고유값을 검증하고 비교 그래프를 저장한다."""
    np.random.seed(42)

    fig, results = plot_matrix_transforms()

    for name, det, ratio, error in results:
        print(
            f"{name}: det={det:.6f}, "
            f"area ratio={ratio:.6f}, "
            f"relative error={error:.3e}"
        )
        assert error <= 0.01

    output_dir = Path(__file__).resolve().parents[1] / "outputs"
    output_dir.mkdir(exist_ok=True)

    fig.savefig(output_dir / "matrix_transforms.png", dpi=140)
    plt.close(fig)

    A = np.array([
        [4.0, 1.0],
        [1.0, 3.0],
    ])
    verify_power_iteration(A)


if __name__ == "__main__":
    main()

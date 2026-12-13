"""행렬 변환, Power Iteration, SVD 이미지 압축을 실험한다."""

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


def compress_image(A, k):
    """흑백 이미지 A의 상위 k개 SVD 성분 U, s, Vt를 반환한다."""
    A = np.asarray(A, dtype=float)
    U, s, Vt = np.linalg.svd(A, full_matrices=False)

    return U[:, :k].copy(), s[:k].copy(), Vt[:k].copy()


def reconstruct_image(U, s, Vt):
    """A = U diag(s) Vt로 이미지를 복원한다."""
    return (U * s) @ Vt


def plot_svd_reconstructions(A, ranks=(10, 50, 100)):
    """원본과 k별 복원 이미지를 그리고 상대 Frobenius 오차를 반환한다."""
    U, s, Vt = compress_image(A, max(ranks))
    norm = np.linalg.norm(A)
    results = []

    fig, axes = plt.subplots(
        1,
        len(ranks) + 1,
        figsize=(10.6, 3.2),
        constrained_layout=True,
    )
    axes[0].imshow(A, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("Original")
    axes[0].axis("off")

    for ax, k in zip(axes[1:], ranks):
        used = min(k, len(s))
        restored = reconstruct_image(U[:, :used], s[:used], Vt[:used])
        error = np.linalg.norm(A - restored) / norm
        results.append((k, used, error))

        title = f"k = {k}" if k == used else f"k = {k} (uses {used})"
        ax.imshow(restored, cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"{title}\nRelative error {error:.2%}")
        ax.axis("off")

    return fig, results


def main():
    """선형대수 실험 결과를 출력하고 그래프를 저장한다."""
    np.random.seed(42)

    fig, results = plot_matrix_transforms()

    for name, det, ratio, error in results:
        print(
            f"{name}: det={det:.6f}, "
            f"area ratio={ratio:.6f}, "
            f"relative error={error:.3e}"
        )
        assert error <= 0.01

    root = Path(__file__).resolve().parents[1]
    output_dir = root / "outputs"
    output_dir.mkdir(exist_ok=True)

    fig.savefig(output_dir / "matrix_transforms.png", dpi=140)
    plt.close(fig)

    A = np.array([
        [4.0, 1.0],
        [1.0, 3.0],
    ])
    verify_power_iteration(A)

    A = plt.imread(root / "data" / "lena_64.png")
    fig, results = plot_svd_reconstructions(A)

    for k, used, error in results:
        print(f"SVD k={k}, used={used}, relative error={error:.8%}")

    fig.savefig(output_dir / "svd_reconstruction.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()

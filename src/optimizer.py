"""Vanilla GD와 Momentum의 수렴 경로를 비교한다."""

from functools import partial
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


class VanillaGD:
    """현재 기울기의 반대 방향으로 이동한다."""

    def __init__(self, lr=0.1):
        """학습률을 설정한다."""
        self.lr = lr

    def step(self, p, g):
        """p ← p - lr·g로 갱신한다."""
        return p - self.lr * g


class Momentum:
    """이전 기울기를 속도 v에 누적한다."""

    def __init__(self, lr=0.1, beta=0.9):
        """학습률과 관성 계수를 설정한다."""
        self.lr = lr
        self.beta = beta
        self.v = None

    def step(self, p, g):
        """v ← βv + g, p ← p - lr·v로 갱신한다."""
        if self.v is None:
            self.v = np.zeros_like(p)

        self.v = self.beta * self.v + g

        return p - self.lr * self.v


def quadratic(p, a=1):
    """f(x,y)=x²+ay²를 계산한다."""
    x, y = p

    return x**2 + a * y**2


def gradient(p, a=1):
    """f(x,y)=x²+ay²의 기울기 (2x, 2ay)를 구한다."""
    x, y = p

    return np.array([2 * x, 2 * a * y])


def optimize(optimizer, grad, initial=(5.0, 5.0), steps=100):
    """주어진 옵티마이저로 최적화하고 초기점을 포함한 경로를 반환한다."""
    p = np.array(initial, dtype=float)
    history = [p.copy()]

    for _ in range(steps):
        g = grad(p)
        p = optimizer.step(p, g)
        history.append(p.copy())

    return np.array(history)


def plot_paths(ax, paths, a, title):
    """이차함수의 등고선 위에 옵티마이저 경로를 겹쳐 그린다."""
    x = np.linspace(-6, 6, 160)
    X, Y = np.meshgrid(x, x)
    Z = quadratic((X, Y), a)

    ax.contour(
        X,
        Y,
        Z,
        levels=np.geomspace(0.1, 400, 14),
        colors="0.75",
        linewidths=0.7,
    )

    for name, path in paths.items():
        ax.plot(*path.T, "--.", markersize=3, label=name)

    ax.scatter([5], [5], marker="s", color="black", label="Start")
    ax.scatter([0], [0], marker="*", color="black")
    ax.set(
        xlabel="x",
        ylabel="y",
        title=title,
        xlim=(-6, 6),
        ylim=(-6, 6),
    )
    ax.set_aspect("equal")
    ax.legend(fontsize=8)


def plot_comparison():
    """원형·타원형 함수에서 두 옵티마이저의 경로를 비교한다."""
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(10, 5),
        constrained_layout=True,
    )
    experiments = [
        ("Circle", 1, 0.1),
        ("Ellipse", 10, 0.02),
    ]
    results = {}

    for ax, (name, a, lr) in zip(axes, experiments):
        grad = partial(gradient, a=a)
        paths = {
            "Vanilla GD": optimize(VanillaGD(lr), grad),
            "Momentum": optimize(Momentum(lr, beta=0.9), grad),
        }
        plot_paths(ax, paths, a, f"{name}: x² + {a}y²\nlr={lr}, 100 steps")
        results[name] = paths

    return fig, results


def plot_learning_rates():
    """학습률별 원점 거리와 발산 경로를 비교한다."""
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(10, 4),
        constrained_layout=True,
    )
    paths = {}

    for lr in (0.5, 1.0, 1.1):
        path = optimize(VanillaGD(lr), gradient, steps=20)
        distances = np.linalg.norm(path, axis=1)
        paths[lr] = path

        axes[0].plot(distances, ".-", label=f"lr={lr}")

    # 원형 함수에서는 p_next = (1 - 2lr)p이다.
    axes[0].set_yscale("symlog", linthresh=0.1)
    axes[0].set(
        xlabel="Iteration",
        ylabel="Distance to origin",
        title="Learning rate comparison",
    )
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    path = paths[1.1]
    axes[1].plot(*path.T, "--.", color="tab:red")
    axes[1].set(
        xlabel="x",
        ylabel="y",
        title="Divergence (lr=1.1)",
    )
    axes[1].set_aspect("equal")
    axes[1].grid(alpha=0.25)

    return fig, paths


def main():
    """실험별 원점 거리를 출력하고 수렴·발산 그래프를 저장한다."""
    np.random.seed(42)
    output_dir = Path(__file__).resolve().parents[1] / "outputs"
    output_dir.mkdir(exist_ok=True)

    fig, results = plot_comparison()

    for name, paths in results.items():
        print(name)

        for method, path in paths.items():
            distance = np.linalg.norm(path[-1])
            print(f"  {method}: final={path[-1]}, distance={distance:.10e}")

    assert np.linalg.norm(results["Circle"]["Vanilla GD"][-1]) < 0.1

    fig.savefig(output_dir / "optimizer_comparison.png", dpi=140)
    plt.close(fig)

    fig, paths = plot_learning_rates()

    for lr, path in paths.items():
        distances = np.linalg.norm(path, axis=1)
        print(f"lr={lr}, 20 steps: distance={distances[-1]:.10e}")

    assert np.allclose(paths[0.5][1:], 0)
    np.testing.assert_allclose(np.linalg.norm(paths[1.0], axis=1), np.sqrt(50))
    assert np.all(np.diff(np.linalg.norm(paths[1.1], axis=1)) > 0)

    fig.savefig(output_dir / "learning_rate_divergence.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()

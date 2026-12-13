"""중심차분 수치 미분과 그래디언트 시각화."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def numerical_derivative(f, x, h=1e-5):
    """중심차분으로 f의 x에서의 미분값을 구한다."""
    # f'(x) ≈ [f(x+h) - f(x-h)] / (2h)
    return (f(x + h) - f(x - h)) / (2 * h)


def plot_gradient():
    """f(x,y)=x²+y²의 등고선과 그래디언트를 그린다."""
    x = np.linspace(-3.2, 3.2, 160)
    X, Y = np.meshgrid(x, x)
    Z = X**2 + Y**2

    fig, ax = plt.subplots(figsize=(6, 5), constrained_layout=True)
    contours = ax.contour(
        X,
        Y,
        Z,
        levels=[1, 2, 4, 6, 9],
        colors="0.6",
    )
    ax.clabel(contours, inline=True)

    x, y = np.meshgrid(np.arange(-2, 3), np.arange(-2, 3))

    # ∇f = (2x, 2y)는 원형 등고선의 바깥쪽 법선 방향이다.
    ax.quiver(
        x,
        y,
        2 * x,
        2 * y,
        angles="xy",
        scale_units="xy",
        scale=6,
        color="tab:red",
    )
    ax.set(
        xlabel="x",
        ylabel="y",
        title="Gradient of f(x, y) = x² + y²",
        xlim=(-3.2, 3.2),
        ylim=(-3.2, 3.2),
    )
    ax.set_aspect("equal")

    return fig


def main():
    """수치 미분 오차를 검증하고 그래디언트 그래프를 저장한다."""
    np.random.seed(42)

    derivative = numerical_derivative(lambda x: x**2, 3.0)
    error = abs(derivative - 6.0)

    print(f"f(x)=x², x=3: numerical={derivative:.10f}, analytic=6")
    print(f"Absolute error={error:.3e}")
    assert error <= 1e-4

    output_dir = Path(__file__).resolve().parents[1] / "outputs"
    output_dir.mkdir(exist_ok=True)

    fig = plot_gradient()
    fig.savefig(output_dir / "gradient_contours.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()

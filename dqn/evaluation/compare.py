"""比较不同配置的验证集学习曲线.

每个输入目录必须包含训练生成的 ``seed*/eval.csv``. 曲线为各评估步的验证集
平均回报; 测试集行被忽略, 保证比较不使用留出集.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def load_curve(config_dir: Path) -> tuple[list[int], list[float]]:
    """Mean validation curve with last-observation-carried-forward.

    Early stopping removes later rows for a seed.  Carrying the last value
    forward keeps the aggregate at the stopped seed's final performance instead
    of dropping it from the mean and creating a spurious dip.
    """
    per_seed: list[dict[int, float]] = []
    for path in sorted(config_dir.glob("seed*/eval.csv")):
        series: dict[int, float] = {}
        with path.open(newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if row.get("split") == "validation":
                    series[int(row["step"])] = float(row["return"])
        if series:
            per_seed.append(series)
    if not per_seed:
        raise FileNotFoundError(f"no validation rows under {config_dir}")

    steps = sorted({step for series in per_seed for step in series})
    means: list[float] = []
    for step in steps:
        values: list[float] = []
        for series in per_seed:
            known = [s for s in series if s <= step]
            if known:
                values.append(series[max(known)])
        means.append(float(np.mean(values)))
    return steps, means


def plot_curves(
    config_dirs: list[Path],
    labels: list[str],
    output: Path,
) -> None:
    if len(config_dirs) != len(labels):
        raise ValueError("config_dirs and labels must have the same length")
    fig, ax = plt.subplots(figsize=(7, 4))
    for config_dir, label in zip(config_dirs, labels, strict=True):
        steps, means = load_curve(config_dir)
        ax.plot(steps, means, marker="o", markersize=3, label=label)
    ax.set_xlabel("environment step")
    ax.set_ylabel("validation mean return")
    ax.set_title("Validation learning curves")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Compare validation curves.")
    parser.add_argument("--run", type=Path, action="append", required=True)
    parser.add_argument("--label", action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    plot_curves(args.run, args.label, args.output)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()

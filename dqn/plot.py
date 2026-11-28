"""Report figures from training artifacts.

Plotting is a functional layer, not part of the algorithm core.  It reads only
CSV/checkpoint files, so figures can be regenerated without retraining.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from dqn.envs import CartPoleAdapter  # noqa: E402
from dqn.evaluate import load_model  # noqa: E402
from dqn.rollout import run_episode  # noqa: E402
from dqn.train import greedy_policy  # noqa: E402


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _float(value: str) -> float:
    return float("nan") if value == "" else float(value)


def plot_learning_curve(run_dir: Path) -> Path:
    rows = _read_csv(run_dir / "eval.csv")
    validation: dict[int, list[float]] = defaultdict(list)
    test: dict[int, list[float]] = defaultdict(list)
    for row in rows:
        target = test if row.get("split") == "test" else validation
        target[int(row["step"])].append(float(row["return"]))
    steps = sorted(validation)
    means = [float(np.mean(validation[step])) for step in steps]

    fig, ax = plt.subplots(figsize=(7, 4))
    for step in steps:
        ax.scatter(
            [step] * len(validation[step]),
            validation[step],
            s=8,
            alpha=0.25,
            color="tab:blue",
        )
    ax.plot(steps, means, marker="o", color="tab:orange", label="validation mean")
    for step, values in test.items():
        ax.scatter([step] * len(values), values, s=12, alpha=0.5, color="tab:red", label="test")
    ax.set_xlabel("environment step")
    ax.set_ylabel("episode return")
    ax.set_title("Validation and test return")
    ax.grid(alpha=0.3)
    handles, labels = ax.get_legend_handles_labels()
    unique = dict(zip(labels, handles, strict=True))
    ax.legend(unique.values(), unique.keys())
    fig.tight_layout()
    output = run_dir / "learning_curve.png"
    fig.savefig(output, dpi=150)
    plt.close(fig)
    return output


def plot_q_stats(run_dir: Path) -> Path:
    rows = _read_csv(run_dir / "train.csv")
    steps = np.asarray([int(row["step"]) for row in rows])
    loss = np.asarray([_float(row["loss"]) for row in rows])
    mean_q = np.asarray([_float(row["mean_q"]) for row in rows])
    max_q = np.asarray([_float(row["max_q"]) for row in rows])
    grad_norm = np.asarray([_float(row["grad_norm"]) for row in rows])

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), sharex=True)
    axes[0].plot(steps, loss, color="tab:red")
    axes[0].set_ylabel("Huber loss")
    axes[1].plot(steps, mean_q, label="mean Q")
    axes[1].plot(steps, max_q, label="max Q", alpha=0.7)
    axes[1].set_ylabel("Q value")
    axes[1].legend()
    axes[2].plot(steps, grad_norm, color="tab:green")
    axes[2].set_ylabel("grad norm")
    axes[2].set_xlabel("environment step")
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.suptitle("Training diagnostics")
    fig.tight_layout()
    output = run_dir / "q_stats.png"
    fig.savefig(output, dpi=150)
    plt.close(fig)
    return output


def plot_trajectory(run_dir: Path, *, seed: int = 10000) -> Path:
    net, cfg, device = load_model(run_dir)
    env = CartPoleAdapter(cfg.env.id)
    try:
        record = run_episode(env, greedy_policy(net, device), seed=seed, collect_trajectory=True)
    finally:
        env.close()

    t = np.asarray([step.t for step in record.trajectory])
    x = np.asarray([step.obs[0] for step in record.trajectory])
    theta = np.asarray([step.obs[2] for step in record.trajectory])
    actions = np.asarray([step.action for step in record.trajectory])

    fig, axes = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
    axes[0].plot(t, x, color="tab:blue")
    axes[0].axhline(2.4, color="gray", linestyle="--", linewidth=0.8)
    axes[0].axhline(-2.4, color="gray", linestyle="--", linewidth=0.8)
    axes[0].set_ylabel("cart position x [m]")
    axes[1].plot(t, np.rad2deg(theta), color="tab:orange")
    axes[1].axhline(12.0, color="gray", linestyle="--", linewidth=0.8)
    axes[1].axhline(-12.0, color="gray", linestyle="--", linewidth=0.8)
    axes[1].set_ylabel("pole angle [deg]")
    axes[1].set_xlabel("time step (0.02 s)")
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.suptitle(f"Episode trajectory (seed={seed}, actions={len(actions)})")
    fig.tight_layout()
    output = run_dir / "trajectory.png"
    fig.savefig(output, dpi=150)
    plt.close(fig)
    return output


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Plot training artifacts.")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--trajectory-seed", type=int, default=10000)
    args = parser.parse_args(argv)

    outputs = [
        plot_learning_curve(args.run),
        plot_q_stats(args.run),
        plot_trajectory(args.run, seed=args.trajectory_seed),
    ]
    for output in outputs:
        print(f"wrote {output}")


if __name__ == "__main__":
    main()

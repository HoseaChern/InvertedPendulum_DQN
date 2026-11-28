"""生成不同训练阶段 CartPole 的对比动画.

动画包含随机策略与若干中间检查点, 固定同一初始种子, 便于比较策略在相同
初始状态下的存活时间与动作形态. 输出 GIF 与 MP4, 以及一张静态封面图.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from dqn.envs import CartPoleAdapter  # noqa: E402
from dqn.evaluation.evaluate import load_model  # noqa: E402
from dqn.training.rollout import run_episode  # noqa: E402
from dqn.training.train import greedy_policy  # noqa: E402

POLE_HALF_LENGTH = 0.5


@dataclass(frozen=True)
class Stage:
    label: str
    observations: np.ndarray


def _random_policy(seed: int = 0):
    rng = np.random.default_rng(seed)
    return lambda obs: int(rng.integers(2))


def _load_stage(
    run_dir: Path,
    step: int,
    *,
    seed: int,
    device: str | None,
) -> Stage:
    env = CartPoleAdapter()
    try:
        if step == 0:
            policy = _random_policy(seed)
            label = "random"
        else:
            checkpoint = f"checkpoints/step_{step:06d}.pt"
            net, _cfg, resolved = load_model(run_dir, checkpoint, device)
            policy = greedy_policy(net, resolved)
            label = f"{step // 1000}k steps"
        record = run_episode(env, policy, seed=seed, collect_trajectory=True)
    finally:
        env.close()
    observations = np.asarray([item.obs for item in record.trajectory], dtype=np.float64)
    return Stage(label=label, observations=observations)


def _draw_episode(ax, stage: Stage, frame: int) -> None:
    ax.clear()
    ax.set_xlim(-2.8, 2.8)
    ax.set_ylim(-0.7, 1.6)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(f"{stage.label}  ({len(stage.observations)} steps)")
    ax.axhline(-0.12, color="#888888", linewidth=1.0)

    index = min(frame, len(stage.observations) - 1)
    x, _, theta, _ = stage.observations[index]
    ax.add_patch(Rectangle((x - 0.22, -0.1), 0.44, 0.2, color="#3a6ea5"))
    pole_x = x + 2.0 * POLE_HALF_LENGTH * np.sin(theta)
    pole_y = 2.0 * POLE_HALF_LENGTH * np.cos(theta)
    ax.add_line(Line2D([x, pole_x], [0.0, pole_y], color="#c44e52", linewidth=4))
    ax.plot([pole_x], [pole_y], marker="o", color="#c44e52", markersize=4)


def make_animation(
    run_dir: Path,
    *,
    stages: list[int],
    seed: int,
    output_prefix: Path,
    device: str | None = None,
    frame_step: int = 2,
    fps: int = 12,
) -> tuple[Path, Path, Path]:
    loaded = [_load_stage(run_dir, step, seed=seed, device=device) for step in stages]
    max_frames = max(len(stage.observations) for stage in loaded)

    fig, axes = plt.subplots(2, 2, figsize=(10, 6))
    fig.suptitle("CartPole policy evolution (same initial state)")

    def update(frame: int) -> None:
        for ax, stage in zip(axes.flat, loaded, strict=True):
            _draw_episode(ax, stage, frame)

    frames = list(range(0, max_frames, frame_step))
    animation = FuncAnimation(fig, update, frames=frames, interval=1000 // fps, blit=False)
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    gif_path = output_prefix.with_suffix(".gif")
    mp4_path = output_prefix.with_suffix(".mp4")
    png_path = output_prefix.with_suffix(".png")

    animation.save(gif_path, writer=PillowWriter(fps=fps))
    animation.save(mp4_path, writer=FFMpegWriter(fps=fps, bitrate=1800))

    update(min(40, max_frames - 1))
    fig.tight_layout()
    fig.savefig(png_path, dpi=150)
    plt.close(fig)
    return gif_path, mp4_path, png_path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Render CartPole stage comparison animation.")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--stages", default="0,10000,60000,80000")
    parser.add_argument("--seed", type=int, default=20000)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--output-prefix",
        type=Path,
        default=Path("docs/figures/cartpole_stages"),
    )
    args = parser.parse_args(argv)
    stages = [int(value) for value in args.stages.split(",") if value.strip()]
    outputs = make_animation(
        args.run,
        stages=stages,
        seed=args.seed,
        output_prefix=args.output_prefix,
        device=args.device,
    )
    for output in outputs:
        print(f"wrote {output}")


if __name__ == "__main__":
    main()

"""Minimal PD baseline for CartPole.

The controller uses full state feedback and needs no training:

$$
u = k_\\theta\\theta + k_{\\dot\\theta}\\dot{\\theta}
    + k_x x + k_{\\dot x}\\dot{x}, \\qquad
a = \\mathbb{1}[u > 0].
$$

Gains are selected on validation seeds and frozen before the test-set report.
This module is a reference baseline, not part of the DQN training graph.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from dqn.envs import CartPoleAdapter
from dqn.rollout import EvalResult, evaluate_policy
from dqn.runtime import write_json


@dataclass(frozen=True)
class PDGains:
    kp_theta: float = 1.0
    kd_theta: float = 0.1
    kp_x: float = 0.05
    kd_x: float = 0.05

    def act(self, obs: np.ndarray) -> int:
        x, x_dot, theta, theta_dot = (float(value) for value in obs)
        u = self.kp_theta * theta + self.kd_theta * theta_dot + self.kp_x * x + self.kd_x * x_dot
        return 1 if u > 0.0 else 0


def evaluate_pd(
    gains: PDGains,
    *,
    episodes: int = 100,
    seed_base: int = 20_000,
) -> EvalResult:
    env = CartPoleAdapter()
    try:
        return evaluate_policy(
            env,
            gains.act,
            episodes=episodes,
            seed_base=seed_base,
        )
    finally:
        env.close()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate a PD baseline on CartPole.")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed-base", type=int, default=20_000)
    parser.add_argument("--kp-theta", type=float, default=PDGains.kp_theta)
    parser.add_argument("--kd-theta", type=float, default=PDGains.kd_theta)
    parser.add_argument("--kp-x", type=float, default=PDGains.kp_x)
    parser.add_argument("--kd-x", type=float, default=PDGains.kd_x)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("experiments/run/pd_baseline/eval.json"),
    )
    args = parser.parse_args(argv)

    gains = PDGains(
        kp_theta=args.kp_theta,
        kd_theta=args.kd_theta,
        kp_x=args.kp_x,
        kd_x=args.kd_x,
    )
    result = evaluate_pd(gains, episodes=args.episodes, seed_base=args.seed_base)
    payload = {
        "controller": "pd",
        "gains": asdict(gains),
        "seed_base": args.seed_base,
        "stats": asdict(result.stats),
        "records": [
            {
                "seed": record.seed,
                "return": record.return_,
                "length": record.length,
                "reason": record.reason.value,
            }
            for record in result.records
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, payload)
    stats = result.stats
    print(
        f"mean={stats.mean:.2f} std={stats.std:.2f} median={stats.median:.2f} "
        f"min={stats.minimum:.0f} max={stats.maximum:.0f} "
        f"full={stats.full_horizon_rate:.2f} success={stats.success_rate:.2f}"
    )
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()

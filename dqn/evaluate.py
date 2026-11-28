"""Standalone evaluation entry point.

Evaluation loads only the configuration snapshot and a checkpoint; it never
restores the optimizer or the training environment.  This is what makes the
reported numbers reproducible from a single ``best.pt``.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import torch

from dqn.config import config_sha256, load_config
from dqn.envs import CartPoleAdapter
from dqn.model import QNetwork
from dqn.rollout import EvalResult, evaluate_policy
from dqn.runtime import resolve_device, write_json
from dqn.train import greedy_policy


def load_model(
    run_dir: Path,
    checkpoint: str = "best.pt",
    device_name: str | None = None,
) -> tuple[QNetwork, dict, torch.device]:
    cfg = load_config(run_dir / "config.toml")
    device = resolve_device(device_name or cfg.run.device)
    payload = torch.load(run_dir / checkpoint, map_location=device, weights_only=True)

    expected_hash = config_sha256(cfg)
    actual_hash = payload.get("config_sha256")
    if actual_hash != expected_hash:
        raise ValueError(
            f"config hash mismatch: run={actual_hash} snapshot={expected_hash}; "
            "evaluate with the config.toml saved next to the checkpoint"
        )

    net = QNetwork(obs_dim=4, n_actions=2, hidden_dim=cfg.agent.hidden_dim).to(device)
    net.load_state_dict(payload["online_state_dict"])
    net.eval()
    return net, cfg, device


def evaluate_run(
    run_dir: Path,
    *,
    checkpoint: str = "best.pt",
    episodes: int | None = None,
    seed_base: int | None = None,
    device: str | None = None,
) -> tuple[EvalResult, dict]:
    net, cfg, device = load_model(run_dir, checkpoint, device)
    eval_env = CartPoleAdapter(cfg.env.id)
    try:
        result = evaluate_policy(
            eval_env,
            greedy_policy(net, device),
            episodes=episodes or cfg.eval.episodes,
            seed_base=cfg.eval.test_seed_base if seed_base is None else seed_base,
        )
    finally:
        eval_env.close()

    payload = {
        "checkpoint": checkpoint,
        "episodes": result.stats.episodes,
        "seed_base": cfg.eval.test_seed_base if seed_base is None else seed_base,
        "stats": asdict(result.stats),
        "records": [
            {
                "seed": record.seed,
                "return": record.return_,
                "length": record.length,
                "reason": record.reason.value,
                "terminated": record.terminated,
                "truncated": record.truncated,
            }
            for record in result.records
        ],
    }
    return result, payload


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained Double DQN checkpoint.")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--checkpoint", default="best.pt")
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--seed-base", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    result, payload = evaluate_run(
        args.run,
        checkpoint=args.checkpoint,
        episodes=args.episodes,
        seed_base=args.seed_base,
        device=args.device,
    )
    output = args.output or args.run / "eval.json"
    write_json(output, payload)
    stats = result.stats
    print(
        f"mean={stats.mean:.2f} std={stats.std:.2f} median={stats.median:.2f} "
        f"min={stats.minimum:.0f} max={stats.maximum:.0f} "
        f"full={stats.full_horizon_rate:.2f} success={stats.success_rate:.2f}"
    )
    print(f"wrote {output}")


if __name__ == "__main__":
    main()

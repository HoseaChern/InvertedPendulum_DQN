"""训练入口.

按 docs/design.md 的顺序实现采样与更新: 收集一个转移, 写入回放, 预热结束后
执行一次梯度步. 评估使用独立环境, 避免扰动训练的随机数流.
"""

from __future__ import annotations

import argparse
import csv
import shutil
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch import nn

from dqn.config import Config, load_config, save_config, with_overrides
from dqn.core.agent import epsilon_by_step, optimize_model, select_action, sync_target
from dqn.core.buffer import ReplayBuffer
from dqn.core.model import QNetwork
from dqn.envs import CartPoleAdapter, TerminationReason
from dqn.runtime import (
    collect_metadata,
    command_line,
    resolve_device,
    set_global_seeds,
    utc_now,
    write_json,
)
from dqn.training.rollout import EvalResult, evaluate_policy

TRAIN_FIELDS = [
    "step",
    "episode",
    "episode_return",
    "episode_length",
    "epsilon",
    "loss",
    "mean_q",
    "max_q",
    "grad_norm",
    "reason",
]
EVAL_FIELDS = ["step", "split", "episode", "seed", "return", "length", "reason"]


def greedy_policy(net: nn.Module, device: torch.device):
    def policy(obs: np.ndarray) -> int:
        with torch.inference_mode():
            q_values = net(torch.from_numpy(obs).unsqueeze(0).to(device))
        return int(q_values.argmax(dim=1).item())

    return policy


def _prepare_run_dir(root: Path, cfg: Config, *, force: bool) -> Path:
    run_dir = root / cfg.run.name / f"seed{cfg.run.seed}"
    if run_dir.exists() and any(run_dir.iterdir()):
        if not force:
            raise FileExistsError(f"{run_dir} already exists; pass --force to overwrite")
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def _save_checkpoint(
    path: Path,
    online: QNetwork,
    target: QNetwork,
    optimizer: torch.optim.Optimizer,
    *,
    step: int,
    config_hash: str,
    **extra,
) -> None:
    payload = {
        "online_state_dict": online.state_dict(),
        "target_state_dict": target.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "step": step,
        "config_sha256": config_hash,
    }
    payload.update(extra)
    torch.save(payload, path)


def _format(value: float | None) -> str:
    return "" if value is None else f"{value:.10g}"


def train(cfg: Config, *, output_root: Path = Path("out"), force: bool = False) -> Path:
    from dqn.config import config_sha256

    started_at = utc_now()
    run_dir = _prepare_run_dir(output_root, cfg, force=force)
    save_config(run_dir / "config.yaml", cfg)

    device = resolve_device(cfg.run.device)
    rng = set_global_seeds(cfg.run.seed)
    env = CartPoleAdapter(cfg.env.id)
    eval_env = CartPoleAdapter(cfg.env.id)

    online = QNetwork(env.obs_dim, env.n_actions, cfg.agent.hidden_dim).to(device)
    target = QNetwork(env.obs_dim, env.n_actions, cfg.agent.hidden_dim).to(device)
    sync_target(online, target)
    target.eval()
    optimizer = torch.optim.Adam(online.parameters(), lr=cfg.agent.lr)
    buffer = ReplayBuffer(cfg.agent.buffer_size, env.obs_dim)
    checkpoint_dir = run_dir / "checkpoints"
    if cfg.train.checkpoint_interval > 0:
        checkpoint_dir.mkdir(exist_ok=True)

    metadata_path = run_dir / "metadata.json"
    write_json(
        metadata_path,
        collect_metadata(cfg, command=command_line(), started_at=started_at),
    )

    best_mean = float("-inf")
    best_eval: dict[str, object] | None = None
    final_eval: EvalResult | None = None
    stopped_early = False
    actual_steps = cfg.train.total_steps
    solved_evals = 0

    obs = env.reset(seed=cfg.run.seed)
    episode = 0
    episode_return = 0.0
    episode_length = 0
    episode_reason = TerminationReason.NONE
    loss_sum = 0.0
    mean_q_sum = 0.0
    max_q_last = 0.0
    grad_norm_sum = 0.0
    update_count = 0

    with (
        (run_dir / "train.csv").open("w", newline="", encoding="utf-8") as train_fh,
        (run_dir / "eval.csv").open("w", newline="", encoding="utf-8") as eval_fh,
    ):
        train_writer = csv.DictWriter(train_fh, fieldnames=TRAIN_FIELDS)
        eval_writer = csv.DictWriter(eval_fh, fieldnames=EVAL_FIELDS)
        train_writer.writeheader()
        eval_writer.writeheader()

        def write_eval(result: EvalResult, step: int, split: str) -> None:
            for index, record in enumerate(result.records):
                eval_writer.writerow(
                    {
                        "step": step,
                        "split": split,
                        "episode": index,
                        "seed": record.seed,
                        "return": _format(record.return_),
                        "length": record.length,
                        "reason": record.reason.value,
                    }
                )

        for step in range(1, cfg.train.total_steps + 1):
            epsilon = epsilon_by_step(step - 1, cfg.exploration)
            with torch.inference_mode():
                q_values = online(torch.from_numpy(obs).unsqueeze(0).to(device))
            action = select_action(q_values, epsilon, rng)
            result = env.step(action)
            buffer.push(obs, action, result.reward, result.obs, result.terminated)

            obs = result.obs
            episode_return += result.reward
            episode_length += 1

            if result.terminated or result.truncated:
                episode += 1
                episode_reason = result.reason
                train_writer.writerow(
                    {
                        "step": step,
                        "episode": episode,
                        "episode_return": _format(episode_return),
                        "episode_length": episode_length,
                        "epsilon": _format(epsilon),
                        "loss": _format(loss_sum / update_count if update_count else None),
                        "mean_q": _format(mean_q_sum / update_count if update_count else None),
                        "max_q": _format(max_q_last if update_count else None),
                        "grad_norm": _format(grad_norm_sum / update_count if update_count else None),
                        "reason": episode_reason.value,
                    }
                )
                obs = env.reset()
                episode_return = 0.0
                episode_length = 0
                loss_sum = 0.0
                mean_q_sum = 0.0
                max_q_last = 0.0
                grad_norm_sum = 0.0
                update_count = 0

            if step >= cfg.agent.warmup_steps and len(buffer) >= cfg.agent.batch_size:
                batch = buffer.sample(cfg.agent.batch_size, rng).to(device)
                stats = optimize_model(batch, online, target, optimizer, cfg.agent)
                loss_sum += stats.loss
                mean_q_sum += stats.mean_q
                max_q_last = stats.max_q
                grad_norm_sum += stats.grad_norm
                update_count += 1
                if step % cfg.agent.target_update_interval == 0:
                    sync_target(online, target)

            if cfg.train.checkpoint_interval > 0 and step % cfg.train.checkpoint_interval == 0:
                _save_checkpoint(
                    checkpoint_dir / f"step_{step:06d}.pt",
                    online,
                    target,
                    optimizer,
                    step=step,
                    config_hash=config_sha256(cfg),
                )

            if step % cfg.train.eval_interval == 0:
                online.eval()
                eval_result = evaluate_policy(
                    eval_env,
                    greedy_policy(online, device),
                    episodes=cfg.train.eval_episodes,
                    seed_base=cfg.eval.validation_seed_base,
                )
                online.train()
                write_eval(eval_result, step, "validation")
                if eval_result.stats.mean > best_mean:
                    best_mean = eval_result.stats.mean
                    best_eval = {
                        "step": step,
                        "stats": asdict(eval_result.stats),
                    }
                    _save_checkpoint(
                        run_dir / "best.pt",
                        online,
                        target,
                        optimizer,
                        step=step,
                        config_hash=config_sha256(cfg),
                        eval_step=step,
                        eval_mean_return=eval_result.stats.mean,
                    )
                print(
                    f"[eval] step={step} mean={eval_result.stats.mean:.1f} "
                    f"std={eval_result.stats.std:.1f} full={eval_result.stats.full_horizon_rate:.2f}"
                )

                if eval_result.stats.mean >= cfg.train.success_threshold:
                    solved_evals += 1
                else:
                    solved_evals = 0
                if (
                    cfg.train.early_stop_patience > 0
                    and step >= cfg.train.early_stop_min_steps
                    and solved_evals >= cfg.train.early_stop_patience
                ):
                    stopped_early = True
                    actual_steps = step
                    print(f"[early-stop] validation solved for {solved_evals} evaluations")
                    break

        if episode_length > 0:
            episode += 1
            train_writer.writerow(
                {
                    "step": actual_steps,
                    "episode": episode,
                    "episode_return": _format(episode_return),
                    "episode_length": episode_length,
                    "epsilon": _format(epsilon_by_step(actual_steps - 1, cfg.exploration)),
                    "loss": _format(loss_sum / update_count if update_count else None),
                    "mean_q": _format(mean_q_sum / update_count if update_count else None),
                    "max_q": _format(max_q_last if update_count else None),
                    "grad_norm": _format(grad_norm_sum / update_count if update_count else None),
                    "reason": "none",
                }
            )

        online.eval()
        final_eval = evaluate_policy(
            eval_env,
            greedy_policy(online, device),
            episodes=cfg.eval.episodes,
            seed_base=cfg.eval.test_seed_base,
        )
        online.train()
        write_eval(final_eval, actual_steps, "test")

    _save_checkpoint(
        run_dir / "last.pt",
        online,
        target,
        optimizer,
        step=actual_steps,
        config_hash=config_sha256(cfg),
    )
    if not (run_dir / "best.pt").exists():
        _save_checkpoint(
            run_dir / "best.pt",
            online,
            target,
            optimizer,
            step=actual_steps,
            config_hash=config_sha256(cfg),
            eval_step=actual_steps,
            eval_mean_return=final_eval.stats.mean,
        )

    best_payload = torch.load(run_dir / "best.pt", map_location=device, weights_only=True)
    best_net = QNetwork(env.obs_dim, env.n_actions, cfg.agent.hidden_dim).to(device)
    best_net.load_state_dict(best_payload["online_state_dict"])
    best_net.eval()
    best_test_result = evaluate_policy(
        eval_env,
        greedy_policy(best_net, device),
        episodes=cfg.eval.episodes,
        seed_base=cfg.eval.test_seed_base,
    )
    write_json(
        run_dir / "eval_best.json",
        {
            "checkpoint": "best.pt",
            "stats": asdict(best_test_result.stats),
            "records": [
                {
                    "seed": record.seed,
                    "return": record.return_,
                    "length": record.length,
                    "reason": record.reason.value,
                    "terminated": record.terminated,
                    "truncated": record.truncated,
                }
                for record in best_test_result.records
            ],
        },
    )

    finished_at = utc_now()
    summary = {
        "final_eval": asdict(final_eval.stats),
        "best_eval": best_eval,
        "best_test": asdict(best_test_result.stats),
        "total_steps": actual_steps,
        "planned_steps": cfg.train.total_steps,
        "stopped_early": stopped_early,
        "duration_s": (finished_at - started_at).total_seconds(),
        "termination_counts": final_eval.stats.termination_counts,
    }
    write_json(run_dir / "summary.json", summary)
    write_json(
        metadata_path,
        collect_metadata(
            cfg,
            command=command_line(),
            started_at=started_at,
            finished_at=finished_at,
        ),
    )

    env.close()
    eval_env.close()
    print(
        f"[done] final mean={final_eval.stats.mean:.1f} "
        f"std={final_eval.stats.std:.1f} full={final_eval.stats.full_horizon_rate:.2f} "
        f"success={final_eval.stats.success_rate:.2f}"
    )
    return run_dir


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train Double DQN on CartPole.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--name", type=str, default=None)
    parser.add_argument("--total-steps", type=int, default=None)
    parser.add_argument("--eval-interval", type=int, default=None)
    parser.add_argument("--output-root", type=Path, default=Path("out"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    overrides = {
        key: value
        for key, value in {
            "seed": args.seed,
            "device": args.device,
            "name": args.name,
            "total_steps": args.total_steps,
            "eval_interval": args.eval_interval,
        }.items()
        if value is not None
    }
    if overrides:
        cfg = with_overrides(cfg, **overrides)
    train(cfg, output_root=args.output_root, force=args.force)


if __name__ == "__main__":
    main()

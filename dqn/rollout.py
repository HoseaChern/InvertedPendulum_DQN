"""Generic rollout and evaluation helpers.

These functions are policy-agnostic: DQN passes an argmax policy, while the
future parameter-tuning package can pass a controller rollout.  Keeping them
separate from ``dqn.agent`` is what makes the evaluation layer reusable.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from dqn.envs import EnvAdapter, TerminationReason

Policy = Callable[[np.ndarray], int]
CARTPOLE_MAX_STEPS = 500
SUCCESS_RETURN = 475.0


@dataclass(frozen=True)
class Transition:
    t: int
    obs: tuple[float, ...]
    action: int
    reward: float


@dataclass(frozen=True)
class EpisodeRecord:
    seed: int
    return_: float
    length: int
    reason: TerminationReason
    terminated: bool
    truncated: bool
    trajectory: tuple[Transition, ...] = ()


@dataclass(frozen=True)
class EvalStats:
    episodes: int
    mean: float
    std: float
    median: float
    minimum: float
    maximum: float
    full_horizon_rate: float
    success_rate: float
    termination_counts: dict[str, int]
    truncated_count: int


@dataclass(frozen=True)
class EvalResult:
    stats: EvalStats
    records: tuple[EpisodeRecord, ...]


def run_episode(
    env: EnvAdapter,
    policy: Policy,
    *,
    seed: int | None = None,
    collect_trajectory: bool = False,
) -> EpisodeRecord:
    obs = env.reset(seed=seed)
    total_return = 0.0
    trajectory: list[Transition] = []
    step = 0

    while True:
        action = int(policy(obs))
        result = env.step(action)
        if collect_trajectory:
            trajectory.append(
                Transition(
                    t=step,
                    obs=tuple(float(v) for v in obs),
                    action=action,
                    reward=result.reward,
                )
            )
        total_return += result.reward
        step += 1
        obs = result.obs
        if result.terminated or result.truncated:
            return EpisodeRecord(
                seed=-1 if seed is None else seed,
                return_=float(total_return),
                length=step,
                reason=result.reason,
                terminated=result.terminated,
                truncated=result.truncated,
                trajectory=tuple(trajectory),
            )


def evaluate_policy(
    env: EnvAdapter,
    policy: Policy,
    *,
    episodes: int,
    seed_base: int,
    collect_trajectory: bool = False,
) -> EvalResult:
    records = tuple(
        run_episode(
            env,
            policy,
            seed=seed_base + index,
            collect_trajectory=collect_trajectory,
        )
        for index in range(episodes)
    )
    return EvalResult(stats=summarize(records), records=records)


def summarize(records: tuple[EpisodeRecord, ...]) -> EvalStats:
    if not records:
        raise ValueError("cannot summarize an empty record set")

    returns = np.asarray([record.return_ for record in records], dtype=np.float64)
    lengths = np.asarray([record.length for record in records], dtype=np.float64)
    counts = {reason.value: 0 for reason in TerminationReason}
    truncated_count = 0
    for record in records:
        if record.terminated:
            counts[record.reason.value] += 1
        elif record.truncated:
            counts[TerminationReason.TIME_LIMIT.value] += 1
        if record.truncated:
            truncated_count += 1

    return EvalStats(
        episodes=len(records),
        mean=float(returns.mean()),
        std=float(returns.std()),
        median=float(np.median(returns)),
        minimum=float(returns.min()),
        maximum=float(returns.max()),
        full_horizon_rate=float(np.mean(lengths >= CARTPOLE_MAX_STEPS)),
        success_rate=float(np.mean(returns >= SUCCESS_RETURN)),
        termination_counts=counts,
        truncated_count=truncated_count,
    )

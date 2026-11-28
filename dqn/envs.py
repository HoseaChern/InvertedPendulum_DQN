"""Environment contract and CartPole adapter.

The adapter is the only place that knows about Gymnasium's ``terminated`` /
``truncated`` distinction and the physical thresholds used to classify a
failure.  The training code consumes ``StepResult`` and never touches
``env.unwrapped``.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Protocol

import gymnasium as gym
import numpy as np


class TerminationReason(StrEnum):
    ANGLE = "angle"
    POSITION = "position"
    ANGLE_AND_POSITION = "angle_and_position"
    TIME_LIMIT = "time_limit"
    NONE = "none"


@dataclass(frozen=True)
class StepResult:
    obs: np.ndarray
    reward: float
    terminated: bool
    truncated: bool
    reason: TerminationReason
    info: dict[str, Any]


class EnvAdapter(Protocol):
    obs_dim: int
    n_actions: int

    def reset(self, seed: int | None = None) -> np.ndarray: ...

    def step(self, action: int) -> StepResult: ...

    def close(self) -> None: ...


class CartPoleAdapter:
    """Gymnasium CartPole with explicit failure-reason classification."""

    def __init__(self, env_id: str = "CartPole-v1", env: gym.Env | None = None) -> None:
        self._env = env if env is not None else gym.make(env_id)
        self.obs_dim = int(self._env.observation_space.shape[0])
        self.n_actions = int(self._env.action_space.n)

    def reset(self, seed: int | None = None) -> np.ndarray:
        obs, _ = self._env.reset(seed=seed)
        return np.asarray(obs, dtype=np.float32)

    def step(self, action: int) -> StepResult:
        obs, reward, terminated, truncated, info = self._env.step(action)
        reason = self._classify(terminated=bool(terminated), truncated=bool(truncated))
        return StepResult(
            obs=np.asarray(obs, dtype=np.float32),
            reward=float(reward),
            terminated=bool(terminated),
            truncated=bool(truncated),
            reason=reason,
            info=dict(info),
        )

    def close(self) -> None:
        self._env.close()

    def _classify(self, *, terminated: bool, truncated: bool) -> TerminationReason:
        if not terminated:
            return TerminationReason.TIME_LIMIT if truncated else TerminationReason.NONE

        state = self._env.unwrapped.state
        if state is None:
            return TerminationReason.NONE

        x, _, theta, _ = state
        theta_limit = float(self._env.unwrapped.theta_threshold_radians)
        x_limit = float(self._env.unwrapped.x_threshold)
        angle = abs(float(theta)) > theta_limit
        position = abs(float(x)) > x_limit

        if angle and position:
            return TerminationReason.ANGLE_AND_POSITION
        if angle:
            return TerminationReason.ANGLE
        if position:
            return TerminationReason.POSITION
        return TerminationReason.NONE


def make_env(env_id: str = "CartPole-v1") -> CartPoleAdapter:
    return CartPoleAdapter(env_id)

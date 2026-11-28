"""Preallocated ring buffer for experience replay.

The buffer stores $(s, a, r, s', \text{terminated})$ as in docs/design.md
section 5.2.  ``truncated`` is deliberately absent: it changes episode
bookkeeping, not the bootstrap mask in equations (5) and (6).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class Batch:
    obs: torch.Tensor
    actions: torch.Tensor
    rewards: torch.Tensor
    next_obs: torch.Tensor
    terminated: torch.Tensor

    def to(self, device: torch.device | str) -> Batch:
        return Batch(
            obs=self.obs.to(device),
            actions=self.actions.to(device),
            rewards=self.rewards.to(device),
            next_obs=self.next_obs.to(device),
            terminated=self.terminated.to(device),
        )


class ReplayBuffer:
    def __init__(self, capacity: int, obs_dim: int) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        if obs_dim <= 0:
            raise ValueError("obs_dim must be positive")

        self._capacity = capacity
        self._obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self._next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self._actions = np.zeros(capacity, dtype=np.int64)
        self._rewards = np.zeros(capacity, dtype=np.float32)
        self._terminated = np.zeros(capacity, dtype=np.bool_)
        self._cursor = 0
        self._size = 0

    def push(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        terminated: bool,
    ) -> None:
        index = self._cursor
        self._obs[index] = obs
        self._next_obs[index] = next_obs
        self._actions[index] = action
        self._rewards[index] = reward
        self._terminated[index] = terminated
        self._cursor = (index + 1) % self._capacity
        self._size = min(self._size + 1, self._capacity)

    def sample(self, batch_size: int, rng: np.random.Generator) -> Batch:
        if self._size == 0:
            raise ValueError("cannot sample from an empty buffer")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        indices = rng.integers(0, self._size, size=batch_size)
        return Batch(
            obs=torch.from_numpy(self._obs[indices].copy()),
            actions=torch.from_numpy(self._actions[indices].copy()),
            rewards=torch.from_numpy(self._rewards[indices].copy()),
            next_obs=torch.from_numpy(self._next_obs[indices].copy()),
            terminated=torch.from_numpy(self._terminated[indices].copy()),
        )

    def __len__(self) -> int:
        return self._size

    @property
    def capacity(self) -> int:
        return self._capacity

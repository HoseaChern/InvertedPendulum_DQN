"""Q-network used in the DQN and Double DQN targets.

The network approximates $Q(s,a;\theta)$ of docs/design.md equation (4).  It is
deliberately small: one hidden layer is enough for the 4-dimensional CartPole
state and makes the formula-to-code mapping easy to inspect.
"""

from __future__ import annotations

import torch
from torch import nn


class QNetwork(nn.Module):
    def __init__(self, obs_dim: int = 4, n_actions: int = 2, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_actions),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Map observations with shape (B, obs_dim) to Q-values with shape (B, n_actions)."""
        return self.net(obs)

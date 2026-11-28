"""DQN 与 Double DQN 目标值使用的 Q 网络.

网络近似 docs/design.md 式 (4) 中的 $Q(s,a;\theta)$. 结构刻意保持小: 单隐藏层
足以处理 4 维 CartPole 状态, 也便于逐行检查公式与代码的对应关系.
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

"""Pure algorithm functions for DQN and Double DQN.

Each function maps to one equation in docs/design.md:
- ``epsilon_by_step`` and ``select_action``: equation (10)
- ``compute_target``: equations (5) and (6)
- ``optimize_model``: equations (7), (8) and (11)
- ``sync_target``: equation (9)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from dqn.buffer import Batch
from dqn.config import AgentConfig, ExplorationConfig
from dqn.model import QNetwork


@dataclass(frozen=True)
class LossStats:
    loss: float
    mean_q: float
    max_q: float
    grad_norm: float


def epsilon_by_step(step: int, cfg: ExplorationConfig) -> float:
    """Linear schedule from eps_start to eps_end over eps_decay_steps."""
    if step < 0:
        raise ValueError("step must be non-negative")
    if step >= cfg.eps_decay_steps:
        return cfg.eps_end
    fraction = step / cfg.eps_decay_steps
    return cfg.eps_start + fraction * (cfg.eps_end - cfg.eps_start)


def select_action(
    q_values: torch.Tensor,
    epsilon: float,
    rng: np.random.Generator,
) -> int:
    """Equation (10): uniform random action with probability epsilon."""
    if not 0.0 <= epsilon <= 1.0:
        raise ValueError("epsilon must be in [0, 1]")
    if q_values.ndim == 2 and q_values.shape[0] == 1:
        q_values = q_values.squeeze(0)
    if q_values.ndim != 1:
        raise ValueError("q_values must be 1-D or have shape (1, n_actions)")

    n_actions = int(q_values.numel())
    if rng.random() < epsilon:
        return int(rng.integers(0, n_actions))
    return int(torch.argmax(q_values).item())


def compute_target(
    reward: torch.Tensor,
    next_q_online: torch.Tensor,
    next_q_target: torch.Tensor,
    terminated: torch.Tensor,
    gamma: float,
    *,
    double_dqn: bool,
) -> torch.Tensor:
    """Build the TD target of equation (5) or (6), detached from the graph."""
    if next_q_online.shape != next_q_target.shape:
        raise ValueError("next_q_online and next_q_target must have the same shape")
    if next_q_online.ndim != 2:
        raise ValueError("Q tensors must have shape (batch, n_actions)")
    if reward.ndim != 1 or terminated.ndim != 1:
        raise ValueError("reward and terminated must be 1-D")
    if reward.shape[0] != next_q_online.shape[0]:
        raise ValueError("batch dimensions must agree")

    if double_dqn:
        next_actions = next_q_online.argmax(dim=1, keepdim=True)
        next_q = next_q_target.gather(1, next_actions).squeeze(1)
    else:
        next_q = next_q_target.max(dim=1).values

    bootstrap = 1.0 - terminated.to(dtype=next_q.dtype)
    target = reward.to(dtype=next_q.dtype) + gamma * bootstrap * next_q
    return target.detach()


def sync_target(online: QNetwork, target: QNetwork) -> None:
    """Equation (9): hard update of the target network."""
    target.load_state_dict(online.state_dict())


def optimize_model(
    batch: Batch,
    online: QNetwork,
    target: QNetwork,
    optimizer: torch.optim.Optimizer,
    cfg: AgentConfig,
) -> LossStats:
    """One gradient step on the Huber loss of equation (7)."""
    q_values = online(batch.obs).gather(1, batch.actions.unsqueeze(1)).squeeze(1)

    with torch.no_grad():
        next_q_online = online(batch.next_obs)
        next_q_target = target(batch.next_obs)
        td_target = compute_target(
            batch.rewards,
            next_q_online,
            next_q_target,
            batch.terminated,
            cfg.gamma,
            double_dqn=cfg.double_dqn,
        )

    loss = F.huber_loss(q_values, td_target, delta=cfg.huber_delta)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(online.parameters(), cfg.grad_clip_norm)
    optimizer.step()

    detached = q_values.detach()
    return LossStats(
        loss=float(loss.detach().item()),
        mean_q=float(detached.mean().item()),
        max_q=float(detached.max().item()),
        grad_norm=float(grad_norm.item()),
    )

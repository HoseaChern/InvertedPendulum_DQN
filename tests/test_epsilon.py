import numpy as np
import pytest
import torch

from dqn.config import ExplorationConfig
from dqn.core.agent import epsilon_by_step, select_action


def test_epsilon_endpoints() -> None:
    cfg = ExplorationConfig(eps_start=1.0, eps_end=0.01, eps_decay_steps=100)
    assert epsilon_by_step(0, cfg) == pytest.approx(1.0)
    assert epsilon_by_step(50, cfg) == pytest.approx(0.505)
    assert epsilon_by_step(100, cfg) == pytest.approx(0.01)
    assert epsilon_by_step(1000, cfg) == pytest.approx(0.01)


def test_greedy_action_is_argmax() -> None:
    q_values = torch.tensor([0.1, 2.0])
    action = select_action(q_values, epsilon=0.0, rng=np.random.default_rng(0))
    assert action == 1


def test_full_exploration_covers_actions() -> None:
    q_values = torch.tensor([0.0, 0.0])
    rng = np.random.default_rng(0)
    actions = {select_action(q_values, epsilon=1.0, rng=rng) for _ in range(50)}
    assert actions == {0, 1}


def test_batch_of_one_is_accepted() -> None:
    action = select_action(torch.tensor([[0.0, 5.0]]), epsilon=0.0, rng=np.random.default_rng(0))
    assert action == 1


def test_invalid_epsilon_is_rejected() -> None:
    with pytest.raises(ValueError, match="epsilon"):
        select_action(torch.zeros(2), epsilon=1.5, rng=np.random.default_rng(0))

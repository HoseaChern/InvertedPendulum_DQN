import pytest
import torch

from dqn.core.agent import compute_target


def _inputs():
    reward = torch.tensor([1.0, 1.0])
    next_q_online = torch.tensor([[1.0, 10.0], [5.0, 4.0]])
    next_q_target = torch.tensor([[2.0, 3.0], [7.0, 8.0]])
    return reward, next_q_online, next_q_target


def test_terminated_state_does_not_bootstrap() -> None:
    reward, next_q_online, next_q_target = _inputs()
    target = compute_target(
        reward,
        next_q_online,
        next_q_target,
        torch.tensor([True, False]),
        gamma=0.5,
        double_dqn=False,
    )
    # Row 0 is terminal: y = r. Row 1 bootstraps from max_a Q_target = 8.
    torch.testing.assert_close(target, torch.tensor([1.0, 5.0]))


def test_double_dqn_uses_online_action_and_target_value() -> None:
    reward, next_q_online, next_q_target = _inputs()
    target = compute_target(
        reward,
        next_q_online,
        next_q_target,
        torch.tensor([True, False]),
        gamma=0.5,
        double_dqn=True,
    )
    # Row 1: online argmax is 0, target value at 0 is 7 -> 1 + 0.5 * 7 = 4.5.
    torch.testing.assert_close(target, torch.tensor([1.0, 4.5]))


def test_vanilla_and_double_differ_when_networks_disagree() -> None:
    reward, next_q_online, next_q_target = _inputs()
    vanilla = compute_target(reward, next_q_online, next_q_target, torch.tensor([False, False]), 0.5, double_dqn=False)
    double = compute_target(reward, next_q_online, next_q_target, torch.tensor([False, False]), 0.5, double_dqn=True)
    assert not torch.allclose(vanilla, double)


def test_shape_mismatch_is_rejected() -> None:
    with pytest.raises(ValueError, match="shape"):
        compute_target(
            torch.ones(2),
            torch.ones(2, 2),
            torch.ones(2, 3),
            torch.zeros(2, dtype=torch.bool),
            0.99,
            double_dqn=True,
        )

from collections.abc import Iterator

import numpy as np
import pytest

from dqn.envs import CartPoleAdapter, TerminationReason


@pytest.fixture()
def adapter() -> Iterator[CartPoleAdapter]:
    env = CartPoleAdapter()
    yield env
    env.close()


def test_reset_contract(adapter: CartPoleAdapter) -> None:
    obs = adapter.reset(seed=0)
    assert obs.shape == (4,)
    assert obs.dtype == np.float32
    assert adapter.obs_dim == 4
    assert adapter.n_actions == 2


def test_angle_failure_reason(adapter: CartPoleAdapter) -> None:
    adapter.reset(seed=0)
    adapter._env.unwrapped.state = np.array([0.0, 0.0, 0.22, 0.0])
    result = adapter.step(0)
    assert result.terminated is True
    assert result.reason is TerminationReason.ANGLE


def test_position_failure_reason(adapter: CartPoleAdapter) -> None:
    adapter.reset(seed=0)
    adapter._env.unwrapped.state = np.array([2.5, 0.0, 0.0, 0.0])
    result = adapter.step(0)
    assert result.terminated is True
    assert result.reason is TerminationReason.POSITION


def test_simultaneous_failure_reason(adapter: CartPoleAdapter) -> None:
    adapter.reset(seed=0)
    adapter._env.unwrapped.state = np.array([2.5, 0.0, 0.22, 0.0])
    result = adapter.step(0)
    assert result.terminated is True
    assert result.reason is TerminationReason.ANGLE_AND_POSITION


def test_time_limit_is_truncation_not_termination(adapter: CartPoleAdapter) -> None:
    adapter.reset(seed=0)
    adapter._env.unwrapped.state = np.array([0.0, 0.0, 0.0, 0.0])
    adapter._env._elapsed_steps = adapter._env.spec.max_episode_steps - 1
    result = adapter.step(0)
    assert result.terminated is False
    assert result.truncated is True
    assert result.reason is TerminationReason.TIME_LIMIT

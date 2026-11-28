"""Contract tests for the CartPole-v1 environment.

These tests pin the facts that the design depends on:
observation layout, action space, terminal-step reward, and the distinction
between MDP termination and time-limit truncation.
"""

import gymnasium as gym
import numpy as np


def test_observation_and_action_space() -> None:
    env = gym.make("CartPole-v1")
    obs, info = env.reset(seed=0)

    assert obs.shape == (4,)
    assert env.action_space == gym.spaces.Discrete(2)
    assert env.spec is not None
    assert env.spec.max_episode_steps == 500
    assert isinstance(info, dict)

    env.close()


def test_reset_is_reproducible_under_seed() -> None:
    env = gym.make("CartPole-v1")
    first, _ = env.reset(seed=0)
    second, _ = env.reset(seed=0)
    np.testing.assert_array_equal(first, second)
    env.close()


def test_angle_violation_is_termination_with_reward_one() -> None:
    env = gym.make("CartPole-v1")
    env.reset(seed=0)
    # Place the pole just beyond the 12 degree limit, cart at rest.
    env.unwrapped.state = np.array([0.0, 0.0, 0.22, 0.0], dtype=np.float64)
    _, reward, terminated, truncated, _ = env.step(0)

    assert terminated is True
    assert truncated is False
    assert reward == 1.0
    env.close()


def test_time_limit_is_truncation_not_termination() -> None:
    env = gym.make("CartPole-v1")
    env.reset(seed=0)
    env.unwrapped.state = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    # TimeLimit wraps the environment; place the counter one step before the limit.
    env._elapsed_steps = env.spec.max_episode_steps - 1  # type: ignore[attr-defined]
    _, _, terminated, truncated, _ = env.step(0)

    assert terminated is False
    assert truncated is True
    env.close()

import numpy as np
import pytest
import torch

from dqn.core.buffer import ReplayBuffer


def test_push_and_sample_shapes() -> None:
    buffer = ReplayBuffer(capacity=10, obs_dim=4)
    for i in range(5):
        buffer.push(
            np.full(4, i, dtype=np.float32),
            action=i % 2,
            reward=1.0,
            next_obs=np.full(4, i + 1, dtype=np.float32),
            terminated=False,
        )

    batch = buffer.sample(batch_size=8, rng=np.random.default_rng(0))
    assert len(buffer) == 5
    assert batch.obs.shape == (8, 4)
    assert batch.next_obs.shape == (8, 4)
    assert batch.actions.shape == (8,)
    assert batch.rewards.shape == (8,)
    assert batch.terminated.shape == (8,)
    assert batch.obs.dtype == torch.float32
    assert batch.actions.dtype == torch.int64
    assert batch.terminated.dtype == torch.bool


def test_capacity_wraps_and_keeps_newest() -> None:
    buffer = ReplayBuffer(capacity=3, obs_dim=1)
    for i in range(5):
        buffer.push(
            np.array([i], dtype=np.float32),
            action=0,
            reward=float(i),
            next_obs=np.array([i + 1], dtype=np.float32),
            terminated=False,
        )

    assert len(buffer) == 3
    assert set(buffer._obs[:, 0].tolist()) == {2.0, 3.0, 4.0}


def test_terminated_is_preserved() -> None:
    buffer = ReplayBuffer(capacity=4, obs_dim=1)
    buffer.push(np.zeros(1), 0, 1.0, np.zeros(1), True)
    batch = buffer.sample(batch_size=4, rng=np.random.default_rng(1))
    assert bool(batch.terminated.all())


def test_empty_buffer_rejects_sampling() -> None:
    buffer = ReplayBuffer(capacity=4, obs_dim=1)
    with pytest.raises(ValueError, match="empty"):
        buffer.sample(batch_size=2, rng=np.random.default_rng(0))

import torch

from dqn.core.model import QNetwork


def test_output_shape() -> None:
    net = QNetwork(obs_dim=4, n_actions=2, hidden_dim=32)
    out = net(torch.zeros(8, 4))
    assert out.shape == (8, 2)
    assert out.dtype == torch.float32

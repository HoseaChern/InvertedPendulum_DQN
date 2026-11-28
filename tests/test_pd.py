import numpy as np

from baselines.pd import PDGains, evaluate_pd


def test_pd_action_sign() -> None:
    gains = PDGains(kp_theta=1.0, kd_theta=0.0, kp_x=0.0, kd_x=0.0)
    assert gains.act(np.array([0.0, 0.0, 0.1, 0.0], dtype=np.float32)) == 1
    assert gains.act(np.array([0.0, 0.0, -0.1, 0.0], dtype=np.float32)) == 0


def test_pd_baseline_reaches_full_episode() -> None:
    gains = PDGains(kp_theta=1.0, kd_theta=0.1, kp_x=0.05, kd_x=0.05)
    result = evaluate_pd(gains, episodes=5, seed_base=10000)
    assert result.stats.episodes == 5
    assert result.stats.mean == 500.0

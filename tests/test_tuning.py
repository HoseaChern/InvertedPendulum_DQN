import pytest

from tuning.backend import ControlCommand, Observation
from tuning.cost import CostWeights, rollout_cost, sample_cost
from tuning.params import GAIN_ORDER, FishBotGains


class DummyBackend:
    def __init__(self) -> None:
        self.gains: FishBotGains | None = None
        self.closed = False

    def configure(self, gains: FishBotGains) -> None:
        self.gains = gains

    def reset(self, seed: int | None = None) -> Observation:
        return Observation(theta_deg=0.0, omega_pitch_dps=0.0, omega_z_dps=0.0, speed_mm_s=0.0)

    def step(self, command: ControlCommand) -> Observation:
        return Observation(
            theta_deg=1.0,
            omega_pitch_dps=2.0,
            omega_z_dps=0.0,
            speed_mm_s=command.linear_mps * 1000.0,
            pwm_left=10.0,
            pwm_right=-10.0,
        )

    def close(self) -> None:
        self.closed = True


def test_gain_vector_roundtrip() -> None:
    gains = FishBotGains()
    assert FishBotGains.from_vector(gains.as_vector()) == gains
    assert len(GAIN_ORDER) == 6


def test_invalid_gain_is_rejected() -> None:
    with pytest.raises(ValueError, match="turn_kp"):
        FishBotGains(turn_kp=0.0)


def test_sample_cost_is_zero_on_reference() -> None:
    observation = Observation(theta_deg=0.0, omega_pitch_dps=0.0, omega_z_dps=0.0, speed_mm_s=100.0)
    assert sample_cost(observation, 100.0, CostWeights()) == pytest.approx(0.0)


def test_rollout_cost_uses_backend_and_penalizes_fall() -> None:
    backend = DummyBackend()
    cost = rollout_cost(
        backend,
        FishBotGains(),
        ControlCommand(linear_mps=0.1),
        steps=5,
        weights=CostWeights(),
    )
    assert backend.gains == FishBotGains()
    assert cost > 0.0

"""Rollout cost for gain tuning, equation (12) of docs/fishbot-extension.md."""

from __future__ import annotations

from dataclasses import dataclass

from tuning.backend import ControlCommand, Observation, PlantBackend
from tuning.params import FishBotGains


@dataclass(frozen=True)
class CostWeights:
    theta: float = 1.0
    theta_rate: float = 0.01
    speed: float = 1.0
    control: float = 0.01
    fall: float = 1000.0

    def __post_init__(self) -> None:
        for name in ("theta", "theta_rate", "speed", "control", "fall"):
            if getattr(self, name) < 0.0:
                raise ValueError(f"{name} weight must be non-negative")


def sample_cost(observation: Observation, reference_speed_mm_s: float, weights: CostWeights) -> float:
    speed_error = observation.speed_mm_s - reference_speed_mm_s
    control = 0.5 * (abs(observation.pwm_left) + abs(observation.pwm_right)) / 100.0
    return (
        weights.theta * observation.theta_deg**2
        + weights.theta_rate * observation.omega_pitch_dps**2
        + weights.speed * speed_error**2
        + weights.control * control**2
    )


def rollout_cost(
    backend: PlantBackend,
    gains: FishBotGains,
    command: ControlCommand,
    *,
    steps: int,
    weights: CostWeights | None = None,
    seed: int | None = None,
) -> float:
    """Mean stage cost plus a fall penalty, equation (12)."""
    if steps <= 0:
        raise ValueError("steps must be positive")
    weights = weights or CostWeights()
    backend.configure(gains)
    observation = backend.reset(seed=seed)
    total = 0.0
    fallen = False
    for _ in range(steps):
        observation = backend.step(command)
        total += sample_cost(observation, command.linear_mps * 1000.0, weights)
        if observation.fallen:
            fallen = True
            break
    mean_cost = total / steps
    return mean_cost + (weights.fall if fallen else 0.0)

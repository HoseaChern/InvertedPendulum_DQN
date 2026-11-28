"""Controller backend contract for the two-wheel balancing car.

A backend owns the plant and the fixed control law.  The tuner supplies gains,
reference commands and reads observations; it does not implement the 200 Hz
loop.  Simulated and hardware-in-the-loop backends implement the same protocol.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from tuning.params import FishBotGains


@dataclass(frozen=True)
class ControlCommand:
    linear_mps: float = 0.0
    angular_rps: float = 0.0


@dataclass(frozen=True)
class Observation:
    theta_deg: float
    omega_pitch_dps: float
    omega_z_dps: float
    speed_mm_s: float
    pwm_left: float = 0.0
    pwm_right: float = 0.0
    fallen: bool = False


class PlantBackend(Protocol):
    def configure(self, gains: FishBotGains) -> None: ...

    def reset(self, seed: int | None = None) -> Observation: ...

    def step(self, command: ControlCommand) -> Observation: ...

    def close(self) -> None: ...

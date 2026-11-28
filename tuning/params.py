"""FishBot gain vector and its bounds.

The fields and units mirror ``FishBotCtrl_ESP32/include/RobotConfig/config.example.h``.
This package is not imported by ``dqn``; it exists so that a future tuner starts
from the real firmware parameters instead of an invented abstraction.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields

GAIN_ORDER = (
    "upright_kp",
    "upright_kd",
    "speed_kp",
    "speed_ki",
    "turn_kp",
    "turn_kd",
)


@dataclass(frozen=True)
class FishBotGains:
    upright_kp: float = 13.125
    upright_kd: float = 1.03125
    speed_kp: float = 0.05
    speed_ki: float = 0.00025
    turn_kp: float = 1.0
    turn_kd: float = 0.6
    speed_output_limit_deg: float = 10.0
    upright_pwm_limit: float = 100.0
    turn_pwm_limit: float = 60.0

    def __post_init__(self) -> None:
        if self.upright_kp <= 0.0:
            raise ValueError("upright_kp must be positive")
        if self.upright_kd < 0.0:
            raise ValueError("upright_kd must be non-negative")
        if self.speed_kp < 0.0 or self.speed_ki < 0.0:
            raise ValueError("speed gains must be non-negative")
        if self.turn_kp <= 0.0:
            raise ValueError("turn_kp must be positive; it appears in theta_cmd")
        if self.turn_kd < 0.0:
            raise ValueError("turn_kd must be non-negative")
        for name in ("speed_output_limit_deg", "upright_pwm_limit", "turn_pwm_limit"):
            if getattr(self, name) <= 0.0:
                raise ValueError(f"{name} must be positive")

    def as_vector(self) -> tuple[float, ...]:
        return tuple(float(getattr(self, name)) for name in GAIN_ORDER)

    @classmethod
    def from_vector(cls, vector: tuple[float, ...] | list[float]) -> FishBotGains:
        if len(vector) != len(GAIN_ORDER):
            raise ValueError(f"expected {len(GAIN_ORDER)} gains, got {len(vector)}")
        values = dict(zip(GAIN_ORDER, (float(value) for value in vector), strict=True))
        return cls(**values)

    def to_dict(self) -> dict[str, float]:
        return asdict(self)

    @classmethod
    def field_names(cls) -> tuple[str, ...]:
        return tuple(field.name for field in fields(cls))

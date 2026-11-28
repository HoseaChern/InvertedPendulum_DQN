"""双驱平衡车的控制器后端契约.

后端持有被控对象与固定控制律. 调参器提供增益与参考指令, 读取观测; 它不实现
200 Hz 控制循环. 仿真与硬件在环后端实现同一协议.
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

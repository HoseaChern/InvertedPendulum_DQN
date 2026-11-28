# 双驱车参数自整定接口

本包为非主线扩展, `dqn/` 不导入它. 它只固定未来参数自整定所需的字段、代价与后端协议, 不包含仿真器、固件修改或硬件在环实现.

## 文件

| 文件 | 职责 |
|---|---|
| `params.py` | `FishBotGains`, 字段与单位对齐固件 `config.example.h` |
| `backend.py` | `PlantBackend`, `ControlCommand`, `Observation` |
| `cost.py` | 式 (12) 的 rollout 代价 |

## 固件对应

| 本包字段 | 固件符号 | 单位 |
|---|---|---|
| `upright_kp` | `UPRIGHT_KP` | PWM/deg |
| `upright_kd` | `UPRIGHT_KD` | PWM/(deg/s) |
| `speed_kp` | `SPEED_KP` | deg/(mm/s) |
| `speed_ki` | `SPEED_KI` | deg/(mm/s) |
| `turn_kp` | `TURN_KP` | PWM/deg |
| `turn_kd` | `TURN_KD` | PWM/(deg/s) |
| `speed_output_limit_deg` | `SPEED_OUTPUT_LIMIT` | deg |
| `upright_pwm_limit` | `UPRIGHT_PWM_LIMIT` | PWM |
| `turn_pwm_limit` | `TURN_PWM_LIMIT` | PWM |

`UPRIGHT_KI` 与 `TURN_KI` 在固件中为占位, 不作为自由变量.

## 接入顺序

1. 固件增加运行期增益写入接口, 写入前做范围校验.
2. 固件增加姿态遥测: `theta`, `omega_pitch`, `omega_z`, `speed`.
3. 实现 `PlantBackend` 的仿真后端, 用阶跃响应与固件实测对照.
4. 在仿真中运行 CMA-ES, 硬件上只做小范围验证.
5. 每轮试参记录固件 commit、参数、轨迹、代价与安全事件.

## 安全边界

调参器不得绕过 8 deg 起控、45 deg 停机、PWM 限幅与 200 Hz 周期. 后端实现必须在 `fallen=True` 时立即停止 rollout, 并保留现场.

## 与 DQN 主线的复用边界

可复用配置、种子、rollout 统计、日志与绘图骨架; 不复用 Q 网络、回放、TD 目标与 $\varepsilon$-贪心. 离散 DQN 不是增益优化器.

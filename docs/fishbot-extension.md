# 双驱平衡车参数自整定: 接口与方案

本文记录 `~/Documents/PlatformIO_project/FishBotCtrl_ESP32` 的真实控制律、参数与接口缺口, 并给出路线、延迟分析与阶段计划. 对应远程仓库为 `https://github.com/HoseaChern/YuxiangROS-PIO-learning`, 分析提交为 `595b292`. 该扩展不被 `dqn/` 导入, 不进入本次作业验收; 其作用是让未来的参数自整定代码从一开始就对接实际固件, 而不是虚构一个不存在的接口.

## 1. 固件事实

`src/main.cpp` 的 `balance_task` 以 `BALANCE_PERIOD_MS = 5` 固定节拍运行, 即 200 Hz. 控制律为三环串级:

$$
u_v=K_p^v(v_{\text{set}}-v)+K_i^v\sum(v_{\text{set}}-v),\qquad
\theta_{\text{ref}}=\theta_0-u_v, \tag{1}
$$

$$
u_\theta=K_p^\theta(\theta_{\text{ref}}-\theta)-K_d^\theta\dot{\theta},\qquad
u_\psi=K_p^\psi\theta_{\text{cmd}}+K_d^\psi\dot{\psi}, \tag{2}
$$

$$
u_L=u_\theta+u_\psi,\qquad u_R=u_\theta-u_\psi. \tag{3}
$$

其中 $u_v$ 为速度环输出, 单位 deg; $u_\theta$ 为直立环输出, 单位 PWM; $u_\psi$ 为转向环输出, 单位 PWM. 速度环为 PI, 直立环为纯 PD, 转向环为 PI 形式但积分项恒为零. 速度环输出经 `int16_t` 四舍五入, 分辨率为 1 deg.

安全边界:

| 项 | 值 | 出处 |
|---|---|---|
| 控制周期 | 5 ms | `BALANCE_PERIOD_MS` |
| 速度环输出限幅 | $\pm10$ deg | `SPEED_OUTPUT_LIMIT` |
| 直立环输出限幅 | $\pm100$ PWM | `UPRIGHT_PWM_LIMIT` |
| 转向环输出限幅 | $\pm60$ PWM | `TURN_PWM_LIMIT` |
| 起控角 | 8 deg | `UPRIGHT_ARM_ANGLE_DEG` |
| 倒地保护角 | 45 deg | `UPRIGHT_FALL_ANGLE_DEG` |
| 指令线速度限幅 | 300 mm/s | `CMD_MAX_LINEAR_MM_S` |
| 指令角速度限幅 | 150 deg/s | `CMD_MAX_ANGULAR_DEG_S` |

## 2. 参数表

固件参数位于 `include/RobotConfig/config.example.h`, 均为编译期常量:

| 固件符号 | 含义 | 单位 | 当前值 |
|---|---|---|---|
| `UPRIGHT_KP` | 直立环比例 | PWM/deg | 13.125 |
| `UPRIGHT_KI` | 直立环积分, 库层强制为 0 | - | 0 |
| `UPRIGHT_KD` | 直立环微分 | PWM/(deg/s) | 1.03125 |
| `SPEED_KP` | 速度环比例 | deg/(mm/s) | 0.05 |
| `SPEED_KI` | 速度环积分 | deg/(mm/s) | 0.00025 |
| `SPEED_OUTPUT_LIMIT` | 速度环输出限幅 | deg | 10 |
| `TURN_KP` | 转向环比例 | PWM/deg | 1.0 |
| `TURN_KD` | 转向环阻尼 | PWM/(deg/s) | 0.6 |
| `TURN_PWM_LIMIT` | 转向环输出限幅 | PWM | 60 |

`UPRIGHT_KI` 与 `TURN_KI` 在固件中为占位, 不参与控制; 参数自整定不应把它们当作自由变量.

## 3. 实际接口

| 接口 | 方向 | 内容 |
|---|---|---|
| `/cmd_vel` | 上位机 -> 固件 | `linear.x` (m/s), `angular.z` (rad/s) |
| `/balance_enable` | 上位机 -> 固件 | `std_msgs/Bool`, 请求武装或解除 |
| `/odom` | 固件 -> 上位机 | `nav_msgs/Odometry`, 20 Hz |
| 串口 | 固件 -> 上位机 | 10 Hz 文本: `theta`, `omega`, `omega_z`, `speed`, `pwm_L`, `pwm_R` 等 |

没有 `/imu` 或姿态话题, 没有运行期增益写入接口. 当前调参流程需要修改 `config.example.h` 后重新编译烧录.

## 4. 预留接口

`tuning/` 为非主线包, 不被 `dqn/` 导入:

```text
tuning/
├── params.py     # FishBotGains, 与固件字段一一对应
├── cost.py       # 式 (4)
├── backend.py    # PlantBackend: reset / step / observe
└── README.md     # 固件缺口、接入顺序、安全边界
```

```python
@dataclass(frozen=True)
class FishBotGains:
    upright_kp: float
    upright_kd: float
    speed_kp: float
    speed_ki: float
    turn_kp: float
    turn_kd: float
    speed_output_limit_deg: float = 10.0
    turn_pwm_limit: float = 60.0
```

`PlantBackend` 的最小契约:

```python
class PlantBackend(Protocol):
    def reset(self, seed: int | None = None) -> None: ...
    def step(self, command: ControlCommand) -> Observation: ...
    def close(self) -> None: ...
```

`ControlCommand` 对应 `/cmd_vel` 的线速度与角速度; `Observation` 至少包含 `theta`, `omega_pitch`, `omega_z`, `speed`, 可选 `pwm_left`, `pwm_right`. 该契约与 CartPole 的 `EnvAdapter` 结构相似, 但不共享类, 避免把离散动作语义带入连续控制.

## 5. 代价函数

参数自整定的目标是

$$
J(\rho)=\frac{1}{T}\sum_{t=1}^{T}
\left(w_\theta\theta_t^2+w_{\dot\theta}\dot{\theta}_t^2
+w_v(v_t-v_t^{\text{ref}})^2+w_u u_t^2\right)
+w_f\mathbb{1}[\text{fall}], \tag{4}
$$

其中 $\rho=(K_p^\theta,K_d^\theta,K_p^v,K_i^v,K_p^\psi,K_d^\psi)$. 权重 $w_\theta,w_{\dot\theta},w_v,w_u,w_f$ 是设计变量, 需在实验文档中给出依据; 初值可取归一化量纲, 使各项在标称轨迹上同量级.

## 6. 优化器选择

| 方案 | 适用条件 | 代价 |
|---|---|---|
| CMA-ES | 连续参数、无梯度、对噪声稳健 | 样本量较大; 适合仿真 |
| 贝叶斯优化 | 硬件试次昂贵、参数维数低 | 串行采样, 实现复杂 |
| 连续动作 RL (SAC) | 需要在线调整增益, 且已有仿真与参数写入 | 二期可选, 需要额外算法与仿真 |
| 离散 DQN | 不适用 | 动作是离散力矩, 不是增益 |

首选 CMA-ES; 硬件阶段可换贝叶斯优化. 不把离散 DQN 当作增益优化器.

## 7. 接入缺口与顺序

1. 固件侧增加运行期增益写入接口: 串口命令或 micro-ROS 服务; 写入前做范围校验, 写入后打印旧值与新值.
2. 固件侧增加姿态遥测: `theta`, `omega_pitch`, `omega_z`, `speed`; 优先用 micro-ROS 话题, 串口作为后备.
3. 建立简化被控对象模型: 一级倒立摆加轮速环节, 用阶跃响应与固件实测对照; 模型误差进入代价函数与安全边界.
4. 先仿真后硬件: 仿真中完成 CMA-ES 搜索, 硬件上只做小范围验证; 每轮试参必须受 8 deg 起控、45 deg 停机、PWM 限幅约束.
5. 记录每次试参的固件 commit、参数、轨迹、代价与安全事件; 失败样本保留, 不删除现场.

在上述 1 与 2 完成前, 本文只提供接口契约, 不承诺可直接上机调参. 这是当前固件的真实限制, 不是实现遗漏.

## 8. 与 DQN 仓库的复用边界

| 可复用 | 不可复用 |
|---|---|
| 配置解析与校验 | Q 网络与离散动作头 |
| 种子与产物 schema | 回放缓冲区与 TD 目标 |
| rollout 与评估统计 | $\varepsilon$-贪心 |
| 日志、检查点、绘图 | Double DQN 目标 |

因此 `tuning/` 只复用实验骨架, 不复用策略学习核心; 两包之间没有导入关系.

## 9. 路线对比与延迟分析

### 9.1 小角度模型

在 $|\theta|<15^\circ$ 内, 把车体与电机合并为

$$
\ddot{\theta}=a\theta+bu,\qquad a=\frac{mgl}{J}>0, \tag{5}
$$

其中 $m$ 为等效质量, $l$ 为质心到轮轴距离, $J$ 为绕轮轴转动惯量, $u$ 为归一化电机指令. 该模型只用于仿真与系统辨识的起点; 真实对象还包含轮速环、PWM 死区、摩擦与传感器噪声.

### 9.2 环路延迟

若控制环跨 WiFi 闭合, 等效纯延迟为 $e^{-sd}$, 相位滞后为

$$
\Delta\varphi(\omega)=\omega d. \tag{6}
$$

在剪切频率 $\omega_c$ 处, 相位裕度损失约为 $\omega_c d$. 取 $\omega_c\approx20\,\mathrm{rad/s}$, $d=50\,\mathrm{ms}$ 时损失约 $57^\circ$, 足以使原本 $45^\circ$ 至 $60^\circ$ 裕度的系统失稳. 该结论依赖 $\omega_c$ 与 RTT 分布的假设, 必须由阶段 0 实测替换, 不能直接作为验收判据.

### 9.3 两条路线

| 维度 | 路线一: 本地闭环 + 慢变量增益更新 | 路线二: 上位机策略进入控制环 |
|---|---|---|
| 环路位置 | ESP32 本地, 200 Hz | 跨 WiFi, 受 RTT 限制 |
| 链路流量 | 10 Hz 参数或目标状态 | 每拍控制量 |
| 延迟影响 | 不进入控制环 | 相位滞后与随机时变 |
| 马尔可夫性 | 保持 | 被随机延迟破坏, 近似 POMDP |
| 探索安全性 | PID 环与 MCU 限幅兜底 | 探索动作直达电机, 风险高 |
| 仿真要求 | 宏观响应 | 执行器非线性与延迟分布 |
| 可解释性 | 增益可读 | 黑盒 |

由式 (6) 的相位滞后与上表的马尔可夫性对比, 一期采用路线一. 路线二的变体 A (策略只输出目标状态, 直立环仍本地 200 Hz) 可作为二期; 变体 B (策略蒸馏到 ESP32 本地推理) 作为远期方向. 上位机算力不能缓解路线二的链路瓶颈.

## 10. 优化器与在线整定

一期采用 CMA-ES 或贝叶斯优化, 见第 6 节. 若一期仿真与运行期参数写入稳定, 可再评估 SAC 在线整定. SAC 的 MDP 为

$$
s_k=[\theta,\dot{\theta},v,\omega_z,e_v],\qquad
a_k=[\Delta K_p^\theta,\Delta K_d^\theta,\Delta K_p^v,\Delta K_i^v], \tag{7}
$$

$$
K_{k+1}=\mathrm{clip}(K_k+\eta a_k,K_{\min},K_{\max}). \tag{8}
$$

动作维数已去掉固件不可调的 $K_i^\theta$; 决策频率取 10 Hz, 与控制环 200 Hz 解耦. 在线 SAC 不进入一期验收, 只作为二期可选.

## 11. 分阶段计划

1. 阶段 0 (系统辨识): 采集阶跃响应与自由摆动衰减数据, 辨识 $a$、$b$、电机时间常数与轮速环响应; 实测 WiFi RTT 分布, 替换 9.2 节假设. 产物写入 `experiments/logs/<date>_fishbot_ident/`.
2. 阶段 1 (仿真): 在 Gymnasium 接口下建立简化倒立摆加轮速环节模型, 引入质量、质心、摩擦与延迟的域随机化; 用阶段 0 阶跃响应校验模型.
3. 阶段 2 (仿真整定): 以 `tuning/params.py` 的 6 个自由增益为决策变量, 用 `tuning/cost.py` 的式 (4) 计算 rollout 代价; 先 CMA-ES, 再在最优附近局部扫描.
4. 阶段 3 (实物小范围验证): 固件增加运行期增益写入与姿态遥测; 从仿真最优参数出发小步长验证; 每轮记录固件 commit、参数、轨迹与安全事件.
5. 阶段 4 (可选二期): SAC 在线整定或变体 A 分层端到端. 该阶段不纳入当前仓库验收.

## 12. 待实测假设

1. $\omega_c\approx20\,\mathrm{rad/s}$ 与 RTT 分布.
2. 小角度模型在 $15^\circ$ 之外的适用范围.
3. `rclc_parameter` 在当前 micro-ROS 配置下是否可用; 若不可用, 改用自定义 `Float64MultiArray` 话题.
4. 电机死区、PWM 非线性与 IMU 零偏对代价函数的影响.
5. 仿真到实物的参数迁移误差是否在安全边界内.

这些假设未验证前, 不得写入验收判据或对外结论.

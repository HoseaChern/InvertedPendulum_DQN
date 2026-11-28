# 设计: 模型、算法与接口

## 1. 范围

本文回答三个问题: CartPole 与 DQN 的数学模型是什么; 代码如何逐项对应公式; 训练、评估与未来扩展的接口边界在哪里. 训练配方与实测数值见 `docs/experiments.md`, 命令见 `docs/reproduction.md`.

## 2. CartPole 动力学

状态为

$$
s=[x,\ \dot{x},\ \theta,\ \dot{\theta}]^\top,
$$

其中 $x$ 为小车位置, $\theta$ 为杆相对竖直向上方向的夹角. 记小车质量 $M_c=1.0$, 杆质量 $m_p=0.1$, 杆半长 $l=0.5$, 重力 $g=9.8$, 动作对应固定力 $F=\pm10$. 环境按显式欧拉法以 $\Delta t=0.02\ \mathrm{s}$ 推进 [7]:

$$
\ddot{\theta}=
\frac{g\sin\theta-\cos\theta\left[\dfrac{F+m_p l\dot{\theta}^2\sin\theta}{M_c+m_p}\right]}
{l\left(\dfrac{4}{3}-\dfrac{m_p\cos^2\theta}{M_c+m_p}\right)}, \tag{1}
$$

$$
\ddot{x}=\frac{F+m_p l\left(\dot{\theta}^2\sin\theta-\ddot{\theta}\cos\theta\right)}{M_c+m_p}. \tag{2}
$$

终止条件为 $|\theta|>0.20944\ \mathrm{rad}$ 或 $|x|>2.4$; 达到 500 步时由 `TimeLimit` 截断. 代码调用 `gymnasium` 环境, 不重复实现式 (1) 与 (2); 本节用于解释状态含义与终止边界.

## 3. MDP 与回报

MDP 为 $(\mathcal{S},\mathcal{A},P,r,\gamma)$, 其中 $\mathcal{S}\subset\mathbb{R}^4$, $\mathcal{A}=\{0,1\}$. 奖励 $r_t=1$ 对每个转移成立, 包含终止转移 [7]. 有限时域折扣回报为

$$
G_t=\sum_{k=0}^{T-t-1}\gamma^k r_{t+k+1},\qquad
G_t\le\sum_{k=0}^{499}\gamma^k=\frac{1-\gamma^{500}}{1-\gamma}. \tag{3}
$$

式 (3) 的上界是有限时域上界, 不是无限时域上界 $1/(1-\gamma)$. 因为每步奖励为 1, 回报等于回合长度; 最大化回报等价于最大化存活步数, 计数包含终止步.

MDP 与 $\varepsilon$-贪心的基本定义见 [3].

## 4. 贝尔曼最优方程与 DQN

动作价值函数满足

$$
Q^*(s,a)=\mathbb{E}_{s'\sim P}\left[r+\gamma\max_{a'}Q^*(s',a')\right]. \tag{4}
$$

DQN 用参数 $\theta$ 的网络 $Q(s,a;\theta)$ 近似 $Q^*$, 目标网络参数记为 $\theta^-$. 原生 DQN 的 TD 目标为

$$
y=r+\gamma(1-\text{terminated})\max_{a'}Q(s',a';\theta^-). \tag{5}
$$

Double DQN 把动作选择交给在线网络, 把动作评估交给目标网络 [5]:

$$
y=r+\gamma(1-\text{terminated})\,Q\!\left(s',\arg\max_{a'}Q(s',a';\theta);\theta^-\right). \tag{6}
$$

式 (5) 与式 (6) 的 $(1-\text{terminated})$ 因子只屏蔽 MDP 终止; `truncated=True` 且 `terminated=False` 时仍对下一状态自举, 因为时间截断不是任务失败. 该区别由 `tests/test_target.py` 固定.

## 5. 损失、回放、目标网络与探索

### 5.1 Huber 损失

$$
\mathcal{L}(\theta)=\mathbb{E}_{(s,a,r,s')\sim\mathcal{D}}\left[L_\delta\left(y,Q(s,a;\theta)\right)\right], \tag{7}
$$

$$
L_\delta(y,\hat y)=
\begin{cases}
\dfrac{1}{2}(y-\hat y)^2, & |y-\hat y|\le\delta,\\
\delta\left(|y-\hat y|-\dfrac{1}{2}\delta\right), & \text{otherwise}.
\end{cases} \tag{8}
$$

$\delta=1$ 与 DQN 原论文将 TD 误差截断到 $[-1,1]$ 的做法对应 [1, 10]. Huber 损失在误差较大时梯度有界, 降低离群转移对参数更新的影响.

### 5.2 经验回放

回放缓冲区 $\mathcal{D}$ 存储 $(s,a,r,s',\text{terminated})$, 不存 `truncated`. 采样时从 $\mathcal{D}$ 均匀抽取批量, 降低连续样本相关性 [4]. 训练前先以随机策略填充 `warmup_steps` 条转移, 再开始梯度更新.

### 5.3 目标网络

目标网络按固定步数同步:

$$
\theta^-\leftarrow\theta,\qquad \text{每 }C\text{ 步}. \tag{9}
$$

$C$ 过小会使目标随在线网络快速漂移, 失去稳定作用; $C$ 过大会使目标滞后于当前策略, 降低学习速度. 基线值与扫描范围见 `docs/experiments.md`.

### 5.4 $\varepsilon$-贪心

$$
a_t=
\begin{cases}
\text{uniform}(\mathcal{A}), & \text{以概率 }\varepsilon_t,\\
\arg\max_a Q(s_t,a;\theta), & \text{以概率 }1-\varepsilon_t.
\end{cases} \tag{10}
$$

$\varepsilon_t$ 在 $N_{\varepsilon}$ 步内从 $\varepsilon_0$ 线性衰减到 $\varepsilon_{\min}$; 评估时 $\varepsilon=0$. 随机数由 `numpy.random.Generator` 提供, 不修改全局随机状态.

### 5.5 梯度裁剪

$$
g\leftarrow g\cdot\min\left(1,\frac{c}{\|g\|_2}\right). \tag{11}
$$

裁剪范数 $c$ 是工程经验选择; 训练日志记录裁剪前的梯度范数分布, 用于判断是否过严或过松.

## 6. 公式与代码映射

| 概念 | 公式 | 代码 | 验收问题 |
|---|---|---|---|
| 有限时域回报 | 式 (3) | `rollout.py` 回合累计 | 终止步奖励为何计入回报? |
| 贝尔曼最优方程 | 式 (4) | `agent.py` 目标构造 | 终止状态为何不能自举? |
| 原生 DQN 目标 | 式 (5) | `compute_target(..., double_dqn=False)` | 目标网络何时同步? |
| Double DQN 目标 | 式 (6) | `compute_target(..., double_dqn=True)` | 动作选择与评估为何分离? |
| Huber 损失 | 式 (7), (8) | `optimize_model` | $\delta$ 如何影响梯度? |
| 目标网络 | 式 (9) | `sync_target` | $C$ 过小或过大分别导致什么? |
| $\varepsilon$-贪心 | 式 (10) | `epsilon_by_step`, `select_action` | 评估为何令 $\varepsilon=0$? |
| 梯度裁剪 | 式 (11) | `optimize_model` | 裁剪对目标值偏差有何影响? |

## 7. 系统架构

### 7.1 布局

仓库根即项目根, 使用 uv flat 布局; 不建立 `src/` 层, 不依赖父工程. 目录与依赖见 `docs/reproduction.md`.

### 7.2 模块职责

| 模块 | 职责 | 关键接口 |
|---|---|---|
| `dqn/config.py` | YAML 解析、默认值、校验、快照 | `load_config(path) -> Config` |
| `dqn/envs/adapter.py` | 环境契约与终止原因分类 | `EnvAdapter.reset(seed)`, `step(action) -> StepResult` |
| `dqn/core/buffer.py` | 预分配环形回放 | `push(...)`, `sample(batch_size, rng) -> Batch` |
| `dqn/core/model.py` | Q 网络 | `forward(obs: Tensor[B,4]) -> Tensor[B,2]` |
| `dqn/core/agent.py` | 纯函数算法核心 | `epsilon_by_step`, `select_action`, `compute_target`, `optimize_model`, `sync_target` |
| `dqn/training/rollout.py` | 通用回合执行与评估 | `run_episode`, `evaluate_policy` |
| `dqn/training/train.py` | 训练入口与产物写入 | `main()`, `train(config)` |
| `dqn/evaluation/evaluate.py` | 独立评估入口 | `main()`, `evaluate(run_dir, episodes)` |
| `dqn/evaluation/report.py` | 多种子汇总 | `collect`, `aggregate` |
| `dqn/evaluation/compare.py` | 多配置验证曲线对比 | `load_curve`, `plot_curves` |
| `dqn/evaluation/plot.py` | 曲线与轨迹图 | `plot_learning_curve`, `plot_trajectory`, `plot_q_stats` |
| `dqn/evaluation/animate.py` | 训练阶段对比动画 | `make_animation` |

### 7.3 环境适配器

`StepResult` 至少包含 `obs`, `reward`, `terminated`, `truncated`, `reason`. `reason` 为枚举: `angle`, `position`, `angle_and_position`, `time_limit`, `none`. 分类在 `envs.py` 内完成; 核心训练代码不访问 `env.unwrapped`.

```python
class EnvAdapter(Protocol):
    obs_dim: int
    n_actions: int

    def reset(self, seed: int | None = None) -> np.ndarray: ...
    def step(self, action: int) -> StepResult: ...
    def close(self) -> None: ...
```

终止原因分类规则: 若 `terminated` 为真, 读取最终状态, 按 $|\theta|$ 与 $|x|$ 是否越界分别置位; 两者同时越界记 `angle_and_position`; 若仅 `truncated` 为真, 记 `time_limit`; 否则记 `none`. `terminated` 与 `truncated` 可以同时为真, 此时两者都保留, 统计时分别计数.

### 7.4 算法核心的纯函数边界

`compute_target` 不持有网络, 接受已算好的下一状态 Q 值, 便于构造任意测试用例:

```python
def compute_target(
    reward: Tensor,
    next_q_online: Tensor,
    next_q_target: Tensor,
    terminated: Tensor,
    gamma: float,
    *,
    double_dqn: bool,
) -> Tensor: ...
```

`select_action` 接受 Q 值、$\varepsilon$ 与 `numpy.random.Generator`, 返回动作索引, 不修改全局随机状态. `optimize_model` 接收批量、在线网络、目标网络、优化器与配置, 返回损失、Q 统计与梯度范数.

### 7.5 数据流

```text
config.yaml
  -> Config
  -> EnvAdapter (CartPole)
  -> rollout: s_t -> a_t -> (r_t, s_{t+1}, terminated, truncated, reason)
  -> ReplayBuffer
  -> optimize_model: 式 (5)/(6)/(7)/(8)/(11)
  -> 周期评估: evaluate_policy
  -> train.csv, eval.csv, last.pt, best.pt, summary.json
```

训练与评估共享 `rollout.py` 与环境适配器, 但评估入口独立; 评估脚本只读取检查点与配置快照, 不恢复优化器状态.

验证集与测试集分离: 训练中每 10000 步用验证种子 `10000` 起的 20 回合选择 `best.pt`; 最终报告用测试种子 `20000` 起的 100 回合. 连续 3 次验证均值不低于 475 且已过 20000 步时早停. 早停只读取验证集, 测试集不参与任何选择.

### 7.6 PD 基线

`baselines/pd.py` 提供不含学习环节的经典对照:

$$
u=k_\theta\theta+k_{\dot\theta}\dot{\theta}+k_x x+k_{\dot x}\dot{x},\qquad
a=\mathbb{1}[u>0]. \tag{12}
$$

参数在验证种子集上确认后冻结, 只在测试种子集上评估. PD 不进入 `dqn/` 的导入图; 它的作用是给出"在 CartPole 上经典全状态反馈本身很容易"这一边界, 防止把 DQN 的 500 分误读为优于经典控制.

## 8. 产物设计

| 文件 | 内容 |
|---|---|
| `config.yaml` | 解析后的完整配置快照 |
| `metadata.json` | git commit 与 dirty 标志、Python/torch/gymnasium/numpy 版本、平台、设备、线程数、起止时间、命令、配置哈希 |
| `train.csv` | `step, episode, episode_return, episode_length, epsilon, loss, mean_q, max_q, grad_norm, reason` |
| `eval.csv` | `step, split, episode, seed, return, length, reason`; `split` 为 `validation` 或 `test` |
| `summary.json` | 最终测试统计 (`final_eval`)、最佳验证评估 (`best_eval`)、最佳检查点测试统计 (`best_test`)、实际步数、计划步数、是否早停、耗时 |
| `eval_best.json` | `best.pt` 在测试种子集上的逐回合记录与统计 |
| `eval.json` | 独立评估输出, 默认使用测试种子集 |
| `last.pt` | 最后一步的在线网络、目标网络、优化器、步数 |
| `best.pt` | 验证均值最高的检查点, 附验证步数 |
| `checkpoints/step_XXXXXX.pt` | 可选中间检查点, 由 `train.checkpoint_interval` 控制, 用于阶段动画 |

`metadata.json` 中的 `command` 与 `config_sha256` 用于回答"这条曲线由哪条命令、哪份配置生成". 产物 schema 与命令的唯一来源是 `docs/reproduction.md`.

## 9. 扩展边界

`dqn/` 只依赖 `gymnasium`、`numpy`、`pyyaml`、`torch`; 不导入 `tuning/`, 不依赖 ROS 或微控制器. 双驱车的真实字段与接入缺口见 `docs/fishbot-extension.md`. 该扩展为非主线, 不进入本次作业验收.

## 10. 已知限制

1. CartPole 是单轴、欠驱动、无摩擦的简化模型; 结论不直接迁移到双驱车的耦合动力学.
2. DQN 输出离散动作; 控制器增益自整定需要连续变量优化或连续动作 RL.
3. 475 是社区约定, 不是 Gymnasium 官方判据.
4. 默认 CPU 训练; 切换 CUDA 后不承诺逐位复现.
5. 网络与超参数规模小, 结论不适用于高维视觉任务.

## 11. 验收与风险

主验收判据:

1. 基线配置在 5 个训练种子上, 至少 3 个种子的 `best.pt` 在测试集 100 回合上的平均回报不低于 475.
2. 5 个种子的聚合均值不低于 475, 满程率不低于 0.8.
3. 所有种子结果全部报告, 不只报告最佳种子.
4. `ruff check`、`ruff format --check`、pytest 与 markdownlint 无差异.

风险与备选:

| 风险 | 触发条件 | 备选 |
|---|---|---|
| 训练高方差 | 同配置种子间最终回报差异大于 50 | 报告全部种子; 增加种子; 以中位数与满程率为主指标 |
| 灾难性遗忘 | 训练后期评估骤降 | 验证集早停; 同时报告 `best.pt` 与 `last.pt` |
| 终止/截断混淆 | 目标值在失败状态异常偏高 | `test_target.py` 覆盖四种组合 |
| 评估集泄漏 | 训练种子与评估种子重叠 | 验证种子 10000 起, 测试种子 20000 起 |
| 环境版本漂移 | `gymnasium` 升级后奖励或 API 变化 | `uv.lock` 锁定; 契约测试 |
| CPU/GPU 非确定性 | 同种子结果不同 | 默认 CPU; 记录线程数; CUDA 只报统计 |
| 双驱车接口与固件不符 | 参数字段或单位不一致 | 以 `FishBotCtrl_ESP32` 的 `config.example.h` 为准 |

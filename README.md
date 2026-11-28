# InvertedPendulum_DQN

[English](README_EN.md) | 中文

仓库: <https://github.com/HoseaChern/InvertedPendulum_DQN>

在 `gymnasium` 的 `CartPole-v1` 上从零实现 DQN, 交付可复现的训练、评估与报告素材. 代码以公式为主线: 每个算法模块对应贝尔曼最优方程、TD 目标、Huber 损失、经验回放与目标网络中的一项.

## 当前状态

核心实现、测试、训练与评估入口已完成, E0 至 E8 矩阵全部运行完成. E0 基线 5 个种子在新协议下全部达到测试集 100 回合均值 500; E1 关闭 Double DQN 也达标, 但 `max_q - mean_q` 与损失更大. E5 (目标同步 100) 最快达标, 40000 至 60000 步; E2 ($\gamma=0.95$) 的 `best.pt` 约 499, 但 `last.pt` 全部失败; E3 (学习率 $10^{-4}$) 仅 2/3 达标. PD 基线在相同测试集上也达到 500, 说明 CartPole 的经典全状态反馈本身很容易. 旧协议曾出现灾难性遗忘, 正式协议因此改为验证集与测试集分离并加入早停. 阶段动画见 `docs/figures/cartpole_stages.gif` 与 `.mp4`, LaTeX 报告见 `docs/report/report.pdf`.

已确认的环境事实:

| 项 | 值 | 依据 |
|---|---|---|
| 环境 | `CartPole-v1`, 最多 500 步 | `gymnasium 1.4.0` |
| 观测 | `float32`, 形状 `(4,)` | `tests/test_env_api.py` |
| 动作 | `Discrete(2)` | 同上 |
| 奖励 | 每步 `+1`, 包含终止步 | Gymnasium 文档与源码 |
| 工程布局 | flat 布局, 包目录 `dqn/` 位于仓库根 | `pyproject.toml` |

## 工程约定

- Python 3.12, 依赖由 `uv` 锁定, 全局启用 `hardlink` 以复用缓存.
- 运行依赖只含 `gymnasium`、`numpy`、`pyyaml`、`torch`; 绘图、测试与静态检查放入 `dev` 组.
- 不引入 `stable-baselines3`, 不引入 `pygame`; 算法核心保持可逐行映射到公式.
- 算法包 `dqn/` 与具体环境解耦; `CartPole` 仅通过环境适配器接入, 为后续双驱平衡车实验保留接口.
- 训练输出写入 `out/`, 归档结果写入 `experiments/logs/`, 二者职责分离.

## 目录

```text
InvertedPendulum_DQN/
├── pyproject.toml      uv 工程与工具配置
├── uv.lock             依赖锁定
├── dqn/                算法核心与命令行入口
│   ├── core/           Q 网络、回放、目标值与优化
│   ├── envs/           环境契约与 CartPole 适配器
│   ├── training/       训练循环与 rollout
│   └── evaluation/     评估、汇总、绘图与动画
├── baselines/          PD 经典控制基线
├── tuning/             双驱车参数自整定接口, 非主线
├── configs/            YAML 训练配置
├── tests/              公式级与环境契约测试
├── docs/               设计、复现、实验、报告与图
├── experiments/
│   ├── logs/           只读归档
│   └── run/            可变输出, 不入库
├── out/                检查点与训练日志, 不入库
└── LICENSE             Apache License 2.0
```

## 环境注意

本机 shell 注入了 ROS 2 的 `PYTHONPATH`, 其 pytest 插件会在导入 `yaml` 时失败. 运行测试时使用:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run pytest
```

该变量只影响 pytest 插件自动加载, 不影响项目依赖.

## 文档

从 `docs/index.md` 进入: 理论见 `docs/design.md`, 命令见 `docs/reproduction.md`, 数值见 `docs/experiments.md`, 双驱车接口、路线与参数自整定方案见 `docs/fishbot-extension.md`. LaTeX 报告见 `docs/report/report.tex`, 编译产物 `docs/report/report.pdf`.

## 许可

Apache License 2.0, 见 `LICENSE`.

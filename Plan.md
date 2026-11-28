# 计划书: CartPole 上的 Double DQN 控制

**状态**: 执行中; M0 至 M6 已完成, E0 至 E8 全部完成并归档, LaTeX 报告已编译; M7 文档冻结与最终 tag 待完成. **日期**: 2026-11-28. **仓库**: `/home/changli/Documents/InvertedPendulum_DQN`.

文档职责: 本文只负责目标、范围、里程碑与验收; 理论见 `docs/design.md`, 命令见 `docs/reproduction.md`, 数值与实验见 `docs/experiments.md`, 双驱车扩展见 `docs/fishbot-extension.md`, 引用见 `docs/references.md`.

## 1. 目标与验收

### 1.1 三层目标

| 层级 | 目标 | 判据 |
|---|---|---|
| 作业 | 完成倒立摆强化学习控制, 覆盖报告四项评分 | 第 6 节映射全部有产物 |
| 学术与工程 | 公式、代码、实验三者可追溯; 结果可复现; 有消融与统计 | 第 5 节里程碑验收 |
| 可迁移 | 策略学习层与环境解耦, 为双驱车参数自整定保留真实接口 | 第 5 节 M8 与 `docs/fishbot-extension.md` |

主线算法为 Double DQN [1, 5], 原生 DQN 作为消融对照. 选择 Double DQN 的理由是: 它只改变目标值中动作选择与评估的网络分工, 代码增量小, 却能直接展示 Q 值过估计及其修正, 同时覆盖"算法原理"与"调试过程"两项评分.

### 1.2 非目标

| 非目标 | 理由 |
|---|---|
| 超级马里奥 | 失败模式主要在视觉特征与稀疏奖励, 与本仓库的公式主线无关 |
| `stable-baselines3` 等封装库 | 会隐藏动作选择、回放采样、目标值构造与目标网络同步, 无法逐段对应算法 |
| 把 PID 嵌入 DQN 策略 | DQN 输出离散动作 Q 值, 不输出控制器增益; 插入控制层会破坏端到端映射 |
| `pygame` 实时渲染 | 训练与报告不依赖实时窗口; 轨迹图由观测数据绘制 |
| 在本仓库实现双驱车固件或调参器 | 双驱车位于 `~/Documents/PlatformIO_project/FishBotCtrl_ESP32`; 本仓库只保留接口契约 |
| 大规模超参数搜索 | 单机 CPU 预算内完成可解释的消融, 不追求 SOTA |

### 1.3 主验收判据

1. 基线配置在 5 个训练种子上运行, 至少 3 个种子的 `best.pt` 在测试种子集上的 100 回合平均回报不低于 475.
2. 5 个种子的聚合平均回报不低于 475, 且满程率不低于 0.8.
3. 所有种子结果全部报告, 不按结果挑选种子; `last.pt` 的结果同时报告, 用于展示灾难性遗忘.
4. `ruff check`、`ruff format --check`、pytest 与 markdownlint 无差异.

验证集与测试集分离: 训练中每 10000 步用验证种子 `10000` 起的 20 回合选择检查点; 最终报告用测试种子 `20000` 起的 100 回合. 连续 3 次验证均值不低于 475 且已过 20000 步时早停, 避免继续训练导致遗忘. 该协议在每次运行前固定, 不按测试结果回调.

475 是 OpenAI Gym 社区约定, 不是 Gymnasium 官方文档的判据 [7, 11]. 本计划把它定义为"100 回合平均回报"的操作阈值, 并在报告中注明来源与日期.

## 2. 范围与工程约束

| 项 | 约束 |
|---|---|
| 仓库 | 仓库根即项目根, 独立 uv 工程, 不依赖父工程 |
| 布局 | flat 布局, 包目录 `dqn/` 位于根 |
| Python | 3.12, `.python-version` 锁定 |
| 运行依赖 | `gymnasium`, `numpy`, `torch` |
| 开发依赖 | `matplotlib`, `pytest`, `ruff` |
| 默认设备 | CPU; CUDA 只作为可选加速, 不承诺逐位复现 |
| 输出 | `runs/` 与 `experiments/run/` 可变; `experiments/logs/` 只读归档 |
| 环境注意 | 本机 ROS `PYTHONPATH` 污染 pytest 插件, 测试需带 `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` |

依赖版本由 `uv.lock` 锁定; 不引入 `pygame`、`stable-baselines3`、`pandas`、`tensorboard`、`hydra`. 配置用标准库 `tomllib`, 命令行用 `argparse`, 日志用 `csv`.

## 3. 技术路线

1. 用 `EnvAdapter` 隔离环境差异, 终止原因由适配器分类; 核心训练代码不访问 `env.unwrapped`.
2. 用预分配环形回放、目标网络、Huber 损失与 $\varepsilon$-贪心实现 Double DQN; 原生 DQN 通过配置开关切换.
3. 用纯函数实现目标值、动作选择与优化步, 保证公式可单测; 网络前向在调用方完成.
4. 训练、评估、绘图三个入口独立; 评估只读检查点与配置快照, 保证可复现.
5. 产物包含配置快照、元数据、逐回合日志、检查点与汇总; 所有结果可按命令重放.
6. 双驱车接口只保留 `tuning/` 契约, 不被 `dqn/` 导入; 字段对齐真实固件, 不虚构运行链路.

理论、接口与数据流见 `docs/design.md`.

## 4. 实验设计

| 编号 | 配置差异 | 对照目的 | 种子数 |
|---|---|---|---|
| E0 | 基线, Double DQN 开启 | 主结果 | 5 |
| E1 | `double_dqn = false` | 过估计与稳定性 | 3 |
| E2 | $\gamma=0.95$ | 短视对回报上界的影响 | 3 |
| E3 | 学习率 $10^{-4}$ | 收敛速度与稳定性 | 3 |
| E4 | 学习率 $5\times10^{-4}$ | 学习率敏感性 | 3 |
| E5 | 目标同步 100 | 目标漂移 | 3 |
| E6 | 目标同步 1000 | 目标滞后 | 3 |
| E7 | $\varepsilon$ 衰减 5000 | 探索不足 | 3 |
| E8 | $\varepsilon$ 衰减 20000 | 探索过长 | 3 |

超参数基线、评估协议、统计方法与计算预算见 `docs/experiments.md`. 原则: 一次只改一个变量; 扫描 3 种子, 最终 5 种子; 评估种子与训练种子分离; 全部种子结果报告.

## 5. 里程碑

### M0 工程契约(已完成)

目标: 建立可运行的 uv flat 工程与最小测试基线.

步骤: 初始化 Git 与 `pyproject.toml`; 建立 `dqn/`、`tests/`、`configs/`、`experiments/`、`runs/`; 编写环境契约测试.

产物: `pyproject.toml`, `uv.lock`, `tests/test_env_api.py`, `README.md`.

验收: `uv sync --frozen` 成功; `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run pytest` 输出 4 passed; `ruff check` 与 `ruff format --check` 无差异.

注意: 不提交 `.venv`, `runs/`, `experiments/run/`.

### M1 环境适配器与配置

目标: 把环境差异隔离在适配器内, 配置可校验、可快照.

步骤: 实现 `EnvAdapter` 与 `CartPoleAdapter`; 实现终止原因分类; 实现 TOML 配置解析与校验.

产物: `dqn/envs.py`, `dqn/config.py`, `configs/base.toml`, `tests/test_envs.py`, `tests/test_config.py`.

验收: 测试断言 `reason` 四类分类正确; 非法配置抛出明确异常; pytest 全通过.

注意: 终止原因只由适配器提供; 不在核心训练代码中访问 `env.unwrapped`.

### M2 网络与回放

目标: 实现式 (7) 所需的函数近似与样本容器.

步骤: 实现 `QNetwork`; 实现预分配环形 `ReplayBuffer`; 编写形状、容量回绕、采样与终止标志测试.

产物: `dqn/model.py`, `dqn/buffer.py`, `tests/test_model.py`, `tests/test_buffer.py`.

验收: 输入 `(B,4)` 输出 `(B,2)`; 缓冲区超过容量后覆盖最旧样本; 采样字段形状与 dtype 正确.

注意: 缓冲区只存 `terminated`, 不存 `truncated`; 截断信息用于评估统计.

### M3 目标值、动作选择与优化步

目标: 把式 (5)、(6)、(10)、(11) 实现为可单测的纯函数.

步骤: 实现 `epsilon_by_step`、`select_action`; 实现 `compute_target`, 支持原生与 Double 两种模式; 实现 `optimize_model` 与 `sync_target`.

产物: `dqn/agent.py`, `tests/test_target.py`, `tests/test_epsilon.py`.

验收: `terminated=True` 时目标值等于 $r$; `terminated=False` 时目标值含 $\gamma$ 项; Double 模式下动作来自在线网络、评估来自目标网络; $\varepsilon=0$ 时动作等于 `argmax`.

注意: 目标值函数不持有网络; 网络前向在调用方完成.

### M4 训练循环与产物

目标: 跑通端到端训练, 产物完整, 可断点读取.

步骤: 实现 `run_episode` 与 `train`; 写入配置、元数据、逐回合日志、检查点与汇总; 固定训练、验证与测试种子; 实现验证集早停.

产物: `dqn/rollout.py`, `dqn/train.py`, 一次冒烟运行目录.

验收: 2000 步冒烟运行生成全部文件; 重新加载 `last.pt` 后网络输出一致; 相同配置与种子连续运行两次, 2000 步内日志一致; 验证集与测试集种子不重叠; 早停只读取验证集.

注意: 默认 CPU; CUDA 下不承诺逐位复现.

### M5 评估与绘图

目标: 独立复现最终评估, 生成报告所需图形.

步骤: 实现 `evaluate.py`; 实现学习曲线、轨迹图、Q 值统计图; 记录一回合的 $x(t)$、$\theta(t)$、动作与回报.

产物: `dqn/evaluate.py`, `dqn/report.py`, `dqn/plot.py`, `learning_curve.png`, `trajectory.png`, `q_stats.png`.

验收: 评估只依赖检查点与配置; 100 回合统计与 `summary.json` 一致; 图像在 Agg 后端生成且非空.

注意: 评估固定种子集; 同时报告 `best.pt` 与 `last.pt`.

### M6 消融实验与归档

目标: 完成第 4 节矩阵, 形成可核对的因果链.

步骤: 运行 E0 到 E8; 运行 PD 基线 (`baselines/pd.py`) 作为经典控制对照; 用 `dqn.report` 汇总 `best` 与 `last` 的测试结果; 绘制聚合曲线; 将定稿结果复制到 `experiments/logs/<date>_<tag>/`; 记录偏离.

产物: `runs.csv`, `aggregate.json`、聚合曲线、归档目录.

验收: 每组种子齐全; 汇总表含均值、标准差、满程率与终止原因; `best.pt` 与 `last.pt` 均在测试集上评估; PD 基线在相同测试种子集上评估; 至少三条"参数变化 -> 曲线变化 -> 公式解释"的因果链.

注意: 失败运行保留现场, 不删除日志.

### M7 报告、文档冻结与交付

目标: 把规划期文档冻结为长期框架, 完成报告素材.

步骤: 检查 `docs/` 六个文件的链接与语态; 删除 `Plan.md`; 生成公式-代码-截图映射表; 运行 lint 与测试; 打 annotated tag.

产物: `docs/`、报告、tag.

验收: 所有链接与锚点可达; lint 与测试通过; 报告四项评分均有对应文件与命令.

注意: 拆分时同步更新 README、代码注释与决策日志中的路径.

### M8 双驱车接口契约(非主线, 可选)

目标: 在不影响主线的前提下, 固定未来参数自整定所需的真实字段.

步骤: 建立 `tuning/params.py`, 对齐固件参数; 建立 `tuning/backend.py` 与 `tuning/cost.py`; 编写 `tuning/README.md`, 列出固件缺口与接入顺序.

产物: `tuning/` 四个文件, 不进入 `dqn/` 的导入图.

验收: `dqn/` 不导入 `tuning/`; 参数字段、单位、限幅与固件逐项对应; 文档明确当前固件缺少运行期增益写入与姿态遥测.

注意: 不实现仿真器、不修改 C++ 固件、不承诺硬件在环; 只固定接口与缺口.

## 6. 报告素材映射

| 评分项 | 分值 | 计划产物 | 关键证据 |
|---|---|---|---|
| 算法原理 | 35% | `docs/design.md` 式 (3) 到 (11), Double DQN 对比 | 公式与代码映射表、目标值单元测试 |
| 代码与算法对应 | 25% | `docs/design.md` 模块表、各模块开头截图 | `agent.py` 目标构造、`buffer.py` 采样、`train.py` 循环 |
| 调试与训练过程 | 25% | E0 到 E8 曲线、损失、Q 值、$\varepsilon$、终止原因 | 至少三条因果链、决策日志 |
| 最终效果与自评 | 15% | 100 回合评估表、轨迹图、满程率 | `best.pt` 与 `last.pt` 对照、基于式 (3) 的自评 |

截图清单在实现后由 `docs/design.md` 维护, 每张截图标注文件、函数名与公式编号.

## 7. 风险与备选

| 风险 | 触发条件 | 备选 |
|---|---|---|
| 训练高方差 | 同配置种子间最终回报差异大于 50 | 报告全部种子; 增加种子; 以中位数与满程率为主指标 |
| Double DQN 未改善 | E1 与 E0 差异小于种子间波动 | 保留理论解释, 不宣称改进; 检查目标网络同步与学习率 |
| 未达 475 | 聚合均值低于 475 | 从 $\gamma$、$\varepsilon$ 衰减、目标同步、学习率四条公式链排查 |
| 灾难性遗忘 | 训练后期评估骤降 | 同时报告 `best.pt` 与 `last.pt`; 检查回放覆盖与目标漂移 |
| 终止/截断混淆 | 目标值在失败状态异常偏高 | `test_target.py` 覆盖四种组合 |
| 评估集泄漏 | 训练种子与评估种子重叠 | 评估种子从 10000 起, 与训练种子分离 |
| 环境版本漂移 | `gymnasium` 升级后奖励或 API 变化 | `uv.lock` 锁定; 契约测试; 升级前先跑测试 |
| CPU/GPU 非确定性 | 同种子结果不同 | 默认 CPU; 记录线程数; CUDA 结果只报统计 |
| ROS pytest 插件污染 | 直接 `pytest` 报缺少 `yaml` | `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`; 不增加 `pyyaml` |
| 双驱车接口与固件不符 | 参数字段或单位不一致 | 以 `config.example.h` 为准; M8 只做契约 |
| 报告格式未定 | 未确认 Markdown、LaTeX 或 Word | 图片统一 PNG, 公式统一 LaTeX; 定稿后转换 |

## 8. 待确认

1. 报告交付格式为 Markdown、LaTeX 还是 Word?
2. 最终实验是否接受 5 个训练种子, 还是需要更多?
3. 是否需要在报告中加入经典 PD/LQR 基线作为对照? 这会增加一个不参与 DQN 主线的评估小节.

## 9. 文档索引

| 文件 | 职责 |
|---|---|
| `docs/index.md` | 阅读路径与文档约定 |
| `docs/design.md` | 理论、架构、接口、产物设计 |
| `docs/reproduction.md` | 环境、命令、产物 schema |
| `docs/experiments.md` | 超参数、实验矩阵、统计、实测 |
| `docs/troubleshooting.md` | 故障与诊断 |
| `docs/fishbot-extension.md` | 双驱车接口与固件缺口 |
| `docs/references.md` | 引用与访问日期 |
| `experiments/logs/decisions.md` | 决策日志 |

## 参考

引用列表见 `docs/references.md`. 正文编号与该文件一致.

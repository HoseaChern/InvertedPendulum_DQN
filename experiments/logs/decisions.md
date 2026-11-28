# 决策日志

记录日期、原计划、改动、原因与影响面. 未记录的偏离不视为计划的一部分.

## 2026-11-28 工程初始化

- 原计划: 在 `DeepLearning/DeepQNetwork/` 下作为父 uv 工程的子目录, 使用 `src/` 布局, 命令以 `uv run --project ../..` 执行.
- 改动: 仓库根设为 `/home/changli/Documents/InvertedPendulum_DQN`, 独立 `pyproject.toml` 与 `uv.lock`, flat 布局, 包目录 `dqn/` 位于根.
- 原因: 当前工作区即项目根, 父目录不存在计划书假设的 uv 工程; flat 布局符合用户要求并缩短导入路径.
- 影响面: 原规划稿第 1.3、4.1、6 节的路径与命令全部失效, 需在计划修订时重写.

## 2026-11-28 依赖选择

- 原计划: 只追加 `gymnasium`, 复用父工程已有的 `torch`、`numpy`、`matplotlib`.
- 改动: 独立工程声明 `gymnasium`、`numpy`、`torch` 为运行依赖, `matplotlib`、`pytest`、`ruff` 为开发依赖; `torch` 使用 `pytorch-cu128` 源.
- 原因: 独立工程不能依赖父环境; 缓存中已有 `torch 2.11.0+cu128`, 同源同版本可命中硬链接, 避免重复下载与磁盘占用.
- 影响面: 换机时若无 CUDA, 仍需安装 CUDA wheel; 训练默认设备设为 CPU, 见后续配置.

## 2026-11-28 文档拆分

- 原计划: 单个规划稿保存目标、理论、命令、实验与风险.
- 改动: 规划稿保留目标、范围、里程碑与验收; 理论进 `docs/design.md`, 命令进 `docs/reproduction.md`, 数值进 `docs/experiments.md`, 故障进 `docs/troubleshooting.md`, 双驱车进 `docs/fishbot-extension.md`, 引用进 `docs/references.md`.
- 原因: 单文件超过 700 行, 违反单一职责与 200 至 300 行的拆分阈值.
- 影响面: 文档链接、命令与数值的唯一来源改变; 规划稿不再重复公式与命令.

## 2026-11-28 验证集与测试集分离

- 原计划: 训练中评估与最终评估共用 `seed_base = 10000` 起的种子.
- 改动: 验证种子改为 `10000` 起, 测试种子改为 `20000` 起; 训练只读验证集, 最终报告只读测试集.
- 原因: 预实验 (已归档到 `experiments/logs/2026-11-28_pre_split_baseline/`) 的 `best.pt` 为 500, `last.pt` 为 139.7; 若用同一批种子选择并报告, 会产生选择泄漏.
- 影响面: `EvalConfig` 字段、`eval.csv` 的 `split` 列、`evaluate.py` 默认种子与 `summary.json` 字段.

## 2026-11-28 验证集早停

- 原计划: 固定 200000 步训练.
- 改动: 连续 3 次验证均值不低于 475 且已过 20000 步时早停; 早停只读验证集.
- 原因: 预实验在 60000 至 150000 步多次达到 500, 继续训练后遗忘至 139.9; 早停直接针对该失效模式.
- 影响面: `TrainConfig` 增加 `success_threshold`, `early_stop_patience`, `early_stop_min_steps`; `summary.json` 增加 `stopped_early` 与 `planned_steps`; 计算预算下降.

## 2026-11-28 双驱车接口

- 原计划: 在计划书中保留抽象接口, 不落地.
- 改动: 建立 `tuning/params.py`, `tuning/backend.py`, `tuning/cost.py`, `tuning/README.md`; 字段对齐 `FishBotCtrl_ESP32/include/RobotConfig/config.example.h`.
- 原因: 用户要求预留接口非主线但有实际对应; 真实固件参数为编译期常量, 遥测只有 `/odom` 与 10 Hz 串口.
- 影响面: `dqn/` 不导入 `tuning/`; 该包不进入作业验收; 固件运行期写入与姿态遥测列为接入缺口.

## 2026-11-28 pytest 插件隔离

- 原计划: 直接执行 `pytest`.
- 改动: 测试命令加 `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`.
- 原因: shell 注入 ROS 2 的 `PYTHONPATH`, pytest 自动加载 `launch_testing` 插件并因缺少 `yaml` 失败; 该失败与项目代码无关.
- 影响面: 仅影响本机 pytest 调用; PyYAML 是配置解析的运行依赖, 与本故障无关.

## 2026-11-28 工程重构与交付整理

- 原计划: TOML 配置, 顶层 `runs/` 与 `report/`, 单层 `dqn/`, Python 文件头英文.
- 改动: 配置改为 YAML; 训练输出改为 `out/`; `dqn/` 拆为 `core/`, `envs/`, `training/`, `evaluation/`; 报告与图片迁入 `docs/report/` 与 `docs/figures/`; Python 文件头改中文; 删除 `Plan.md`; 增加 Apache-2.0 许可证、`README_EN.md` 与阶段动画.
- 原因: 用户偏好 YAML、`out` 命名与子目录组织; 报告需要与文档同处 `docs/`; 规划期文档已完整迁移, 不再保留重复来源.
- 影响面: 命令入口改为 `dqn.training.*` 与 `dqn.evaluation.*`; 文档、测试、报告路径同步更新; `experiments/run/` 清理, 结果以 `experiments/logs/` 为准.

# 复现: 环境、命令与产物

本文是命令与产物 schema 的唯一来源. 数值结果见 `docs/experiments.md`, 公式见 `docs/design.md`.

## 1. 环境

| 项 | 值 |
|---|---|
| 操作系统 | Ubuntu 24.04 |
| Python | 3.12 (`.python-version`) |
| uv | 0.13.10 |
| 包管理 | uv, 全局 `link-mode = "hardlink"` |
| 运行依赖 | `gymnasium`, `numpy`, `pyyaml`, `torch` |
| 开发依赖 | `matplotlib`, `pytest`, `ruff` |
| torch 源 | `pytorch-cu128`, 版本由 `uv.lock` 锁定 |
| 默认设备 | CPU |

机器相关的路径、CUDA 版本与线程数集中在本文与 `pyproject.toml`; 换机时只改 `pyproject.toml` 的源与本文环境表.

## 2. 初始化

在仓库根执行:

```bash
uv sync --frozen
```

`--frozen` 要求 `uv.lock` 与 `pyproject.toml` 一致; 若不一致, 先审查差异再执行 `uv lock`. 不运行 `uv cache prune`; 需要清理时用 `uv cache clean <包名>`.

## 3. 测试与静态检查

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run pytest
uv run ruff check .
uv run ruff format --check .
markdownlint-cli2 README.md README_EN.md docs/*.md tuning/*.md experiments/logs/*.md
```

`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` 是本机 ROS 2 `PYTHONPATH` 污染的对策; 不加该变量时 pytest 会加载 `launch_testing` 并因缺少 `yaml` 失败. 该变量不影响项目依赖.

## 4. 训练

```bash
uv run python -m dqn.training.train --config configs/base.yaml --seed 0
```

训练入口的行为:

1. 解析配置, 校验字段; 非法配置立即退出.
2. 若 `out/<run_name>/seed<k>/` 已存在, 拒绝覆盖; 仅在显式 `--force` 时删除后重建.
3. 写入 `config.yaml`、`metadata.json`, 再开始训练.
4. 每 `eval_interval` 步评估 `eval_episodes` 回合, 写入 `train.csv`, 更新 `best.pt`.
5. 连续 `early_stop_patience` 次验证均值达到 `success_threshold` 且已过 `early_stop_min_steps` 时早停; 结束时写 `last.pt`、`eval.csv`、`summary.json`.

## 5. 评估

```bash
uv run python -m dqn.evaluation.evaluate --run out/base/seed0 --episodes 100
```

评估入口只读取 `config.yaml` 与检查点, 不恢复优化器. 默认加载 `best.pt`; 加 `--checkpoint last.pt` 评估最后一步. 评估默认使用配置的 `test_seed_base` (20000 起), 与验证种子、训练种子分离; `--seed-base` 可覆盖.

## 6. 汇总与绘图

```bash
uv run python -m dqn.evaluation.report --runs out/base --output experiments/run/base_summary
uv run python -m dqn.evaluation.plot --run out/base/seed0
uv run python -m dqn.evaluation.compare \
  --run out/base --label E0 \
  --run out/double_off --label E1 \
  --output experiments/run/compare_E0_E1.png
uv run python -m baselines.pd \
  --episodes 100 --seed-base 20000 \
  --output experiments/run/pd_baseline/eval.json
uv run python -m dqn.training.train --config configs/animate.yaml
uv run python -m dqn.evaluation.animate \
  --run out/animate/seed0 --stages 0,10000,40000,60000 \
  --output-prefix docs/figures/cartpole_stages
```

`dqn.evaluation.report` 读取 `seed*/summary.json`, 输出 `seeds.csv` 与 `aggregate.json`; 同时汇总 `best` 与 `last`. `dqn.evaluation.plot` 读取单次运行的 CSV 与检查点. `dqn.evaluation.compare` 读取多个配置目录的验证集曲线, 忽略测试集行. `baselines.pd` 在测试种子集上评估固定增益的 PD 基线, 不参与训练.

无显示环境下使用 matplotlib Agg 后端. 输出:

| 文件 | 内容 |
|---|---|
| `learning_curve.png` | 训练中评估回报随步数变化 |
| `trajectory.png` | 一回合的 $x(t)$、$\theta(t)$、动作与回报 |
| `q_stats.png` | `mean_q`、`max_q` 与损失曲线 |

## 7. 产物 schema

```text
out/<run_name>/seed<k>/
├── config.yaml
├── metadata.json
├── train.csv
├── eval.csv
├── eval_best.json
├── last.pt
├── best.pt
├── summary.json
└── checkpoints/         # 仅 checkpoint_interval > 0 时生成
    └── step_XXXXXX.pt
```

| 文件 | 字段 |
|---|---|
| `config.yaml` | 解析后的完整配置快照 |
| `metadata.json` | `git_commit`, `git_dirty`, `python`, `torch`, `gymnasium`, `numpy`, `platform`, `device`, `torch_threads`, `started_at`, `finished_at`, `duration_s`, `command`, `config_sha256` |
| `train.csv` | `step, episode, episode_return, episode_length, epsilon, loss, mean_q, max_q, grad_norm, reason` |
| `eval.csv` | `step, split, episode, seed, return, length, reason`; `split` 为 `validation` 或 `test` |
| `summary.json` | `final_eval`, `best_eval`, `best_test`, `total_steps`, `planned_steps`, `stopped_early`, `duration_s`, `termination_counts` |
| `eval_best.json` | `best.pt` 的测试集逐回合记录与统计 |
| `eval.json` | `dqn.evaluation.evaluate` 的独立评估输出, 默认写到运行目录; 含 `checkpoint`, `episodes`, `seed_base`, `stats`, `records` |
| `last.pt` | `online_state_dict`, `target_state_dict`, `optimizer_state_dict`, `step`, `config_sha256` |
| `best.pt` | 同 `last.pt`, 附 `eval_step`, `eval_mean_return` |

`experiments/logs/` 只存归档摘要与定稿图; `experiments/run/` 存可变汇总. `out/` 不入库.

## 8. 验收命令

```bash
uv sync --frozen
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run python -m dqn.training.train --config configs/base.yaml --seed 0
uv run python -m dqn.evaluation.evaluate --run out/base/seed0 --episodes 100
```

判据:

1. 测试全部通过, ruff 与 markdownlint 无差异.
2. 训练目录包含第 7 节全部文件, `train.csv` 字段完整.
3. `best.pt` 重新加载后, 100 回合评估结果与 `summary.json` 一致.
4. 相同配置与种子在 CPU 上重复 2000 步, `train.csv` 数值一致.

## 9. 报告编译

```bash
uv run python docs/report/make_code_shots.py
cd docs/report
latexmk -xelatex -interaction=nonstopmode report.tex
```

产物: `docs/report/report.pdf`. 代码截图来自 `dqn/core/agent.py`, `dqn/core/buffer.py`, `dqn/training/train.py`, `dqn/envs/adapter.py` 的固定行范围; 修改这些文件后需同步 `docs/report/make_code_shots.py` 的行号.

提交版使用本地 `docs/report/report_secrets.tex` (已填写姓名与学号, 被 `.gitignore` 忽略); 编译命令相同, 产物为 `docs/report/report_secrets.pdf`.

## 10. 故障排除

见 `docs/troubleshooting.md`.

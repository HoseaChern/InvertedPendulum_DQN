# 故障排除

## 1. pytest 导入 `launch_testing` 失败

现象:

```text
ModuleNotFoundError: No module named 'yaml'
```

原因: 本机 shell 注入 ROS 2 的 `PYTHONPATH`, pytest 自动加载 `launch_testing` 插件; 该插件依赖 `yaml`, 但项目不需要它.

处置: 运行测试时加环境变量:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run pytest
```

PyYAML 是配置解析的运行依赖, 与本故障无关; 不要为 pytest 插件再引入其他依赖.

## 2. `uv sync` 重新下载 torch

原因: `pyproject.toml` 的 torch 源或版本与缓存不一致.

处置: 检查 `[[tool.uv.index]]` 与 `[tool.uv.sources]` 是否仍指向 `pytorch-cu128`; 用 `uv lock --check` 确认锁文件一致. 不运行 `uv cache prune`.

## 3. 磁盘占用看似很大

现象: `du -sh .venv` 显示数 GB.

原因: 硬链接会重复计入目录树大小; `stat` 的 link count 大于 1 表示文件与缓存共享.

处置: 用 `stat -c '%h %n' <文件>` 检查 link count; 不复制 `.venv`, 不在不同文件系统间移动工程.

## 4. matplotlib 无显示环境报错

原因: 默认后端尝试连接显示服务器.

处置: `dqn/evaluation/plot.py` 在导入 pyplot 前设置 `matplotlib.use("Agg")`; 不使用 `render_mode="human"`.

## 5. 训练目录已存在

现象: 训练入口拒绝启动.

原因: `out/<run_name>/seed<k>/` 已存在, 防止覆盖历史结果.

处置: 换 `run.name` 或 `--seed`; 确认丢弃旧结果时才使用 `--force`.

## 6. 结果不可复现

排查顺序:

1. 训练种子、评估种子是否一致.
2. `metadata.json` 中的 torch、gymnasium、numpy 版本是否一致.
3. 设备是否为 CPU; CUDA 与多线程归约可能引入非确定性.
4. 是否在训练中逐回合重置同一 seed; 正确做法是训练开始时设置一次, 让环境随机序列自然推进.
5. `PYTHONHASHSEED` 是否影响字典遍历顺序; 本项目不依赖该顺序.

## 7. 评估结果与训练曲线不一致

原因: 训练中评估使用 20 回合, 最终评估使用 100 回合; 两者种子集与样本量不同.

处置: 以 `summary.json` 的 100 回合结果为准; 同时报告 `best.pt` 与 `last.pt`, 检查是否灾难性遗忘.

## 8. 动画导出失败

现象: `dqn.evaluation.animate` 保存 MP4 时报告找不到 `ffmpeg`.

处置: 安装 `ffmpeg` 后重试; GIF 使用 PillowWriter, 只需要开发依赖 `pillow`. 两种输出在同一命令中生成, 若只缺 `ffmpeg`, 可以先保留 GIF.

## 9. Markdown lint 报表格对齐

原因: `markdownlint` 的 MD060 规则检查表格管道空格.

处置: 本项目在 `.markdownlint.json` 中关闭 MD060; 表格对齐由编辑器扩展处理, 不作为 CI 判据.

# 故障排除

仅记录主线训练、评估与绘图相关问题.

## 1. pytest 导入 `launch_testing` 失败

现象:

```text
ModuleNotFoundError: No module named 'yaml'
```

原因: 本机 shell 注入 ROS 2 的 `PYTHONPATH`, pytest 自动加载 `launch_testing` 插件; 该插件依赖 `yaml`, 但项目不需要该插件.

处置:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run pytest
```

PyYAML 是配置解析的运行依赖, 与本故障无关.

## 2. 训练目录已存在

现象: 训练入口拒绝启动.

原因: `out/<run_name>/seed<k>/` 已存在, 防止覆盖历史结果.

处置: 换 `run.name` 或 `--seed`; 确认丢弃旧结果时才使用 `--force`.

## 3. 结果不可复现

排查顺序:

1. 训练种子、验证种子与测试种子是否一致.
2. `metadata.json` 中的 torch、gymnasium、numpy 版本是否一致.
3. 设备是否为 CPU; CUDA 与多线程归约可能引入非确定性.
4. 是否在训练中逐回合重置同一 seed; 正确做法是训练开始时设置一次, 让环境随机序列自然推进.
5. `PYTHONHASHSEED` 是否影响字典遍历顺序; 本项目不依赖该顺序.

## 4. 评估结果与训练曲线不一致

原因: 训练中评估使用 20 回合验证集, 最终评估使用 100 回合测试集; 两者种子集与样本量不同.

处置: 以 `summary.json` 的测试结果为准; 同时报告 `best.pt` 与 `last.pt`, 检查是否灾难性遗忘.

## 5. 动画导出失败

现象: `dqn.evaluation.animate` 保存 MP4 时报告找不到 `ffmpeg`.

原因: MP4 需要系统 `ffmpeg`; GIF 使用 PillowWriter.

处置: 安装 `ffmpeg` 后重试; 若只缺 `ffmpeg`, 可先保留 GIF.

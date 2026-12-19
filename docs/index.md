# 文档索引

## 阅读路径

1. 新会话: `README.md` -> 本文件 -> 仓库现状.
2. 学算法: `docs/design.md` 第 2 至 5 节, 对照 `dqn/core/agent.py`.
3. 复现实验: `docs/reproduction.md`, 再读 `docs/experiments.md` 的判据.
4. 查故障: `docs/troubleshooting.md`.
5. 看未来扩展: `docs/fishbot-extension.md`.

## 文档职责

| 文件 | 回答的问题 | 唯一来源 |
|---|---|---|
| `README.md` | 项目定位、关键结果、最短自检、仓库地图 | 顶层描述 |
| `README_EN.md` | 英文版, 与中文版逐节对应 | 顶层描述 |
| `docs/design.md` | 假设、公式、架构、接口、产物设计 | 推导与设计 |
| `docs/reproduction.md` | 在新机器上按什么顺序执行哪些命令 | 命令与产物 schema |
| `docs/experiments.md` | 实测多少、是否达标、偏离为何 | 数值与统计 |
| `docs/troubleshooting.md` | 故障现象、原因、处置 | 诊断 |
| `docs/fishbot-extension.md` | 双驱车参数自整定的固件仓库位置 | 非主线扩展 |
| `docs/report/report.tex` | LaTeX 报告正文 | 交付报告 |
| `docs/references.md` | 一手来源与访问日期 | 引用 |
| `experiments/logs/decisions.md` | 偏离计划的日期、原因、影响面 | 决策日志 |
| `experiments/logs/run_log.md` | 每次运行的日期、步数、指标与归档 | 运行记录 |

## 约定

1. 公式编号在 `docs/design.md` 中连续, 其他文档用编号引用.
2. 命令只写在 `docs/reproduction.md`; 其他文档给链接.
3. 实测数值只写在 `docs/experiments.md`; 预测值必须标注"预测".
4. 机器相关参数集中在 `docs/reproduction.md` 的环境一节.
5. 图表归档到 `experiments/logs/<date>_<tag>/`, 可变输出写入 `experiments/run/`.
6. 文档阶段: 以本框架为准; 规划期文档已迁移到设计、实验与复现文档.

## 当前阶段

工程骨架、环境契约、核心算法、训练/评估/汇总/绘图入口已完成, 双驱车参数自整定框架位于固件仓库. E0 至 E8 全部运行完成: E0、E1、E4、E5、E6、E7、E8 全部达标; E2 ($\gamma=0.95$) 的 `best.pt` 可达到约 499, 但 `last.pt` 全部失败; E3 (学习率 $10^{-4}$) 仅 2/3 达标. E5 (目标同步 100) 收敛最快, 40000 至 60000 步达标. PD 基线在相同测试集上也达到 500, 说明 CartPole 上经典全状态反馈本身很容易. LaTeX 报告已按学术结构重排并提及双驱车参数自整定计划; 报告已加入仓库地址与代码可用性说明. 工程已冻结, 最终 tag 为 `v1.2.0`. 预实验暴露灾难性遗忘, 正式协议已改为验证集与测试集分离并加入早停. 规划期内容已迁移到本框架, 不再保留 `Plan.md`.

# 双驱平衡车参数自整定

双驱平衡车三环增益自整定的设计、模型与实现位于固件仓库 [FishBotCtrl_ESP32](https://github.com/HoseaChern/YuxiangROS-PIO-learning):

| 内容 | 位置 |
| --- | --- |
| 控制律、模型、代价、后端契约与阶段计划 | `docs/design/08_auto_tuning.md` |
| 增益参数、后端协议、代价与仿真后端 | `tuning/` |
| 实车手动整定流程 | `docs/reproduction/tuning.md` |

该扩展不被本仓库 `dqn/` 导入, 不进入本仓库作业验收.

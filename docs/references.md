# 参考

按首次出现编号. 定量结论只引可核对的一手来源; 社区约定单独标注.

[1] Mnih V, Kavukcuoglu K, Silver D, et al. Human-level control through deep reinforcement learning. Nature, 2015. <https://doi.org/10.1038/nature14236>

[2] Barto A G, Sutton R S, Anderson C W. Neuronlike adaptive elements that can solve difficult learning control problems. IEEE Transactions on Systems, Man, and Cybernetics, 1983. <https://doi.org/10.1109/TSMC.1983.6313077>

[3] Sutton R S, Barto A G. Reinforcement Learning: An Introduction. 2nd ed. MIT Press, 2018. <http://incompleteideas.net/book/the-book-2nd.html>

[4] Mnih V, Kavukcuoglu K, Silver D, et al. Playing Atari with Deep Reinforcement Learning. arXiv:1312.5602, 2013. <https://arxiv.org/abs/1312.5602>

[5] van Hasselt H, Guez A, Silver D. Deep Reinforcement Learning with Double Q-Learning. AAAI, 2016. <https://arxiv.org/abs/1509.06461>

[6] Gymnasium Documentation. 访问日期 2026-11-28. <https://gymnasium.farama.org/>

[7] Gymnasium. Cart Pole. 访问日期 2026-11-28. <https://gymnasium.farama.org/environments/classic_control/cart_pole/>

[8] PyTorch. Reinforcement Learning (DQN) Tutorial. 访问日期 2026-11-28. <https://pytorch.org/tutorials/intermediate/reinforcement_q_learning.html>

[9] Kingma D P, Ba J. Adam: A Method for Stochastic Optimization. ICLR, 2015. <https://arxiv.org/abs/1412.6980>

[10] Huber P J. Robust Estimation of a Location Parameter. Annals of Mathematical Statistics, 1964. <https://doi.org/10.1214/aoms/1177703732>

[11] OpenAI Gym Wiki. Table of environments. 访问日期 2026-11-28. <https://github.com/openai/gym/wiki/Table-of-environments>

[12] Hansen N. The CMA Evolution Strategy: A Comparing Review. arXiv:1604.00772, 2016. <https://arxiv.org/abs/1604.00772>

[13] Snoek J, Larochelle H, Adams R P. Practical Bayesian Optimization of Machine Learning Algorithms. NeurIPS, 2012. <https://arxiv.org/abs/1206.2944>

[14] HoseaChern. YuxiangROS-PIO-learning: ESP32-S3 two-wheel self-balancing firmware. GitHub, commit 595b292, 2026. <https://github.com/HoseaChern/YuxiangROS-PIO-learning>

[15] HoseaChern. InvertedPendulum_DQN: Double DQN CartPole control with reproducible experiments. GitHub, 2026. 访问日期 2026-11-28. <https://github.com/HoseaChern/InvertedPendulum_DQN>

## 说明

1. 475 分判据来自 [11] 的社区约定, 不是 Gymnasium 官方文档 [7] 的结论. 官方文档给出最大回报 500 与奖励定义.
2. CartPole 的奖励包含终止步, 出处为 [7] 与 `gymnasium 1.4.0` 源码.
3. 双驱车三环增益自整定的模型、接口与参数以固件仓库 [FishBotCtrl_ESP32](https://github.com/HoseaChern/YuxiangROS-PIO-learning) 的 `docs/design/08_auto_tuning.md`、`tuning/`、`include/RobotConfig/config.h` 与 `src/fishbot_ctrl/main.cpp` 为准; 入口见 `docs/fishbot-extension.md`.

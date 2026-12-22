# 运行入口

从[仓库根目录](../../README.md)使用 `./run.sh`。当前的关节反馈、卡扣联锁和早期虚拟触觉实验使用不同的观测定义。

| 入口 | 文件 | 内容 |
|---|---|---|
| cycle | [14_train_cycle.py](14_train_cycle.py) | 带线训练、评估、压头联锁和轨迹导出 |
| replay-cycle | [15_replay_cycle.py](15_replay_cycle.py) | 验证试探与解锁顺序，输出手机竖屏 MP4 |
| cycle 内部 | [cycle_rl.py](cycle_rl.py) | 前馈、LSTM 与 Transformer Actor，PPO 与 SAC |
| touch | [12_train_touch.py](12_train_touch.py) | 早期虚拟触觉 PPO |
| replay | [13_replay_probe.py](13_replay_probe.py) | 早期双画面对照回放 |
| eval | [06_eval_policy.py](06_eval_policy.py) | 原始固定插头模型验证 |

旧实验保留 `04`、`07` 的环境检查、`11` 的 RSL-RL 入口和 `50` 至 `53` 的检查点工具。旧脚本可能在自动重置后读取状态，当前结果以 14 号脚本的首回合记录为准。资产生成工具在 [asset](asset/) 下，训练及回放无需重建资产。

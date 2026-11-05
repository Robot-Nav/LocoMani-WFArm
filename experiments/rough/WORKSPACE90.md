# Rough 的扩展工作空间配置

[实验入口](README.md) · [覆盖率定义与构建](../workspace90/README.md)

`--workspace90` 从私有 profile 读取基线、目标库与任务设置，并增加轮轴姿态及停车关节速度相关代价。该开关不会自动生成输入数据，也不说明策略已完成新范围训练。

需要本地提供 `configs/wf_arm_tbot/workspace90/rough/profile.json`、该 profile 指向的工作空间和兼容基线。它们不在源码发布包中。准备后可通过 `python experiments/rough/train.py --workspace90 ...` 启动明确预算的训练。

约 90% 指有限参考样本的空间分区覆盖率，不是把关节角乘 0.9。扩大目标范围之后仍需要重新测量末端误差、碰撞、回收与底盘质量。

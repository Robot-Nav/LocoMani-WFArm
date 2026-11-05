# 机械臂工作空间与监督初始化

[项目分析](../PROJECT_ANALYSIS_CN.md) · [训练入口](WF_ARM_TBOT_CN.md)

## 目标库

目标库保存收拢零位、候选关节构型、TCP 位姿以及碰撞检查信息。它由私有整机几何派生，因此不随源码上传。

```bash
python scripts/build_wf_arm_workspace.py --count 512 --output data/my_workspace.json
# 使用资产包的正常工作限位，保留独立输出：
python scripts/build_wf_arm_workspace.py --operating-limits --count 512 --output data/my_operating_workspace.json
```

第一种采用旧采样范围与筛选约束；第二种从外部正常工作限位取样。两者都需要 MuJoCo、PyTorch 与完整资产，且不能因为离散碰撞检查通过就声称所有连续路径安全。

## 学习路径

`scripts/pretrain_wf_arm_workspace.py` 负责监督初始化，`scripts/initialize_wf_split_actor.py`、`scripts/initialize_wf_residual_arm.py` 等准备不同策略结构，`scripts/train_wf_workspace.py` 编排联合训练与评估。每种入口需要的基线、标签、元数据和参数以其 `--help` 为准。

高级入口不是“从空仓库直接运行”的快捷键。先完成基础任务、准备兼容初始检查点和目标库，再选择一种结构。检查点中保存的工作空间路径、指纹、关节映射、观测配置与网络类型应保持一致。

`workspace_fraction` 是关节目标缩放；它不是笛卡尔覆盖率。约 90% 空间覆盖实验的定义与生成入口见[workspace90](../experiments/workspace90/README.md)。

## 物理评估

使用 `evaluate_wf.py --folded-workspace` 测量收拢启动、伸展、回收、最终停留，覆盖全部过渡；同时记录末端误差、碰撞、目标变化率和底盘行为。纯 FK/IK 残差、监督损失或目标库覆盖率均不能替代实际控制误差。

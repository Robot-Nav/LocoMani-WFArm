# Flat 与 WBC 的 TCP 坐标约定

[English](WBC_MIXED_FRAME.md) · [项目分析](../PROJECT_ANALYSIS_CN.md)

| 分量 | WF Flat | WF WBC |
|---|---|---|
| X、Y | 机械臂基座相对位置 | 机械臂基座相对位置 |
| Z | 机械臂基座相对位置 | 世界 Z 减环境原点 Z |
| 四元数 | 相对机械臂基座，wxyz | 相对机械臂基座，wxyz |

WBC 组合了局部水平参考和世界高度，因此这三个位置分量不能整体当作一个刚体坐标向量旋转。倾斜时恢复相对 Z 必须同时考虑基座世界高度和旋转矩阵，具体推导见项目分析第 6 节。

目标生成与当前 TCP 反馈必须使用同一约定。Flat 和 WBC 直接共用相同归一化状态会引入语义错误，恢复代码会核对 `world_height` 与动作映射版本。

上游七平台的 `pose_command_wbc.py` 还有由目标方向生成部分朝向的逻辑。WF 的 `TcpPoseCommand` 与工作空间 FK 目标是独立实现，不能把上游的朝向生成规则写成所有 WBC 任务的统一行为。

实现见 `config/wf_arm_tbot/math_utils.py` 的 `tcp_pose_relative` / `tcp_pose_to_world` 与 `mdp.py` 的目标生成器。部署端必须同步这些约定及观测历史顺序。

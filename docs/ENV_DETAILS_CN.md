# 环境与代码入口

[English](ENV_DETAILS.md) · [中文 README](../README_CN.md)

WF 基础任务使用 Isaac Lab `ManagerBasedRLEnv`，由场景、指令、动作、观测、奖励、事件、终止和课程管理器组成。配置位于 `source/LocoMani-WFArm/LeggedManip_Lab/tasks/manager_based/leggedmanip_lab/config/wf_arm_tbot/`。

| 接口 | 基础设置 |
|---|---|
| 任务 | `WF-ARM-TBOT-Flat`、`WF-ARM-TBOT-WBC` 与 `-Play` |
| 动作 | 12 腿位置 + 4 轮速度 + 6 臂位置 + 1 夹爪 |
| Actor | 单帧 91 维，按项堆叠三帧，共 273 维 |
| Critic | 单帧 122 维，包含额外物理状态 |
| 物理 / 控制周期 | 5 ms / 20 ms，显式物理配置可覆盖积分步长 |
| 回合 | 基础 20 秒 |
| 终止 | 超时、基座非法接触、过大倾斜 |

`mdp.py` 定义 WF 指令、动作与奖励；`math_utils.py` 提供张量几何；`assets/wf_arm_tbot/robot_spec.py` 定位外部资产与关节顺序。后者不包含发布的机器人模型。

历史工作空间模式会替换部分动作映射或观测语义。使用检查点时以配套 YAML 为准。完整公式与代码映射见[项目分析](../PROJECT_ANALYSIS_CN.md)。

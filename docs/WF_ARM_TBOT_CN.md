# WF 四轮足机械臂：训练与评估

[中文 README](../README_CN.md) · [项目分析](../PROJECT_ANALYSIS_CN.md)

## 前置条件

先完成[环境安装](INSTALLATION.md)与[私有资产接入](ASSETS.md)。基础任务不附带权重，克隆源码后需自行训练。所有命令在仓库根目录、对应运行环境中执行。

```bash
python scripts/check_wf_arm_tbot.py
python scripts/rsl_rl/train.py --task WF-ARM-TBOT-Flat --num_envs 64 --headless --max_iterations 1000
python scripts/rsl_rl/train.py --task WF-ARM-TBOT-WBC --num_envs 64 --headless --max_iterations 1000
```

基础 Flat 使用臂基座相对 TCP；WBC 使用相对 X/Y 与世界高度 Z。两者检查点不能未经转换直接互换。

## 恢复和回放

```bash
export CHECKPOINT=/absolute/path/to/run/model_999.pt
python scripts/rsl_rl/train.py --task WF-ARM-TBOT-WBC --num_envs 64 --headless \
  --wf_init_checkpoint "$CHECKPOINT" --max_iterations 2000
python scripts/rsl_rl/play.py --task WF-ARM-TBOT-WBC-Play --checkpoint "$CHECKPOINT" --num_envs 4
python mujoco/deploy/deploy_mujoco/wf_arm_tbot/wf_arm_tbot.py \
  --checkpoint "$CHECKPOINT" --mode wbc --headless --duration 20
```

保留模型旁边的 `params/agent.yaml`、`params/env.yaml`，以及它们引用的工作空间和元数据。归一化统计与动作映射也属于模型的一部分。发布版不提供默认已批准模型，建议始终显式传入路径。

## 评估

```bash
python scripts/evaluate_wf.py --backend mujoco --checkpoint "$CHECKPOINT" --mode wbc \
  --speed 0.2 --yaw 0.2 --duration 20 --seeds 3 --report outputs/mujoco_positive.json
python scripts/evaluate_wf.py --backend mujoco --checkpoint "$CHECKPOINT" --mode wbc \
  --speed 0.2 --yaw 0.2 --mirror-yaw --duration 20 --seeds 3 --report outputs/mujoco_negative.json
```

在 Isaac 环境将 `--backend mujoco` 改为 `--backend isaac` 再执行两组。收拢工作空间策略加 `--folded-workspace`，完整性测量需涵盖最终回收停留。平地、崎岖、扰动、横移、停车和六轴末端响应分别记录，不用单项通过代替完整任务。

报告保留严格原始判定；`practical_v1` 属于显式容差复核，不能当作 `strict_v1` 通过。训练标签收集、特权教师和组件诊断不能作为普通部署策略的验收依据。

## 交互

MuJoCo 查看器聚焦后，W/S 为前后、Q/E 为转向、空格为停车；I/K、J/L、U/O 调整 TCP X/Y/Z，数字 1–6 调整姿态，方括号调整夹爪，R 恢复指令。A/D 横移需要对应能力已训练并单独验证，键位存在不表示平台已具备可靠横移。

手柄可使用 `--gamepad`，需要 Linux evdev 及设备访问权限。控制范围以模型训练配置为准。

## 其他训练路径

收拢初始化与大范围操作见[工作空间文档](WF_ARM_WORKSPACE_CN.md)。分阶段流程见[训练顺序](WF_TRAINING_SEQUENCE_CN.md)。Rough、TD3、CTS pilot 和 Duet 是独立研究路径，各自需要额外输入；其中 Duet 尚未运行验证。本次源码整理不启动仿真或后台训练。

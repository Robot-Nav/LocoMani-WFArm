# LocoMani-WFArm

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Isaac Lab](https://img.shields.io/badge/Isaac%20Lab-RL%20Training-76B900)](https://github.com/isaac-sim/IsaacLab)
[![PyTorch](https://img.shields.io/badge/PyTorch-Policy%20Learning-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![MuJoCo](https://img.shields.io/badge/MuJoCo-Sim2Sim-009688)](https://mujoco.org/)
[![PPO](https://img.shields.io/badge/Algorithm-PPO-6554C0)](https://arxiv.org/abs/1707.06347)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

**[English](README.md) | [简体中文](README_CN.md)** · [项目分析](PROJECT_ANALYSIS_CN.md) · [文档目录](docs/README.md)

**面向四轮足移动操作的强化学习训练与跨仿真评估代码。**

LocoMani-WFArm 将底盘速度、六轴机械臂末端位姿和夹爪开合放入同一条训练链路：Isaac Lab 提供并行环境，RSL-RL 执行 PPO 更新，MuJoCo 复核策略在另一物理引擎中的行为。名称中的 LocoMani 对应 locomotion 与 manipulation，WFArm 对应轮足底盘与机械臂扩展。

项目基于 [LeggedManip Lab](https://github.com/zzzJie-Robot/LeggedManip_Lab) 扩展。仓库和安装分发名使用 `LocoMani-WFArm`，Python 导入名保留 `LeggedManip_Lab`，用于兼容任务注册和已有检查点。上游作者署名及 Apache-2.0 许可证均保留。

## 发布内容

本仓库采用**源码发布**：保留训练代码、任务与算法配置、评估工具、测试和整理后的技术文档。机器人 URDF、USD、MJCF、网格、CAD、装配与标定资产、工作空间数据、模型权重、日志、视频和历史验收产物均不随代码发布。

仿真前需要自行提供兼容的机器人资产；回放还需要自行训练的权重及配套配置。具体约定见[私有资产接入](docs/ASSETS.md)。本仓库不附带预训练策略，也不把历史检查结果作为当前版本的整机性能保证。

## 项目组成

| 模块 | 内容 | 入口 |
|---|---|---|
| Isaac Lab 环境 | Flat 平地任务、WBC 全身任务、并行采样 | `scripts/rsl_rl/train.py` |
| WF 策略 | 23 维电机动作、可选底盘/机械臂分支和速度估计器 | `scripts/rsl_rl/wf_actor.py` |
| 分组 PPO | 共享整机优势、分组概率比、可选 KL 回退 | `scripts/rsl_rl/wf_grouped_ppo.py` |
| 工作空间学习 | 碰撞检查、目标采样、离线监督初始化 | `scripts/build_wf_arm_workspace.py` |
| MuJoCo | 检查点加载、动作映射、独立物理评估 | `mujoco/deploy/deploy_mujoco/wf_arm_tbot/` |
| Rough 实验 | 地形特权 Critic 与平地行为保持 | `experiments/rough/` |
| 工作空间覆盖 | 有限采样下的可达空间分区覆盖估计 | `experiments/workspace90/` |
| Duet 实验 | 运动策略与操作协调策略的独立研究实现，尚未验证 | `experiments/duet_wbc/` |

上游保留 AGO-Z1、B1-Z1、B2-Z1、GO1-ARX5、GO1-WX250S、GO2-ARX5、GO2-PIPER 七组平台配置，相关资产也需另行提供。WF 扩展注册 `WF-ARM-TBOT-Flat`、`WF-ARM-TBOT-WBC` 及各自的 `-Play` 任务；Rough 由独立实验入口注册。

## 控制接口与算法

WF 动作按以下顺序组织：

| 动作索引 | 数量 | 含义 |
|---|---:|---|
| `0:12` | 12 | 腿关节位置目标 |
| `12:16` | 4 | 轮关节速度目标 |
| `16:22` | 6 | 机械臂关节位置目标 |
| `22:23` | 1 | 夹爪总开口 |

夹爪用一个动作同步驱动两个手指，因此物理关节数为 24，动作维数为 23。基础 Actor 每帧 91 维观测，按观测项各自堆叠三帧后得到 **273 维输入**；基础 Critic 为 **122 维**，额外使用真实线速度、关节力矩和轮地接触力。轮角可以连续累积，位置观测中仅保留腿、臂、夹爪，轮速仍作为反馈。

基础仿真步长为 5 ms，每四个物理步更新一次策略，即 **50 Hz 控制**。显式数值积分配置可以缩小物理步长，控制周期保持不变。

PPO 用概率比限制一次策略更新的幅度：

$$
L_{\mathrm{clip}}(\theta)=\mathbb E_t\!\left[\min\!\left(r_t\hat A_t,\operatorname{clip}(r_t,1-\epsilon,1+\epsilon)\hat A_t\right)\right],
\qquad r_t=\frac{\pi_\theta(a_t\mid o_t)}{\pi_{\theta_{\mathrm{old}}}(a_t\mid o_t)}.
$$

分组版本分别计算底盘、机械臂、夹爪的概率比，复用同一个整机优势，并可按分支设置梯度裁剪、学习率和 KL 更新保护。它与完整联合概率比的标准 PPO 是两个可对照的优化目标。

Flat 使用机械臂基座相对位姿；WF WBC 使用“相对 X/Y、世界高度 Z、相对姿态”的混合坐标。奖励、GAE、运动学、工作空间监督与工程限制见[项目分析](PROJECT_ANALYSIS_CN.md)和[坐标系说明](docs/WBC_MIXED_FRAME_CN.md)。

## 环境与依赖

现有代码面向 Isaac Sim 5.1 / Python 3.11 一代运行环境。兼容性由 Isaac Lab 修订和 RSL-RL API 共同决定：WF 配置兼顾旧 `ActorCritic` 与新版独立 Actor/Critic 配置，上游七组平台采用新版配置；WF 自定义优化器还依赖 RSL-RL 内部接口。使用时应固定实际修订，不能将不断变化的 `main` 分支当作版本号。

先按照 [Isaac Lab 官方指南](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/index.html)安装兼容环境，再在该环境中执行：

```bash
git clone https://github.com/Robot-Nav/LocoMani-WFArm.git
cd LocoMani-WFArm
python -m pip install -e source/LocoMani-WFArm
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt
```

| 依赖 | 用途 |
|---|---|
| Isaac Sim / Isaac Lab | PhysX 仿真、并行场景、ManagerBasedRLEnv |
| PyTorch / RSL-RL | 策略网络、PPO、检查点与归一化 |
| MuJoCo / NumPy | 独立仿真、工作空间构建与测量 |
| Gymnasium / TensorDict | 环境接口与观测容器 |
| PyYAML / toml | 训练参数与扩展安装配置 |
| SciPy / pynput / evdev | 辅助几何、键盘与可选 Linux 手柄输入 |
| pytest / Ruff | 测试与代码检查 |
| Stable-Baselines3 | 可选 TD3 对照，单独安装 |

独立 MuJoCo 依赖见[部署 requirements](mujoco/deploy/deploy_mujoco/wf_arm_tbot/requirements.txt)；TD3 另安装 `requirements-td3.txt`。版本边界与复现要求见[安装说明](docs/INSTALLATION.md)。

## 运行步骤

### 1. 提供机器人资产

`WF_ARM_TBOT_ASSET_DIR` 指向私有资产包根目录，内部需包含 `urdf/`、`config/`、`meshes/` 及完整性检查工具。该目录需可写，以生成仿真转换缓存。工作空间和历史基线流程还有额外输入，见[资产说明](docs/ASSETS.md)。

```bash
export WF_ARM_TBOT_ASSET_DIR=/absolute/path/to/private/wf-arm-tbot
python scripts/check_wf_arm_tbot.py
python scripts/list_envs.py
```

### 2. 启动训练

先用较少环境验证配置，再按显存余量增大并行数。以下是基础任务训练，工作空间分支的初始化流程另见专项文档。

```bash
python scripts/rsl_rl/train.py \
  --task WF-ARM-TBOT-Flat --num_envs 64 --headless --max_iterations 1000

python scripts/rsl_rl/train.py \
  --task WF-ARM-TBOT-WBC --num_envs 64 --headless --max_iterations 1000
```

### 3. 恢复、回放与跨仿真

`CHECKPOINT` 需替换为自己的模型，旁边保留 `params/agent.yaml`、`params/env.yaml`，并恢复其中引用的私有工作空间文件。Flat 与 WBC 的高度坐标约定不同，恢复时必须匹配任务。

```bash
export CHECKPOINT=/absolute/path/to/run/model_999.pt

python scripts/rsl_rl/train.py \
  --task WF-ARM-TBOT-WBC --num_envs 64 --headless \
  --wf_init_checkpoint "$CHECKPOINT" --max_iterations 2000

python scripts/rsl_rl/play.py \
  --task WF-ARM-TBOT-WBC-Play --checkpoint "$CHECKPOINT" --num_envs 4

python mujoco/deploy/deploy_mujoco/wf_arm_tbot/wf_arm_tbot.py \
  --checkpoint "$CHECKPOINT" --mode wbc --headless --duration 20
```

### 4. 独立评估

```bash
python scripts/evaluate_wf.py \
  --backend mujoco --checkpoint "$CHECKPOINT" --mode wbc \
  --speed 0.2 --yaw 0.2 --duration 20 --seeds 3 --report outputs/eval_mujoco.json
```

将后端改为 `--backend isaac` 重复测量，再分别加 `--mirror-yaw` 检查反向转弯。收拢工作空间策略需加 `--folded-workspace`。报告应同时检查速度、TCP 位置与姿态、停车漂移、支撑、滑移和终止项；训练回报上升不能替代这些测量。

### 5. 源码与发布检查

以下检查不启动仿真，也不读取机器人模型：

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests/test_wf_acceptance.py tests/test_release.py
python scripts/prepare_release.py
python scripts/publish_github.py
```

发布快照位于 `.release/LocoMani-WFArm/`，同目录生成压缩包和逐文件 SHA-256 清单。最后一条命令只显示发布计划；实际发布见[私有仓库流程](docs/PUBLISHING.md)。完整控制回归需要额外安装训练依赖并接入资产。Duet 仍为未验证实验，不纳入自动运行检查。

## 文档

- [项目分析：问题定义、算法公式与代码映射](PROJECT_ANALYSIS_CN.md)
- [安装与依赖版本](docs/INSTALLATION.md)
- [私有资产接入与复现条件](docs/ASSETS.md)
- [四轮足训练和评估](docs/WF_ARM_TBOT_CN.md)
- [机械臂工作空间](docs/WF_ARM_WORKSPACE_CN.md)
- [GitHub 私有发布](docs/PUBLISHING.md)

## 许可证、引用与致谢

代码沿用 [Apache-2.0](LICENSE)，保留 [NOTICE](NOTICE) 中的上游来源。代码许可不包含未发布机器人资产或第三方模型的再分发授权。

感谢 Junjie Zhu 的 [LeggedManip Lab](https://github.com/zzzJie-Robot/LeggedManip_Lab)，以及 [Isaac Lab](https://github.com/isaac-sim/IsaacLab)、[RSL-RL](https://github.com/leggedrobotics/rsl_rl)、[PyTorch](https://pytorch.org/)、[MuJoCo](https://github.com/google-deepmind/mujoco) 提供的基础设施。保留上游对 [robot_lab](https://github.com/fan-ziqi/robot_lab)、[unitree_mujoco](https://github.com/unitreerobotics/unitree_mujoco) 的致谢。

PPO 与优势估计分别参考[原始 PPO 论文](https://arxiv.org/abs/1707.06347)和 [GAE 论文](https://arxiv.org/abs/1506.02438)。独立 Duet 设计参考 [RoboDuet](https://locomanip-duet.github.io/)，具体扩展及验证状态见该实验文档。

引用元数据见 [CITATION.cff](CITATION.cff)。使用继承框架时也请引用上游项目。

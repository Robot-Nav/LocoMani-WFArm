# WQAC · 四轮足机械臂移动操作

[English](README.md) · **简体中文**　|　[IK-QP-Duet](https://github.com/Robot-Nav/LocoMani-WFArm/tree/IK-QP-Duet) · [WQM-MC](https://github.com/Robot-Nav/LocoMani-WFArm/tree/WQM-MC)

[![License](https://img.shields.io/badge/License-Apache%202.0-2563eb.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.7-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Isaac Lab](https://img.shields.io/badge/Isaac%20Lab-2.3.2-598000?logo=nvidia&logoColor=white)](https://github.com/isaac-sim/IsaacLab)
[![MuJoCo](https://img.shields.io/badge/MuJoCo-3.x-007C83)](https://github.com/google-deepmind/mujoco)

四轮足机械臂移动操作训练框架，包含 IK-QP-Duet（全身逆运动学、在线二次规划与横滚、俯仰二维引导的残差 PPO）、WQM-MC（22 维全身策略、师生训练与双 Critic PPO），支持 Isaac Lab 训练与 MuJoCo 跨仿真评测。

底盘向前走 10 厘米，夹爪还要对准工作台上的同一个点。车身水平直行时，机械臂需要相对机身向后补偿 10 厘米。遇到转弯、俯仰或轮胎打滑，补偿方向和幅度都会变化。

**WQAC**（Wheeled Quadruped–Arm Coordination）用 W2 四轮足底盘和 Piper-X 六轴机械臂研究这类问题。实验同时记录工具中心点（TCP）的跟踪误差和底盘的实际运动。若机器人靠停在原地保持工具稳定，指定移动的任务仍会判为失败。

## 两条训练路线

仓库有两个训练分支。默认分支 `IK-QP-Duet` 在全身控制器上学习残差，`WQM-MC` 直接训练全身策略。两个分支都包含中英文说明、源码、仿真接口和启动脚本，模型权重和观测格式互不通用。

|  | [IK-QP-Duet · V1](https://github.com/Robot-Nav/LocoMani-WFArm/tree/IK-QP-Duet) | [WQM-MC · V2](https://github.com/Robot-Nav/LocoMani-WFArm/tree/WQM-MC) |
| --- | --- | --- |
| 研究问题 | 全身控制器已经可以跟踪目标时，学习还能改善多少？ | 直接学习轮、腿和臂的动作，能否在移动中跟踪工具轨迹？ |
| 策略输出 | 10 维残差，修正姿态偏好和底盘速度 | 22 维全身动作，12 个腿关节、4 个轮子、6 个臂关节 |
| 目标 | 固定六维位姿，支持规划接近和底盘往返 | 三维位置或六维位姿，支持指定底盘速度和自主接近 |
| 不加载权重时 | 运行规划、逆运动学、在线 QP 和轮控，残差为零 | 发送零归一化动作，底层驱动仍工作 |
| 选模 | 第 0 轮零残差可入选 | 第 0 轮仅作对照，只选学生策略 |

两个版本都在平地短程任务上以 50 Hz 控制，每个控制步含 16 个物理子步。夹爪保持固定开度。当前代码研究运动跟踪，尚未验证抓取、接触力控制和实机精度。仓库不提供已收敛权重。

## 控制与学习

### IK-QP-Duet · 全身 IK、在线 QP 与残差 PPO

本项目中的 **Duet** 指机身横滚和俯仰的二维姿态引导。[单个 Actor](https://github.com/Robot-Nav/LocoMani-WFArm/blob/IK-QP-Duet/wqac/v1/policy.py) 输出全部 10 维残差，两个 Critic 分别估计末端跟踪和底盘运动的回报。

[规划器](https://github.com/Robot-Nav/LocoMani-WFArm/blob/IK-QP-Duet/wqac/v1/planner.py)枚举直行、原地偏航及组合路线，在预期的接近终点和作业行程另一端求解逆运动学（IK）。腿部解析 IK 将支撑约束下的腿关节表示为机身姿态的函数，留下横滚、俯仰、高度及六个臂关节，共九个变量。

[在线求解器](https://github.com/Robot-Nav/LocoMani-WFArm/blob/IK-QP-Duet/wqac/v1/solver.py)在名义姿态附近求解带上下界的二次规划。

$$
\begin{aligned}
\min_{\Delta q}\quad &
\tfrac12 \lVert W(J\Delta q-e)\rVert_2^2
+ \tfrac12 \Delta q^\top D\Delta q
+ \tfrac12(\Delta q-r)^\top P(\Delta q-r)\\
\text{s.t.}\quad & l \leq \Delta q \leq u .
\end{aligned}
$$

$J$ 是 TCP 雅可比矩阵，$e$ 为经过反馈修正的位姿误差。$W$ 调节任务权重，$D$ 提供阻尼，$P$ 控制姿态偏好。策略前八维给出横滚、俯仰及六个臂关节的偏好偏移，组成 $r$ 时将高度项置零。后两维修正纵向速度和偏航速度。QP 后还要限制关节变化率，并检查支撑与碰撞。

规划器拒绝的请求仍计入总数。评估残差收益时，要分别看规划通过率、执行成功率和共同成功任务上的跟踪误差。

### WQM-MC · 师生学习与全身 PPO

[统一策略](https://github.com/Robot-Nav/LocoMani-WFArm/blob/WQM-MC/wqac/v2/policy.py)从随机参数训练，直接输出腿、臂的位置偏移和轮速指令。它不调用 IK 或 QP，也没有预拟合的目标到动作映射。

教师编码器 $E_\phi$ 用仿真特权信息学习 32 维特征。切换到学生阶段后冻结教师编码器，学生估计器 $G_\psi$ 用最近 10 帧指令、IMU、关节反馈与历史动作预测这些特征。

$$
z_t=E_\phi(s_t^{\mathrm{priv}}),\qquad
\hat z_t=G_\psi(o_{t-9:t}),\qquad
L_{\mathrm{est}}=\frac{1}{32}
\left\lVert \hat z_t-\operatorname{stopgrad}(z_t)\right\rVert_2^2 .
$$

学生继承动作网络并继续用 PPO 训练。导出的策略只需要学生输入。每帧 118 维，按时间从早到晚拼接为 1180 维。

[操作奖励](https://github.com/Robot-Nav/LocoMani-WFArm/blob/WQM-MC/wqac/v2/task.py)随位置精度提高而增加朝向的贡献，并考核末端速度。运动奖励考核底盘速度、带方向的行程、支撑、滑移和能耗。固定目标、移动目标、启停、左右偏航、短程横移与自主接近逐步加入训练。持续横移能力仍需单独验证。

### 两路价值估计怎样更新同一个策略

运动和操作各有一个价值网络，分别计算广义优势估计（GAE）。在有效样本内标准化后等权平均，得到 $\bar A_t$。PPO 用新旧策略的联合动作概率比 $\rho_t$ 构造裁剪目标。

$$
\bar A_t=\frac12\sum_{k\in\{\mathrm{tcp},\mathrm{base}\}}
\frac{A_t^k-\mu_k}{\max(\sigma_k,10^{-5})},\qquad
\rho_t=\frac{\pi_\theta(a_t\mid o_t)}{\pi_{\mathrm{old}}(a_t\mid o_t)} .
$$

$$
L_{\mathrm{clip}}=\mathbb{E}_t\left[
\min\left(\rho_t\bar A_t,\operatorname{clip}(\rho_t,0.8,1.2)\bar A_t\right)\right].
$$

两版均使用 $\gamma=0.99$、$\lambda=0.95$。超时截断使用环境重置前的下一步价值，失败终止不再引入未来价值。两路优势分开标准化，可以减小奖励数值尺度对更新方向的影响。

## 运行

### 1. 获取源码

下列命令任选一条，然后进入对应的 `ik-qp-duet` 或 `wqm-mc` 目录。后续命令均在所选分支根目录运行。

```bash
git clone --depth 1 --branch IK-QP-Duet https://github.com/Robot-Nav/LocoMani-WFArm.git ik-qp-duet
git clone --depth 1 --branch WQM-MC https://github.com/Robot-Nav/LocoMani-WFArm.git wqm-mc
```

### 2. 准备依赖与机器人资产

| 用途 | 依赖 |
| --- | --- |
| CPU 训练和回放 | Python 3.11、PyTorch、NumPy、MuJoCo 3.x |
| GPU 并行训练 | 另需支持 CUDA 的 PyTorch、Isaac Sim、Isaac Lab。同一环境仍需 MuJoCo |
| 训练曲线 | 可选安装 TensorBoard，在训练命令后加 `--tensorboard` |

本地检查使用 Python 3.11、PyTorch 2.7、NumPy 1.26、MuJoCo 3.10、Isaac Sim 5.1 与 Isaac Lab 2.3.2。先在对应环境中安装适合设备的 PyTorch，再运行下列命令。

```bash
python -m pip install -r requirements.txt
export WQAC_PYTHON="$(command -v python)"
export WF_W2_ARM_ASSET_DIR=/path/to/w2-arm
```

**公开仓库仅提供训练源码。** 请自行准备有权使用的 W2 资产包，保持资源引用的相对路径。缺少模型时仍可运行 `train --help` 和 `evaluate --help`，物理仿真需要完整资产。

| 外部资产包中的路径 | 内容 |
| --- | --- |
| `urdf/w2-arm.urdf` 及其网格 | 机构、惯量、碰撞与关节限制 |
| `config/robot.json` | 关节顺序和默认关节位置 |
| `config/robot_calibration.json` | TCP 父连杆和偏移 |
| `config/operating_limits.json` | 机械臂运行限位 |
| `config/wqac_training.json` | 初始高度 `initial_base_height_m` 和 `arm_joint2_upper_rad`。V1 另需 `arm_keepout_m`、`tool_keepout_m`、`height_cap`、`training_poses`、`route_pose`、`validation_pose` |

V1 的 `arm_keepout_m` 对应四个臂部包络半径，`height_cap` 依次给出机身高度上界、横滚与俯仰修正系数。位姿数组按 `[x,y,z,qw,qx,qy,qz]` 排列，位置用米，旋转用单位四元数。`training_poses` 为多组位姿，其余两项各为一组。

### 3. 先用 MuJoCo 检查训练流程

只运行所在分支对应的命令。两轮短测检查采样、参数更新和导出，不做选模，不生成 `best.pt`。

```bash
# IK-QP-Duet
bash scripts/wqac.sh v1 train --backend mujoco --num-envs 8 --iterations 2 --eval-every 0

# WQM-MC
bash scripts/wqac.sh v2 train --backend mujoco --num-envs 8 --iterations 2 \
  --teacher-iterations 1 --target-mode mixed --eval-every 0
```

### 4. 在 Isaac Lab 训练，在 MuJoCo 复测

将下面的路径替换为包含 `setup_conda_env.sh` 的 Isaac Sim 目录和包含 `source/isaaclab` 的 Isaac Lab 源码目录。

```bash
export WF_ISAAC_ROOT=/path/to/isaacsim
export WF_ISAACLAB_ROOT=/path/to/IsaacLab
```

**IK-QP-Duet** 的两条回放命令使用相同任务，分别测量零残差和选出的策略。

```bash
bash scripts/wqac.sh v1 train --backend isaac --num-envs 32 --iterations 3000 --output logs/v1-run
bash scripts/wqac.sh v1 evaluate --backend mujoco
bash scripts/wqac.sh v1 evaluate --backend mujoco --checkpoint logs/v1-run/best.pt
```

**WQM-MC** 的 5000 轮包含 3000 轮教师和 2000 轮学生。示例让同一份权重兼顾位置与位姿，最后一条命令要求工具相对起点向前 4 厘米、向左 2 厘米、向下 5 厘米。

```bash
bash scripts/wqac.sh v2 train --backend isaac --num-envs 256 --iterations 5000 \
  --teacher-iterations 3000 --target-mode mixed --output logs/v2-run
bash scripts/wqac.sh v2 evaluate --checkpoint logs/v2-run/best.pt --paired --trace
bash scripts/wqac.sh v2 evaluate --checkpoint logs/v2-run/best.pt --offset 0.04 0.02 -0.05
```

`--target-mode pose` 为默认六维位姿，`xyz` 只考核位置，`mixed` 按回合混合两者。目标来源与选择训练模式无关。上层可以接收人工指令、相机或雷达结果，再用 [TargetAdapter](https://github.com/Robot-Nav/LocoMani-WFArm/blob/WQM-MC/wqac/v2/targets.py) 统一到固定作业系。移动传感器需要采集时刻的坐标变换。只给出一个绝对坐标且起点未知时，无法确定所需位移。

### 5. 查看结果

- `--output` 指向新目录。续训时用 `--resume` 指向原目录，保持后端与训练配置一致。`--iterations` 表示累计轮数。
- 两版都写入 `latest.pt`。启用验证后，V1 用 `best.json` 记录选模依据，V2 用 `selection.json`。V1 导出的 `wqac_actor.ts.pt` 需要配合规划器和控制器运行。V2 导出 `frame_encoder.pt`、`actor.pt` 和 `actor.json`。
- 独立评测结果保存在 `outputs/wqac/` 下。V2 的 `--paired` 对同一任务分别进行常规与扰动回放，`--trace` 保存时间序列。指定底盘运动时，至少 75% 的运动帧要同时满足工具和速度要求。35 毫米的位置 RMSE 上限是验收阈值，实际精度以 `report.json` 为准。

## 参考与致谢

项目基于 Junjie Zhu 的 [LeggedManip Lab](https://github.com/zzzJie-Robot/LeggedManip_Lab) 扩展，感谢 [Isaac Lab](https://github.com/isaac-sim/IsaacLab)、[MuJoCo](https://github.com/google-deepmind/mujoco)、[PyTorch](https://pytorch.org/)、robot_lab 与 unitree_mujoco 社区。

- [PPO](https://arxiv.org/abs/1707.06347) 和 [GAE](https://arxiv.org/abs/1506.02438) 提供策略优化与优势估计方法。
- [WQM](https://arxiv.org/abs/2412.03012) 为师生训练、全身动作和奖励优先级设计提供参考。
- [Multi-critic Learning](https://proceedings.mlr.press/v305/vijayan25a.html) 启发了分组价值估计和末端速度跟踪。WQM-MC 针对 W2 采用两个价值网络，训练配置和观测接口与论文有差异。

源码采用 [Apache License 2.0](LICENSE)，保留[上游声明](NOTICE)。许可范围不含外部机器人模型、网格与标定数据。

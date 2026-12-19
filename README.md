# WQAC · Wheeled Quadruped–Arm Coordination

**English** · [简体中文](README_CN.md)　|　[IK-QP-Duet](https://github.com/Robot-Nav/LocoMani-WFArm/tree/IK-QP-Duet) · [WQM-MC](https://github.com/Robot-Nav/LocoMani-WFArm/tree/WQM-MC)

[![License](https://img.shields.io/badge/License-Apache%202.0-2563eb.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.7-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Isaac Lab](https://img.shields.io/badge/Isaac%20Lab-2.3.2-598000?logo=nvidia&logoColor=white)](https://github.com/isaac-sim/IsaacLab)
[![MuJoCo](https://img.shields.io/badge/MuJoCo-3.x-007C83)](https://github.com/google-deepmind/mujoco)

四轮足机械臂移动操作训练框架，包含 IK-QP-Duet（全身逆运动学、在线二次规划与横滚、俯仰二维引导的残差 PPO）、WQM-MC（22 维全身策略、师生训练与双 Critic PPO），支持 Isaac Lab 训练与 MuJoCo 跨仿真评测。

Imagine moving the base forward 10 cm while keeping a tool over a mark on a workbench. On a level floor, with the heading fixed, the arm must move the tool back 10 cm relative to the base. Turning, pitching or slipping changes the compensation required.

WQAC studies this problem with a W2 wheeled quadruped and a six-axis Piper-X arm. Each run measures both tool center point (TCP) tracking and actual base motion. When a task calls for travel, a robot that keeps the tool steady by standing still fails the motion test.

## Choose a branch

The repository has two training branches. The default branch, `IK-QP-Duet`, learns corrections to a model-based controller. Choose `WQM-MC` to train a whole-body policy directly. Both branches include a bilingual guide, simulation interfaces and a launcher. Their checkpoint formats and observations differ.

| | [IK-QP-Duet · V1](https://github.com/Robot-Nav/LocoMani-WFArm/tree/IK-QP-Duet) | [WQM-MC · V2](https://github.com/Robot-Nav/LocoMani-WFArm/tree/WQM-MC) |
| --- | --- | --- |
| Research question | How much can a learned residual improve a working controller? | Can one policy coordinate the wheels, legs and arm while following a tool trajectory? |
| Policy output | 10 corrections to posture preferences and base velocity | 22 actions for 12 leg joints, four wheels and six arm joints |
| Goals | Fixed 6D pose, planned approach and reciprocating travel | 3D position or 6D pose, with a commanded base velocity or autonomous approach |
| Without a checkpoint | Planner, inverse kinematics, online QP and wheel control with zero residuals | Zero normalized actions with the low-level drives active |
| Model selection | The initial zero-residual controller can win | Only trained students are eligible |

Both stacks issue commands at 50 Hz, using 16 physics substeps per control cycle. The experiments cover short motions on level ground with a fixed gripper opening. Grasping, contact-force regulation and hardware accuracy remain unverified. The repository ships source code without trained weights.

## Algorithms

### IK-QP-Duet · Whole-body IK, online QP and residual PPO

In this project, **Duet** refers to the two axes of body attitude guidance, roll and pitch. A [single actor](https://github.com/Robot-Nav/LocoMani-WFArm/blob/IK-QP-Duet/wqac/v1/policy.py) outputs all ten residuals. Two critics estimate returns for TCP tracking and base motion separately.

The [planner](https://github.com/Robot-Nav/LocoMani-WFArm/blob/IK-QP-Duet/wqac/v1/planner.py) considers straight approaches, in-place yaw and combinations of the two. It solves inverse kinematics at arrival and at the far end of the requested stroke. Analytical leg IK eliminates the stance joints, leaving nine variables for roll, pitch, body height and the six arm joints.

The [online solver](https://github.com/Robot-Nav/LocoMani-WFArm/blob/IK-QP-Duet/wqac/v1/solver.py) linearizes TCP motion about the nominal posture and solves a box-constrained quadratic program.

$$
\begin{aligned}
\min_{\Delta q}\quad &
\tfrac12 \lVert W(J\Delta q-e)\rVert_2^2
+ \tfrac12 \Delta q^\top D\Delta q
+ \tfrac12(\Delta q-r)^\top P(\Delta q-r)\\
\text{s.t.}\quad & l \leq \Delta q \leq u .
\end{aligned}
$$

$J$ is the TCP Jacobian and $e$ is the feedback-corrected pose error. $W$ weights the task dimensions, $D$ adds damping and $P$ sets the cost of departing from the preferred posture. Eight policy outputs adjust roll, pitch and arm preferences in $r$. The height entry stays zero. The other two outputs correct forward and yaw velocities. Rate limits, support checks and collision checks apply to the resulting commands.

Rejected goals stay in the evaluation denominator. To judge the value of learning, compare planning coverage, execution success and tracking error on requests completed by both policies.

### WQM-MC · Teacher–student training and whole-body PPO

A [single actor](https://github.com/Robot-Nav/LocoMani-WFArm/blob/WQM-MC/wqac/v2/policy.py) learns leg and arm position offsets and wheel speeds from random initialization. It has no IK or QP path and no pre-fitted target-to-action mapping.

The teacher uses an encoder $E_\phi$ to learn 32 latent features from privileged simulator observations. The student inherits the action network. With the teacher encoder frozen, the student estimator $G_\psi$ predicts those features from ten frames of commands, IMU readings, joint feedback and previous actions.

$$
z_t=E_\phi(s_t^{\mathrm{priv}}),\qquad
\hat z_t=G_\psi(o_{t-9:t}),\qquad
L_{\mathrm{est}}=\frac{1}{32}
\left\lVert \hat z_t-\operatorname{stopgrad}(z_t)\right\rVert_2^2 .
$$

PPO continues to optimize the action network during student training. At inference, the student takes 118 features per frame, flattened from oldest to newest into 1,180 inputs.

The [manipulation reward](https://github.com/Robot-Nav/LocoMani-WFArm/blob/WQM-MC/wqac/v2/task.py) gives orientation more weight as position accuracy improves and also scores TCP velocity. Locomotion rewards depend on speed, signed travel, support, slip and power. The curriculum gradually introduces turns, stops, moving targets, short lateral shifts and autonomous reaches. Continuous sideways travel remains unverified.

### Two critics, one policy update

The locomotion and manipulation critics each produce a generalized advantage estimate (GAE). Each stream is standardized over active samples before taking their mean. The clipped PPO objective uses the joint action likelihood ratio $\rho_t$.

$$
\bar A_t=\frac12\sum_{k\in\{\mathrm{tcp},\mathrm{base}\}}
\frac{A_t^k-\mu_k}{\max(\sigma_k,10^{-5})},\qquad
\rho_t=\frac{\pi_\theta(a_t\mid o_t)}{\pi_{\mathrm{old}}(a_t\mid o_t)} .
$$

$$
L_{\mathrm{clip}}=\mathbb{E}_t\left[
\min\left(\rho_t\bar A_t,\operatorname{clip}(\rho_t,0.8,1.2)\bar A_t\right)\right].
$$

Both implementations use $\gamma=0.99$ and $\lambda=0.95$. A time limit bootstraps from the last observation before reset. A terminal failure contributes no future value. Normalizing the streams separately reduces the influence of their different reward scales.

## Running the code

### 1. Get the training source

Choose one command and enter the corresponding `ik-qp-duet` or `wqm-mc` directory. Run the remaining commands from that checkout.

```bash
git clone --depth 1 --branch IK-QP-Duet https://github.com/Robot-Nav/LocoMani-WFArm.git ik-qp-duet
git clone --depth 1 --branch WQM-MC https://github.com/Robot-Nav/LocoMani-WFArm.git wqm-mc
```

### 2. Prepare the environment and robot assets

| Workflow | Dependencies |
| --- | --- |
| CPU training and replay | Python 3.11, PyTorch, NumPy and MuJoCo 3.x |
| Parallel GPU training | CUDA-enabled PyTorch, Isaac Sim and Isaac Lab, with MuJoCo in the same environment |
| Training curves | Optional TensorBoard, enabled with `--tensorboard` |

The local checks used Python 3.11, PyTorch 2.7, NumPy 1.26, MuJoCo 3.10, Isaac Sim 5.1 and Isaac Lab 2.3.2. Install the appropriate PyTorch build for your device first.

```bash
python -m pip install -r requirements.txt
export WQAC_PYTHON="$(command -v python)"
export WF_W2_ARM_ASSET_DIR=/path/to/w2-arm
```

**The public branches require a separately supplied robot bundle.** Use a model you have permission to run and preserve relative mesh paths. The command-line help works without a model. Physics simulation requires the following files.

| Path in the external bundle | Purpose |
| --- | --- |
| `urdf/w2-arm.urdf` and its referenced meshes | Kinematics, inertia, collisions and joint limits |
| `config/robot.json` | Motor order and default joint positions |
| `config/robot_calibration.json` | TCP parent link and offset |
| `config/operating_limits.json` | Arm operating limits |
| `config/wqac_training.json` | `initial_base_height_m` and `arm_joint2_upper_rad`. V1 also reads `arm_keepout_m`, `tool_keepout_m`, `height_cap`, `training_poses`, `route_pose` and `validation_pose` |

For V1, `arm_keepout_m` holds four arm clearance radii. The three `height_cap` entries are the height intercept and the roll and pitch coefficients. Poses use `[x,y,z,qw,qx,qy,qz]` with metres and unit quaternions. `training_poses` is a list of poses. The route and validation entries each hold a single pose.

### 3. Check the loop with MuJoCo

Run the command for your branch. These two-iteration checks exercise sampling, updates and export. They skip model selection, so they do not create `best.pt`.

```bash
# IK-QP-Duet
bash scripts/wqac.sh v1 train --backend mujoco --num-envs 8 --iterations 2 --eval-every 0

# WQM-MC
bash scripts/wqac.sh v2 train --backend mujoco --num-envs 8 --iterations 2 \
  --teacher-iterations 1 --target-mode mixed --eval-every 0
```

### 4. Train in Isaac Lab and replay in MuJoCo

Set the paths to the Isaac Sim directory containing `setup_conda_env.sh` and the Isaac Lab checkout containing `source/isaaclab`.

```bash
export WF_ISAAC_ROOT=/path/to/isaacsim
export WF_ISAACLAB_ROOT=/path/to/IsaacLab
```

**IK-QP-Duet** runs the same replay tasks with zero residuals and with the selected checkpoint.

```bash
bash scripts/wqac.sh v1 train --backend isaac --num-envs 32 --iterations 3000 --output logs/v1-run
bash scripts/wqac.sh v1 evaluate --backend mujoco
bash scripts/wqac.sh v1 evaluate --backend mujoco --checkpoint logs/v1-run/best.pt
```

**WQM-MC** trains the teacher for 3,000 of the 5,000 iterations and the student for the remaining 2,000. This example covers both position and pose requests. The last command asks the tool to move 4 cm forward, 2 cm left and 5 cm down from its starting point.

```bash
bash scripts/wqac.sh v2 train --backend isaac --num-envs 256 --iterations 5000 \
  --teacher-iterations 3000 --target-mode mixed --output logs/v2-run
bash scripts/wqac.sh v2 evaluate --checkpoint logs/v2-run/best.pt --paired --trace
bash scripts/wqac.sh v2 evaluate --checkpoint logs/v2-run/best.pt --offset 0.04 0.02 -0.05
```

Use `--target-mode pose` for 6D poses (default), `xyz` for position alone or `mixed` for both. The perception source is independent of this choice. [TargetAdapter](https://github.com/Robot-Nav/LocoMani-WFArm/blob/WQM-MC/wqac/v2/targets.py) converts upstream goals into a fixed work frame. For a moving sensor, supply its transform at capture time. An absolute point alone cannot specify a displacement if the starting point is unknown.

### 5. Inspect results

- `--output` starts a new directory. To resume, replace it with `--resume` and the existing directory. Keep the backend and training configuration unchanged. `--iterations` is the cumulative total.
- Both branches save `latest.pt`. With validation enabled, V1 records selection in `best.json` and V2 in `selection.json`. V1 exports `wqac_actor.ts.pt` for use with its planner and controller. V2 exports `frame_encoder.pt`, `actor.pt` and `actor.json`.
- Independent evaluation writes to `outputs/wqac/`. For V2, `--paired` repeats each request under a fixed disturbance and `--trace` saves time series. During commanded motion, at least 75% of moving frames must satisfy both TCP and velocity tolerances. The 35 mm position RMSE limit is an acceptance criterion. Read `report.json` for measured accuracy.

## References and acknowledgements

WQAC extends Junjie Zhu’s [LeggedManip Lab](https://github.com/zzzJie-Robot/LeggedManip_Lab). We thank the [Isaac Lab](https://github.com/isaac-sim/IsaacLab), [MuJoCo](https://github.com/google-deepmind/mujoco), [PyTorch](https://pytorch.org/), robot_lab and unitree_mujoco communities.

- [PPO](https://arxiv.org/abs/1707.06347) and [GAE](https://arxiv.org/abs/1506.02438) underpin the policy updates and advantage estimates.
- [WQM](https://arxiv.org/abs/2412.03012) informed the teacher–student design, whole-body action space and reward priorities.
- [Multi-critic Learning](https://proceedings.mlr.press/v305/vijayan25a.html) informed the reward grouping and tool velocity objectives. WQM-MC uses two critics and adapts the observation and training setup to W2.

The source is distributed under the [Apache License 2.0](LICENSE) with the [upstream notices](NOTICE). External robot models, meshes and calibration data remain under their respective owners’ terms.

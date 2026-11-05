# LocoMani-WFArm

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Isaac Lab](https://img.shields.io/badge/Isaac%20Lab-RL%20Training-76B900)](https://github.com/isaac-sim/IsaacLab)
[![PyTorch](https://img.shields.io/badge/PyTorch-Policy%20Learning-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![MuJoCo](https://img.shields.io/badge/MuJoCo-Sim2Sim-009688)](https://mujoco.org/)
[![PPO](https://img.shields.io/badge/Algorithm-PPO-6554C0)](https://arxiv.org/abs/1707.06347)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

**[English](README.md) | [简体中文](README_CN.md)** · [中文项目分析](PROJECT_ANALYSIS_CN.md) · [Documentation](docs/README.md)

Reinforcement learning for wheel-legged mobile manipulation. LocoMani-WFArm brings chassis velocity tracking, six-axis arm control, and gripper opening into a shared training and evaluation pipeline built on Isaac Lab, RSL-RL, and MuJoCo.

The code extends [LeggedManip Lab](https://github.com/zzzJie-Robot/LeggedManip_Lab). The distribution is named `LocoMani-WFArm`; the Python package remains `LeggedManip_Lab` for task and checkpoint compatibility. Upstream copyright notices and the Apache-2.0 license are retained.

## Repository scope

This is a **source-only distribution**: training code, task configurations, evaluation tools, tests, and documentation. Robot URDF/USD/MJCF files, meshes, CAD, calibration bundles, generated workspaces, checkpoints, logs, videos, and historical reports are excluded. Simulation requires a compatible asset bundle supplied separately; policy replay also requires your own checkpoint and its saved configuration. See [asset setup](docs/ASSETS.md).

This repository does not ship a pretrained policy or certify physical robot performance. Evaluation scripts report measurements for a particular model, configuration, and test protocol.

## What is included

| Component | Purpose | Entry point |
|---|---|---|
| Isaac Lab tasks | Parallel Flat and WBC training | `scripts/rsl_rl/train.py` |
| WF policy | 23 motor commands, optional split base/arm heads and velocity observer | `scripts/rsl_rl/wf_actor.py` |
| Grouped PPO | Shared whole-body advantage, branch likelihoods, optional KL protection | `scripts/rsl_rl/wf_grouped_ppo.py` |
| Workspace learning | Collision-checked target generation and supervised initialization | `scripts/build_wf_arm_workspace.py` |
| MuJoCo | Checkpoint inference and independent physical metrics | `mujoco/deploy/deploy_mujoco/wf_arm_tbot/` |
| Rough experiment | Terrain-aware critic and Flat behavior retention | `experiments/rough/` |
| Workspace coverage | Empirical reachable-space sampling | `experiments/workspace90/` |
| Duet experiment | Separate locomotion/coordinator policies; unvalidated research code | `experiments/duet_wbc/` |

The inherited configurations cover AGO-Z1, B1-Z1, B2-Z1, GO1-ARX5, GO1-WX250S, GO2-ARX5, and GO2-PIPER. Their robot assets are also excluded. The WF extension registers `WF-ARM-TBOT-Flat`, `WF-ARM-TBOT-WBC`, and their `-Play` variants. Rough is registered separately by its experiment entry point.

## Control and learning

The WF action vector contains 12 leg position commands, 4 wheel velocity commands, 6 arm position commands, and 1 gripper opening command. The gripper command drives two finger joints, so the physical joint count differs from the action count.

Each policy observation frame has 91 values: angular velocity, gravity projection, 20 position channels, 24 joint velocities, 23 previous actions, velocity/TCP/gripper commands, and TCP feedback. Three term-wise histories form the **273-dimensional actor input**. The baseline critic has **122 inputs**, including simulator linear velocity, effort, and wheel contact forces. Continuous wheel angles are omitted from position feedback.

The baseline physics timestep is 5 ms with four substeps per policy action: **50 Hz control**. Saved checkpoints may select an explicit integration profile while retaining the same control period.

For PPO, the clipped objective is

$$
L_{\mathrm{clip}}(\theta)=\mathbb{E}_t\left[\min\left(r_t(\theta)\hat A_t,\operatorname{clip}(r_t(\theta),1-\epsilon,1+\epsilon)\hat A_t\right)\right],
\qquad r_t=\frac{\pi_\theta(a_t\mid o_t)}{\pi_{\theta_{\mathrm{old}}}(a_t\mid o_t)}.
$$

The optional grouped variant sums clipped objectives over base, arm, and gripper likelihoods, using the same whole-body advantage. It also supports branch-specific gradient limits, learning rates, and KL-based step rollback/backtracking. These options are training variants, not a claim of equivalence to standard joint-likelihood PPO.

In Flat mode, TCP pose is expressed relative to the arm base. WF WBC uses arm-base-relative X/Y and orientation, with world height measured relative to the environment origin. The complete derivation, reward definitions, GAE, kinematics, and limitations are in the [Chinese analysis](PROJECT_ANALYSIS_CN.md) and [frame guide](docs/WBC_MIXED_FRAME.md).

## Installation

Use a dedicated Isaac Lab environment. The existing code targets an Isaac Sim 5.1 / Python 3.11 generation of the framework; compatibility depends on both the Isaac Lab revision and the RSL-RL API. The WF config has older `ActorCritic` and newer separate actor/critic schema branches; the inherited seven-platform configs use the newer schema. Custom WF optimizer hooks still depend on RSL-RL internals. An unpinned current `main` checkout is not a reproducible environment.

Follow the [official Isaac Lab installation guide](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/index.html), then use a compatible revision and record its commit. See the [dependency and compatibility guide](docs/INSTALLATION.md) before changing simulator or RSL-RL versions.

From this repository root, inside that environment:

```bash
git clone https://github.com/Robot-Nav/LocoMani-WFArm.git
cd LocoMani-WFArm
python -m pip install -e source/LocoMani-WFArm
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt
```

For standalone MuJoCo inference, install [its requirements](mujoco/deploy/deploy_mujoco/wf_arm_tbot/requirements.txt). TD3 comparisons additionally require `requirements-td3.txt`.

## Run

First provide the private asset bundle. `WF_ARM_TBOT_ASSET_DIR` points to a bundle root containing `urdf/`, `config/`, `meshes/`, and its integrity-check tools. The external directory must be writable for conversion caches. The asset guide describes additional files required by workspace and historical-baseline workflows.

```bash
export WF_ARM_TBOT_ASSET_DIR=/absolute/path/to/private/wf-arm-tbot
python scripts/check_wf_arm_tbot.py
python scripts/list_envs.py
```

Start with a small environment count, then scale to GPU capacity:

```bash
python scripts/rsl_rl/train.py \
  --task WF-ARM-TBOT-Flat --num_envs 64 --headless --max_iterations 1000

python scripts/rsl_rl/train.py \
  --task WF-ARM-TBOT-WBC --num_envs 64 --headless --max_iterations 1000
```

For resume, Play, and MuJoCo, set the checkpoint to your own model. It must have adjacent `params/agent.yaml` and `params/env.yaml` files and any referenced private workspace bank. Flat and WBC checkpoints use different frame conventions.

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

Measure both yaw directions and both physics engines; inspect all gates in the output reports:

```bash
python scripts/evaluate_wf.py \
  --backend mujoco --checkpoint "$CHECKPOINT" --mode wbc \
  --speed 0.2 --yaw 0.2 --duration 20 --seeds 3 --report outputs/eval_mujoco.json
```

Repeat with `--backend isaac`, and with `--mirror-yaw` for each backend. Folded-workspace policies additionally use `--folded-workspace`. These commands define a procedure; they do not guarantee that a trained candidate will pass.

## Checks

The publication checks need no simulator or private assets:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests/test_wf_acceptance.py tests/test_release.py
python scripts/prepare_release.py
python scripts/publish_github.py
```

The second command creates the audited snapshot in `.release/LocoMani-WFArm/`; the third prints a publication plan without network writes. Asset-dependent regression tests require the matching private bundle and training dependencies. The Duet experiment is excluded from automated runtime checks because it has not been validated.

## Documentation

- [中文项目分析：算法、公式、工程链路](PROJECT_ANALYSIS_CN.md)
- [Installation and dependency matrix](docs/INSTALLATION.md)
- [Private assets and reproducibility](docs/ASSETS.md)
- [WF training and evaluation](docs/WF_ARM_TBOT_CN.md)
- [Workspace learning](docs/WF_ARM_WORKSPACE_CN.md)
- [Private GitHub publishing](docs/PUBLISHING.md)

## License and acknowledgements

Code is distributed under [Apache-2.0](LICENSE), subject to the retained upstream notices in [NOTICE](NOTICE). The code license does not grant rights to excluded robot assets or third-party models.

This project builds on [LeggedManip Lab](https://github.com/zzzJie-Robot/LeggedManip_Lab) by Junjie Zhu, [Isaac Lab](https://github.com/isaac-sim/IsaacLab), [RSL-RL](https://github.com/leggedrobotics/rsl_rl), [PyTorch](https://pytorch.org/), and [MuJoCo](https://github.com/google-deepmind/mujoco). Upstream acknowledgements to [robot_lab](https://github.com/fan-ziqi/robot_lab) and [unitree_mujoco](https://github.com/unitreerobotics/unitree_mujoco) are retained. PPO follows [Schulman et al., 2017](https://arxiv.org/abs/1707.06347); advantage estimation follows [GAE](https://arxiv.org/abs/1506.02438). The independent Duet design is inspired by [RoboDuet](https://locomanip-duet.github.io/).

Citation metadata is provided in [CITATION.cff](CITATION.cff). When using the inherited framework, also cite the upstream project.

# Installation and dependency compatibility / 安装与依赖

[中文 README](../README_CN.md) · [English README](../README.md)

## Runtime layers

| Layer | Dependencies | Compatibility note |
|---|---|---|
| Isaac training | Isaac Sim, Isaac Lab, PyTorch, RSL-RL, Gymnasium, TensorDict | Install as a compatible environment before the project |
| Project utilities | NumPy, SciPy, PyYAML, psutil, prettytable, toml | `requirements.txt` |
| Standalone inference | MuJoCo, NumPy, PyTorch, PyYAML | Deployment requirements; Isaac Lab is unnecessary |
| Optional control | pynput, Linux evdev | Keyboard / gamepad |
| Optional TD3 | Stable-Baselines3 | `requirements-td3.txt` |
| Development | pytest, Ruff, pre-commit | `requirements-dev.txt` |

The source historically targets Isaac Sim 5.1.0 with Python 3.11. This is the intended runtime generation, not a newly tested version matrix. The [official installation documentation](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/index.html) describes current framework installation; select the revision appropriate to this code instead of automatically installing the latest `main`.

WF configuration checks for `RslRlMLPModelCfg` to choose separate actor/critic models or the older `ActorCritic` schema. The inherited seven-platform configs use the newer schema. WF custom policies and optimizer hooks use RSL-RL internals; schema detection alone does not establish full runtime compatibility. The training script's minimum-version check also does not prove compatibility with every later release.

No universal frozen environment is included. When reproducing an experiment, record the Isaac Lab commit, Isaac Sim version, RSL-RL version, Python/PyTorch/CUDA versions, GPU driver, asset hashes, command, seed, checkpoint and saved configuration. Do not copy the formerly documented `isaaclab >= 4.5` claim: that confused the simulator generation with the Lab package version.

## Install in the selected Isaac environment

```bash
python -m pip install -e source/LocoMani-WFArm
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt
python -m pip show isaacsim isaaclab rsl-rl-lib torch mujoco
```

Install the optional TD3 backend separately:

```bash
python -m pip install -r requirements-td3.txt
```

Standalone MuJoCo environment:

```bash
python -m pip install -r mujoco/deploy/deploy_mujoco/wf_arm_tbot/requirements.txt
```

## Interpreter selection

Orchestration scripts default to the running interpreter. If the two simulators use different environments, set:

```bash
export WF_TRAIN_PYTHON=/absolute/path/to/isaac/environment/bin/python
export WF_MUJOCO_PYTHON=/absolute/path/to/mujoco/environment/bin/python
# Optional: only for a simulator installation requiring a setup script.
export WF_ISAAC_SETUP=/absolute/path/to/setup_conda_env.sh
```

For direct training commands, activate the Isaac environment first. `WF_ISAAC_SETUP` is used by the orchestration wrappers; it does not configure arbitrary direct Python invocations. The optional CTS pilot additionally requires an external CTS implementation via `--cts-source` or `WF_CTS_SOURCE`; that external project is not bundled.

## Common failures

| Symptom | Check |
|---|---|
| Asset bundle not found | `WF_ARM_TBOT_ASSET_DIR`, required URDF/config/mesh files |
| Missing checkpoint or YAML | Explicit model path and adjacent `params/` directory |
| Unknown ActorCritic config field | Matching Isaac Lab and RSL-RL APIs |
| Policy input mismatch despite 273 values | Observation order, history layout, saved profile and normalization |
| Flat/WBC resume rejected | TCP height frame and action mapping version |
| CUDA memory exhaustion | Smaller `--num_envs`; then check simulator/runtime compatibility |
| Rough cannot find original6500 | Supply the excluded baseline bundle; see asset guide |

Installation and source checks do not substitute for a short physical run with the selected framework revision.

If pytest discovers incompatible plugins from a separate ROS/system installation, run the source-only checks with `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`. This isolates the checks from unrelated globally installed pytest plugins.

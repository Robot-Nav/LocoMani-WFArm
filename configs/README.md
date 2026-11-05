# Configuration boundary

Task and algorithm defaults are versioned in the Python source under `source/` and `experiments/`. Deployment YAML files are retained under `mujoco/deploy/`.

The original local `configs/wf_arm_tbot/` contains frozen experiment parameters, source snapshots and references to private assets/checkpoints. It is deliberately excluded from the source distribution. Rough and workspace90 workflows need compatible external inputs described in [the asset guide](../docs/ASSETS.md).

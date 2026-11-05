# Private assets and reproducibility / 私有资产与复现条件

[中文 README](../README_CN.md) · [English README](../README.md)

## Excluded from the repository

The source distribution excludes the entire `wf-arm-tbot/` asset bundle, `mujoco/robots/`, robot USD files under `source/`, and archived configuration snapshots. It also excludes all geometry/model formats, calibration and assembly data, derived workspace banks, checkpoints, policy exports, logs, reports with measured/private state, screenshots, videos, office documents, editor/account settings and credentials.

Converting URDF to MJCF/USD, embedding mesh geometry in another file, or saving sampled kinematics as JSON does not make it publishable. The release builder selects code files and a fixed documentation list; raw `data/`, `configs/wf_arm_tbot/`, `docs/validation/` and historical snapshots are omitted.

The release contains control code and algorithm settings. Wheel contact geometry and the default TCP pose are derived from the external URDF at runtime rather than stored as model-specific FK constants in source. It does not recreate the full private CAD or calibration package.

## WF asset bundle

Provide a compatible bundle locally or point `WF_ARM_TBOT_ASSET_DIR` to its root:

```text
private/wf-arm-tbot/
├── urdf/                  # Required robot URDF used by robot_spec.py
├── config/                # robot.json, robot_calibration.json, assembly and operating-limit inputs
├── meshes/                # Meshes referenced by the URDF
├── tools/                 # check_assets.py and bundle validation helpers
├── provenance/            # Bundle manifest required by integrity checks
└── .isaaclab_cache/        # Generated locally; never committed
```

```bash
export WF_ARM_TBOT_ASSET_DIR=/absolute/path/to/private/wf-arm-tbot
python scripts/check_wf_arm_tbot.py
```

The expected URDF filename is defined in `assets/wf_arm_tbot/robot_spec.py`. The bundle must match the joint order, body names, TCP convention and gripper convention used by the training code. The integrity checker executes the bundle's own validation tool, so use a trusted bundle. The directory must allow local model conversion caches.

Most WF loaders resolve this environment variable. Some historical snapshot/fingerprint workflows additionally inspect a repository-root `wf-arm-tbot/` bundle; use the expected local layout for those workflows. This directory stays excluded from Git and from the release allowlist. The other seven platforms reference their own separately supplied asset paths.

## Workspace files

Workspace JSON files are generated from private geometry and are excluded. Generate them with the supplied tools, or restore the exact file referenced by your checkpoint's `commands.ee_pose.workspace_file`. Keep their hashes with local experiment records. Moving a checkpoint does not automatically rewrite saved absolute asset or workspace paths.

## Checkpoint bundle

A policy replay normally needs:

```text
run/
├── model_N.pt
└── params/
    ├── agent.yaml
    └── env.yaml
```

Some refinement paths also need supervised metadata, rehearsal references or replay files recorded in the run. The checkpoint includes observation-normalizer state; deployment must restore it. Use explicit `--checkpoint` arguments instead of relying on historical approved-model manifests, which are excluded.

Only load trusted PyTorch checkpoints and trusted simulator/configuration files. The training environment resolves Python callable references from its configuration.

## Rough and archived baselines

Rough reconstructs the exact training task from an external frozen baseline. Supply the `original6500` bundle, including its checkpoint, `params/`, integrity manifest and the files referenced by that manifest. Set `WF_BASELINE_DIR` to the bundle directory. The current code expects the historical checkpoint filename shown in `experiments/rough/config.py`; a different model requires an intentional adaptation of that configuration and fresh validation.

```bash
export WF_BASELINE_DIR=/absolute/path/to/private/original6500
python scripts/verify_wf_baseline.py
```

Workspace90 additionally needs a generated workspace bank and per-experiment profile. Those files contain asset-derived or experiment-specific information and are not distributed. Basic Flat/WBC training does not require an old pretrained baseline.

## Reproducibility limits

The source package is sufficient to inspect algorithms, run asset-independent checks, and build a training setup once matching inputs are supplied. It cannot reproduce excluded experiments by itself. Simulation and hardware claims must identify the exact asset version, checkpoint, environment, parameters and evaluation protocol used.

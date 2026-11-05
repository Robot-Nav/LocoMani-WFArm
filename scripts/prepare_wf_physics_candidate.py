"""Clone immutable policy weights into an explicit numerical physics profile."""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import torch
import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'mujoco/deploy/deploy_mujoco/wf_arm_tbot'))
import wf_arm_tbot as deploy
from wf_physics import PROFILES,validate_saved_physics


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--profile',choices=list(PROFILES),required=True)
    args=p.parse_args()
    if args.output.exists():p.error('Use a new immutable candidate directory')
    source=args.checkpoint.resolve();cfg=deploy.training_config(source)
    original_profile=cfg.get('wf_isaac_physics_profile','legacy_5ms')
    profile=PROFILES[args.profile]
    cfg['wf_isaac_physics_profile']=args.profile
    cfg['sim']['dt']=profile['physics_dt_s'];cfg['decimation']=profile['decimation']
    cfg['sim']['render_interval']=profile['decimation'];cfg['sim']['physx']['solver_type']=profile['solver_type']
    props=cfg['scene']['robot']['spawn']['articulation_props']
    props['solver_position_iteration_count']=profile['position_iterations']
    props['solver_velocity_iteration_count']=profile['velocity_iterations']
    sensor=cfg['scene']['contact_forces']
    sensor['update_period']=profile['physics_dt_s'];sensor['history_length']=profile['decimation']
    validate_saved_physics(cfg)
    args.output.mkdir(parents=True)
    shutil.copytree(source.parent/'params',args.output/'params')
    (args.output/'params/env.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))
    (args.output/'params/env.pkl').unlink(missing_ok=True)
    checkpoint=args.output/'model_0.pt';shutil.copy2(source,checkpoint)
    deploy.training_config(checkpoint)
    old,new=deploy.CheckpointActor(source),deploy.CheckpointActor(checkpoint)
    torch.set_num_threads(1);torch.manual_seed(73151)
    with torch.inference_mode():
        x=torch.randn(64,273)
        if not torch.equal(old(x),new(x)):raise RuntimeError('Physics initialization changed neural actions or normalization')
    sha=lambda file:hashlib.sha256(Path(file).read_bytes()).hexdigest()
    if sha(source)!=sha(checkpoint):raise RuntimeError('Cloned checkpoint weights are not byte-identical')
    marker=source.parent/'workspace_supervised.json'
    metadata=json.loads(marker.read_text()) if marker.exists() else {}
    metadata.update(status='numerical_physics_initialization_only_not_approved',
        source_checkpoint=str(source),source_sha256=sha(source),optimizer_must_reset=True,
        automatic_deployment=False,mean_action_preservation_max_abs=0.,
        physics_refinement=dict(old_profile=original_profile,new_profile=args.profile,
            physical_gains_mass_and_action_limits_changed=False,control_frequency_hz=50,
            model_and_normalization_byte_identical=True,full_independent_acceptance_required=True))
    (args.output/'workspace_supervised.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(json.dumps(dict(checkpoint=str(checkpoint.resolve()),profile=args.profile,
        byte_identical_weights=True,requires_independent_physical_acceptance=True)),flush=True)


if __name__=='__main__':main()

"""Reinitialize only wheel sampling; preserve every deployed motor mean exactly."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys

import torch
import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'mujoco/deploy/deploy_mujoco/wf_arm_tbot'))
import wf_arm_tbot as deploy


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--normalized-wheel-std',type=float,default=.025)
    args=p.parse_args()
    if args.output.exists():raise ValueError('Use a new immutable initialization directory')
    if not .001<=args.normalized_wheel_std<=.1:raise ValueError('Initial wheel sampling std must be in [.001,.1]')
    source=args.checkpoint.resolve();agent=yaml.safe_load((source.parent/'params/agent.yaml').read_text());policy=agent['policy']
    if policy.get('class_name')!='WFActorCritic' or policy.get('wheel_min_std',0.) or not policy.get('wheel_state_noise'):
        raise ValueError('Expected learned state-dependent wheel sampling without an exploration floor')
    if policy.get('maximum_body_std',1.) is not None and args.normalized_wheel_std>policy.get('maximum_body_std',1.):
        raise ValueError('Requested sampling exceeds the inherited maximum')
    checkpoint=torch.load(source,map_location='cpu',weights_only=True);state=checkpoint['model_state_dict'];before={k:v.clone() for k,v in state.items()}
    name='log_std' if 'log_std' in state else 'std'
    old_std=state[name][12:16].exp() if name=='log_std' else state[name][12:16].clone()
    state[name][12:16]=math.log(args.normalized_wheel_std) if name=='log_std' else args.normalized_wheel_std
    # Last four outputs are the wheel factors for either a four- or sixteen-action encoder.
    for suffix in ('weight','bias'):
        key=f'wheel_noise.encoder.2.{suffix}'
        if key not in state or state[key].shape[0] not in (4,16):raise ValueError('Unsupported sampling encoder')
        state[key][-4:]=0.
    allowed={name,'wheel_noise.encoder.2.weight','wheel_noise.encoder.2.bias'}
    changed=[k for k in state if not torch.equal(state[k],before[k])]
    if not set(changed)<=allowed:raise RuntimeError('A deployed actor or normalizer tensor changed')
    for k in allowed:
        if k==name:torch.testing.assert_close(state[k][:12],before[k][:12],rtol=0,atol=0);torch.testing.assert_close(state[k][16:],before[k][16:],rtol=0,atol=0)
        else:torch.testing.assert_close(state[k][:-4],before[k][:-4],rtol=0,atol=0)
    args.output.mkdir(parents=True);shutil.copytree(source.parent/'params',args.output/'params');checkpoint['infos']=None
    target=args.output/'model_0.pt';torch.save(checkpoint,target)
    torch.set_num_threads(2);original=deploy.CheckpointActor(source);restored=deploy.CheckpointActor(target)
    x=torch.randn(128,273,generator=torch.Generator().manual_seed(544))
    with torch.no_grad():error=float((original(x)-restored(x)).abs().max())
    if error!=0:raise RuntimeError('Deployed motor means changed')
    metadata_path=source.parent/'workspace_supervised.json';metadata=json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
    metadata.update(status='joint_refinement_initialization_only_not_approved',source_checkpoint=str(source),
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),mean_action_preservation_max_abs=error,
        simulator_truth_used_as_labels_only=True,velocity_feature_scale=float(policy.get('workspace_velocity_feature_scale',1.)),
        optimizer_must_reset=True,automatic_deployment=False,all_learned_sampling_variances_preserved=False,
        leg_sampling_variance_parameters_exactly_preserved=True,arm_sampling_variance_parameters_exactly_preserved=True,
        wheel_sampling_reset=dict(previous_global_normalized_std=old_std.tolist(),new_global_normalized_std=args.normalized_wheel_std,
            state_factor_initialized_to=1.,sampling_still_learned=True,runtime_sampling_floor_added=False,
            changed_checkpoint_keys=changed,actor_mean_changed=False))
    (args.output/'workspace_supervised.json').write_text(json.dumps(metadata,indent=2)+'\n')
    code=args.output/'code';code.mkdir();shutil.copy2(Path(__file__),code/Path(__file__).name)
    print(json.dumps(dict(checkpoint=str(target),mean_action_max_abs_change=error,wheel_std=args.normalized_wheel_std,
                         leg_variance_changed=False,runtime_floor_added=False)),flush=True)


if __name__=='__main__':main()

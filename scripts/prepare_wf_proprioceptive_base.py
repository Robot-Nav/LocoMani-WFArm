"""Remove arm-command shortcuts without changing learned home-base responses.

Only first-layer input connections and their constant offsets change. Arm and
normalization tensors remain identical. Physical rollouts, including moving
arm tests, are mandatory; this is an unapproved initialization candidate.
"""
import argparse
import copy
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts/rsl_rl'))
sys.path.insert(0,str(ROOT/'mujoco/deploy/deploy_mujoco/wf_arm_tbot'))
import wf_arm_tbot as deploy
from wf_velocity_estimator import base_proprioception_indices,lock_base_proprioception


def initialize_base_proprioception(actor,canonical):
    if canonical.shape!=(1,273):raise ValueError('Expected one recorded home proprioceptive state')
    body=actor.actor.base;allowed=set(base_proprioception_indices()+list(range(219,228)))
    removed=[i for i in range(273) if i not in allowed]
    local=[i for i,index in enumerate(body.proprio_indices.tolist()) if index not in base_proprioception_indices()]
    normalized=(canonical-actor.mean)/(actor.std+.01)
    with torch.no_grad():
        body.core[0].bias.add_(body.core[0].weight[:,removed]@normalized[0,removed])
        body.estimator[0].bias.add_(body.estimator[0].weight[:,local]@normalized[0,body.proprio_indices[local]])
        if body.wheel_precision is not None:
            body.wheel_precision[0].bias.add_(body.wheel_precision[0].weight[:,removed]@normalized[0,removed])
    lock_base_proprioception(body)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--home-observations',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);args=p.parse_args();torch.set_num_threads(2)
    if args.output.exists():p.error('Use a new immutable candidate directory')
    data=np.load(args.home_observations,allow_pickle=False);ids=data['environment_ids'];x=data['observations']
    canonical=torch.from_numpy(x[np.where(ids==0)[0][-50:]].mean(0,keepdims=True))
    if canonical[:,219:228].abs().max()>1e-6 or canonical[:,70:76].abs().max()>.03:
        raise ValueError('Canonical observations must represent the actual zero-goal home state')
    source=args.checkpoint.resolve();student=deploy.CheckpointActor(source);reference=copy.deepcopy(student)
    initialize_base_proprioception(student,canonical)
    kept=base_proprioception_indices()+list(range(219,228));torch.manual_seed(73193)
    probe=canonical.repeat(64,1);probe[:,kept]+=torch.randn(64,len(kept))*.02
    with torch.inference_mode():
        torch.testing.assert_close(student(probe),reference(probe),rtol=1e-5,atol=3e-6)
        changed=probe.clone();removed=[i for i in range(273) if i not in kept];changed[:,removed]=torch.randn(64,len(removed))
        torch.testing.assert_close(student(probe)[:,:16],student(changed)[:,:16],rtol=0,atol=0)
        torch.testing.assert_close(student(changed)[:,16:],reference(changed)[:,16:],rtol=0,atol=0)
    raw=torch.load(source,map_location='cpu',weights_only=True);before=raw['model_state_dict'];changes=[]
    allowed={'actor.base.'+name for name in ['core.0.weight','core.0.bias','estimator.0.weight','estimator.0.bias','wheel_precision.0.weight','wheel_precision.0.bias']}
    for key,value in student.actor.state_dict().items():
        name='actor.'+key
        if not torch.equal(before[name],value):
            if name not in allowed:raise RuntimeError('Unexpected network change')
            changes.append(name)
        before[name]=value.detach().clone()
    raw.pop('optimizer_state_dict',None);raw.update(iter=0,infos=None)
    out=args.output;out.mkdir(parents=True);shutil.copytree(source.parent/'params',out/'params')
    for name in ['env.pkl','agent.pkl']:(out/'params'/name).unlink(missing_ok=True)
    agent=out/'params/agent.yaml';cfg=yaml.safe_load(agent.read_text());cfg['policy']['workspace_base_proprioception_only']=True
    agent.write_text(yaml.safe_dump(cfg,sort_keys=False));path=out/'model_0.pt';torch.save(raw,path)
    sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
    marker=dict(status='base_proprioception_initialization_requires_physics_not_approved',
        source_checkpoint=str(source),source_sha256=sha(source),checkpoint_sha256=sha(path),
        optimizer_must_reset=True,automatic_deployment=False,runtime_action_overrides=False,
        gait_or_contact_schedule_added=False,arm_and_normalization_unchanged=True,
        allowed_base_sensor_indices=base_proprioception_indices(),base_command_indices=list(range(219,228)),
        canonical_observations=canonical[0].tolist(),canonical_source=str(args.home_observations.resolve()),
        canonical_source_sha256=sha(args.home_observations),changed_tensors=changes)
    (out/'workspace_supervised.json').write_text(json.dumps(marker,indent=2)+'\n')
    restored=deploy.CheckpointActor(path)
    with torch.inference_mode():torch.testing.assert_close(restored(probe),student(probe),rtol=0,atol=0)
    code=out/'code';code.mkdir()
    for file in [Path(__file__),ROOT/'scripts/rsl_rl/wf_velocity_estimator.py']:shutil.copy2(file,code/file.name)
    print(json.dumps({key:value for key,value in marker.items() if key!='canonical_observations'}),flush=True)


if __name__=='__main__':main()

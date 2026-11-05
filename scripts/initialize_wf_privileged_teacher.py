"""Initialize a training-only whole-body teacher without changing mean actions."""
import argparse,copy,hashlib,json,shutil,sys
from pathlib import Path
import torch,yaml
from torch import nn

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'mujoco/deploy/deploy_mujoco/wf_arm_tbot'))
import wf_arm_tbot as deploy


def initialize(source,output):
    source=Path(source).resolve();output=Path(output).resolve()
    student=deploy.CheckpointActor(source);checkpoint=torch.load(source,map_location='cpu',weights_only=True)
    state=checkpoint['model_state_dict'];actor=copy.deepcopy(student.actor)
    old=actor.base[0];extra=state['critic_obs_normalizer._mean'].shape[-1]
    expanded=nn.Linear(old.in_features+extra,old.out_features)
    with torch.no_grad():
        expanded.weight.zero_();expanded.weight[:,:old.in_features]=old.weight;expanded.bias.copy_(old.bias)
    actor.base[0]=expanded
    noise_key='wheel_noise.encoder.0.weight'
    if noise_key in state:state[noise_key]=torch.nn.functional.pad(state[noise_key],(0,extra))
    state.update({'actor.'+key:value for key,value in actor.state_dict().items()})
    for key in ['_mean','_std','_var']:
        state['actor_obs_normalizer.'+key]=torch.cat((state['actor_obs_normalizer.'+key],state['critic_obs_normalizer.'+key]),dim=-1)
    checkpoint['iter']=0;checkpoint['infos']=None
    output.mkdir(parents=True,exist_ok=False);shutil.copytree(source.parent/'params',output/'params')
    agent=yaml.safe_load((output/'params/agent.yaml').read_text());agent['obs_groups']['policy']=['policy','critic']
    (output/'params/agent.yaml').write_text(yaml.safe_dump(agent,sort_keys=False))
    mean=state['actor_obs_normalizer._mean'];std=state['actor_obs_normalizer._std']
    generator=torch.Generator().manual_seed(11937);obs=torch.randn(128,273,generator=generator);priv=torch.randn(128,extra,generator=generator)
    with torch.inference_mode():
        predicted=actor((torch.cat((obs,priv),dim=-1)-mean)/(std+.01));expected=student(obs)
        difference=float((predicted-expected).abs().max())
    if difference>1e-5:raise RuntimeError('Privileged teacher initialization changed mean actions')
    target=output/'model_0.pt';torch.save(checkpoint,target)
    metadata={'status':'training_only_privileged_teacher_not_deployable','source_checkpoint':str(source),
        'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'student_observation_dim':273,
        'teacher_observation_dim':273+extra,'action_dim':23,'critic_dim':extra,
        'initial_action_max_abs_difference':difference,'requires_fresh_optimizer':True,
        'deployment_requires_student_distillation_and_all_physical_acceptance':True,
        'teacher_controls_base_arm_and_gripper':True}
    (output/'teacher_training.json').write_text(json.dumps(metadata,indent=2)+'\n')
    (output/'workspace_supervised.json').write_text(json.dumps(metadata,indent=2)+'\n')
    return target


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();print(initialize(args.checkpoint,args.output))

"""Add measured six-axis TCP feedback while exactly preserving initial outputs."""
import argparse,copy,hashlib,json,shutil,sys
from pathlib import Path
import torch,yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'mujoco/deploy/deploy_mujoco/wf_arm_tbot'))
sys.path.insert(0,str(ROOT/'scripts/rsl_rl'))
import wf_arm_tbot as deploy
from wf_actor import WorkspaceActor


def upgrade(source,output):
    source=Path(source).resolve();output=Path(output).resolve()
    old=deploy.CheckpointActor(source)
    if not hasattr(old.actor,'arm'):raise ValueError('Upgrade requires a split actor')
    actor=WorkspaceActor(copy.deepcopy(old.actor.base),full_tcp=True)
    before=old.actor.state_dict();after=actor.state_dict();count=len(old.actor.feature_indices)
    if count>=len(actor.feature_indices):raise ValueError('Actor already has complete measured TCP feedback')
    if not torch.equal(old.actor.feature_indices,actor.feature_indices[:count]):raise ValueError('Unexpected feature order')
    with torch.no_grad():
        for key,value in before.items():
            if key=='arm.0.weight':
                after[key].zero_();after[key][:,:count]=value
            elif key in ['feature_scale','feature_bias']:after[key][:count]=value
            elif key!='feature_indices':after[key].copy_(value)
        indices=actor.feature_indices[count:]
        after['feature_scale'][count:]=old.std[0,indices]+.01
        after['feature_bias'][count:]=old.mean[0,indices]
    actor.load_state_dict(after)
    checkpoint=torch.load(source,map_location='cpu',weights_only=True)
    state=checkpoint['model_state_dict']
    state.update({'actor.'+key:value for key,value in actor.state_dict().items()})
    checkpoint['iter']=0;checkpoint['infos']=None
    output.mkdir(parents=True,exist_ok=False);shutil.copytree(source.parent/'params',output/'params')
    agent=yaml.safe_load((output/'params/agent.yaml').read_text())
    agent['policy']['workspace_full_tcp']=True
    (output/'params/agent.yaml').write_text(yaml.safe_dump(agent,sort_keys=False))
    target=output/'model_0.pt';torch.save(checkpoint,target)
    loaded=deploy.CheckpointActor(target)
    obs=torch.randn(256,273,generator=torch.Generator().manual_seed(1703))
    with torch.inference_mode():error=float((old(obs)-loaded(obs)).abs().max())
    if error>2e-6:raise RuntimeError('TCP feedback upgrade changed initial network outputs')
    meta={'status':'architecture_initialization_only_not_approved','source_checkpoint':str(source),
        'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'actor_architecture':'split_base_arm_full_tcp_v2',
        'observation_dim':273,'action_dim':23,'arm_feature_dim':len(actor.feature_indices),
        'initial_output_max_abs_error':error,'runtime_teacher_or_ik':False,'requires_fresh_optimizer_and_training':True}
    (output/'workspace_supervised.json').write_text(json.dumps(meta,indent=2)+'\n')
    return target


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();print(upgrade(args.checkpoint,args.output))

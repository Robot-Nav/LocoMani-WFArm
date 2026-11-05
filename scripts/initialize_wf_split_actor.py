"""Explicit initialization of a versioned split actor; requires fresh training."""
import argparse,copy,hashlib,json,math,shutil,sys
from pathlib import Path
import torch,yaml
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'mujoco/deploy/deploy_mujoco/wf_arm_tbot'))
sys.path.insert(0,str(ROOT/'scripts/rsl_rl'))
import wf_arm_tbot as deploy
from wf_actor import WorkspaceActor,canonical_arm_columns


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--template',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();torch.manual_seed(736)
    base_path=Path(json.loads((ROOT/'logs/wf_training_sequence/approved_wbc.json').read_text())['checkpoint'])
    base=deploy.CheckpointActor(base_path)
    actor=WorkspaceActor(copy.deepcopy(base.actor));columns=canonical_arm_columns()
    mean=base.mean.clone();std=base.std.clone();mean[:,columns]=0;std[:,columns]=1
    with torch.no_grad():
        actor.base[0].weight[:,columns]=0
        actor.feature_scale.copy_(std[0,actor.feature_indices]+.01)
        actor.feature_bias.copy_(mean[0,actor.feature_indices])
        output=actor.arm[-2];output.weight.zero_();output.bias.zero_()
        output.bias[1]=math.atanh(-.8);output.bias[2]=math.atanh(.8);output.bias[6]=math.atanh(-.2)
    output=args.output.resolve();output.mkdir(parents=True,exist_ok=False)
    shutil.copytree(args.template.parent/'params',output/'params')
    agent=yaml.safe_load((output/'params/agent.yaml').read_text());agent['policy']['workspace_split']=True
    (output/'params/agent.yaml').write_text(yaml.safe_dump(agent,sort_keys=False))
    checkpoint=torch.load(args.template,map_location='cpu',weights_only=True)
    state=checkpoint['model_state_dict'];state={key:value for key,value in state.items() if not key.startswith('actor.')}
    state.update({'actor.'+key:value for key,value in actor.state_dict().items()})
    state['actor_obs_normalizer._mean']=mean;state['actor_obs_normalizer._std']=std
    state['actor_obs_normalizer._var']=std.square();state['actor_obs_normalizer.count'].fill_(1000000000)
    state['log_std'][16:23]=math.log(.03)
    checkpoint['model_state_dict']=state;checkpoint['iter']=0;checkpoint['infos']=None
    target=output/'model_0.pt';torch.save(checkpoint,target)
    metadata={'status':'initialization_only_not_approved','source_base_checkpoint':str(base_path),
        'source_sha256':hashlib.sha256(base_path.read_bytes()).hexdigest(),
        'actor_architecture':'split_base_arm_v1','arm_head_reset':True,'requires_fresh_optimizer_and_training':True,
        'runtime_teacher_or_ik':False,'source_template':str(args.template.resolve())}
    (output/'workspace_supervised.json').write_text(json.dumps(metadata,indent=2)+'\n')
    loaded=deploy.CheckpointActor(target)
    torch.jit.script(loaded).save(str(output/'policy.pt'))
    (output/'policy.pt.contract.json').write_text(json.dumps(deploy.training_config(target),indent=2)+'\n')
    print(target)


if __name__=='__main__':main()

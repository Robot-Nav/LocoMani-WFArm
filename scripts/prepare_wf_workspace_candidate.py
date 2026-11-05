"""Prepare an explicit supervised initialization for base-following folded home."""
import argparse,hashlib,json,shutil,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'mujoco/deploy/deploy_mujoco/wf_arm_tbot'))
import yaml
import wf_arm_tbot as deploy


def main():
    p=argparse.ArgumentParser();p.add_argument('checkpoint',type=Path);p.add_argument('--fraction',type=float);args=p.parse_args()
    suffix='_stowed_v5'+(f'_f{args.fraction:.2f}' if args.fraction is not None else '')
    source=args.checkpoint.resolve();target=source.parent.with_name(source.parent.name+suffix)
    if target.exists():raise ValueError(f'Candidate already exists: {target}')
    shutil.copytree(source.parent,target)
    cfg=deploy.training_config(source);cfg['commands']['ee_pose']['home_follow_base']=True
    if args.fraction is not None:
        if not 0<args.fraction<=1:raise ValueError('Workspace fraction must be in (0,1]')
        cfg['commands']['ee_pose']['workspace_fraction']=args.fraction
    (target/'params/env.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))
    if (target/'policy.pt').exists():(target/'policy.pt.contract.json').write_text(json.dumps(cfg,indent=2)+'\n')
    metadata=json.loads((target/'workspace_supervised.json').read_text())
    metadata['command_schema_transition']={'source_checkpoint':str(source),'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
        'change':'Folded-home target follows the actual arm-base pose, smoothly blending to fixed WBC world height over first 0.15rad of arm motion.',
        'actor_weights_changed':False,'evaluation_protocol':'wf_quality_v5_folded_workspace_both_yaw',
        'requires_fresh_optimizer_and_ppo':True,'status':'initialization_only_not_approved'}
    (target/'workspace_supervised.json').write_text(json.dumps(metadata,indent=2)+'\n')
    deploy.training_config(target/source.name)
    print(target/source.name)


if __name__=='__main__':main()

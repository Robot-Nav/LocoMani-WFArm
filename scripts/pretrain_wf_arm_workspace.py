"""Bootstrap the same 273->23 actor from FK/dynamics labels before joint PPO.

No teacher, FK inverse, or gravity model is inserted into policy inference.
Every generated artifact remains unapproved until independent physical gates.
"""
import argparse,copy,hashlib,json,math,shutil,sys,time
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
import torch
import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'mujoco/deploy/deploy_mujoco/wf_arm_tbot'))
import build_model as build
import wf_arm_tbot as deploy
from wf_arm_supervision import WorkspaceDataset,joint_goal_history
import wf_arm_supervision


def sample_expert_replays(replays,count,device,hard_indices=None):
    """Balance whole datasets so small Cartesian-control sets are retained."""
    batches=[]
    for i,replay in enumerate(replays):
        n=count//len(replays)+int(i<count%len(replays))
        ids=torch.randint(len(replay[0]),(n,),device=replay[0].device)
        if hard_indices is not None:
            hard=hard_indices[i];k=n//2
            ids[:k]=hard[torch.randint(len(hard),(k,),device=hard.device)]
        batches.append(tuple(item[ids].to(device) for item in replay))
    return tuple(torch.cat([entry[i] for entry in batches]) for i in range(len(replays[0])))


def main():
    p=argparse.ArgumentParser();p.add_argument('--template',type=Path,required=True)
    p.add_argument('--replay',type=Path,nargs='+',default=[ROOT/'logs/wf_diagnostics/2026-10-30/workspace_teacher_positive.npz',
                                                        ROOT/'logs/wf_diagnostics/2026-10-30/workspace_teacher_negative.npz'])
    p.add_argument('--steps',type=int,default=16000);p.add_argument('--batch-size',type=int,default=2048)
    p.add_argument('--device',default='cuda:0');p.add_argument('--seed',type=int,default=723)
    p.add_argument('--student-checkpoint',type=Path)
    p.add_argument('--progress-log',type=Path)
    p.add_argument('--all-fractions',action='store_true')
    p.add_argument('--cache-size',type=int,default=131072,help='Balanced offline IK-labelled states, separate validation samples')
    p.add_argument('--expert-replay',type=Path,nargs='+',help='Independent training-seed rollouts from collect_wf_workspace_labels.py')
    p.add_argument('--expert-weight',type=float,default=1.)
    p.add_argument('--expert-on-cpu',action='store_true',help='Stream sampled expert batches to GPU instead of keeping million-state replays in VRAM')
    p.add_argument('--balanced-expert-datasets',action='store_true',help='Sample each expert dataset equally, preserving small six-axis control replays')
    p.add_argument('--prioritized-experts',action='store_true',help='Mix uniform samples with the worst training-pose errors; refresh every 2000 updates')
    p.add_argument('--orientation-weight',type=float,default=4.)
    p.add_argument('--learning-rate',type=float,default=3e-4)
    p.add_argument('--joint-imitation-steps',type=int,default=0,help='First resolve IK-branch joint targets without a nonconvex FK-loss barrier, then refine task-space precision')
    p.add_argument('--joint-imitation-learning-rate',type=float)
    p.add_argument('--joint-loss-weight',type=float,default=4.)
    p.add_argument('--hard-pool-fraction',type=float,default=.1)
    p.add_argument('--workspace-file',type=Path,help='New workspace bank; save the new contract with each candidate')
    p.add_argument('--progress-root',type=Path,default=ROOT/'logs/wf_arm_workspace')
    args=p.parse_args()
    if args.prioritized_experts and (not args.balanced_expert_datasets or not args.expert_replay):p.error('Prioritized experts require balanced expert datasets')
    if not 0<args.hard_pool_fraction<=1 or args.joint_loss_weight<=0:p.error('Invalid hard-pool fraction or joint loss weight')
    if args.expert_weight<=0 or args.orientation_weight<=0:p.error('Supervision weights must be positive')
    torch.set_num_threads(4);torch.manual_seed(args.seed);np.random.seed(args.seed)
    torch.set_float32_matmul_precision('high')
    cfg=deploy.training_config(args.template)
    if cfg['actions']['arm'].get('mapping')!='joint_limits_affine_v2':raise ValueError('Bootstrap requires the affine folded contract')
    source=Path(json.loads((ROOT/'logs/wf_training_sequence/approved_wbc.json').read_text())['checkpoint'])
    teacher=deploy.CheckpointActor(source).to(args.device)
    for parameter in teacher.parameters():parameter.requires_grad_(False)
    student=deploy.CheckpointActor(args.student_checkpoint or source).to(args.device)
    split=hasattr(student.actor,'base')
    if split:
        for parameter in student.actor.base.parameters():parameter.requires_grad_(False)
    bank_path=args.workspace_file.resolve() if args.workspace_file else Path(cfg['commands']['ee_pose']['workspace_file'])
    bank=json.loads(bank_path.read_text())
    bank_source=bank_path.read_bytes()
    if args.workspace_file:
        cfg['commands']['ee_pose']['workspace_file']=str(bank_path)
        cfg['commands']['ee_pose']['workspace_fraction']=1.
        cfg['commands']['ee_pose']['path_duration_s']=float(bank.get('path_duration_s',5.))
        duration=cfg['commands']['ee_pose']['path_duration_s']
        cfg['commands']['ee_pose']['resampling_time_range']=[2*duration+2.,2*duration+4.]
        if duration>5.:cfg['episode_length_s']=30.
        bounds=np.deg2rad(json.loads((ROOT/'wf-arm-tbot/config/piper_x_operating_limits.json').read_text())['joint_limits_deg'])
        cfg['actions']['arm']['operating_limits']=dict(zip(build.robot.ARM_JOINTS,bounds.tolist()))
        for i,axis in enumerate('xyz'):
            shift=.56 if axis=='z' and cfg['commands']['ee_pose']['world_height'] else 0.
            cfg['commands']['ee_pose']['ranges']['pos_'+axis]=[bank['position_lower_m'][i]+shift,bank['position_upper_m'][i]+shift]
    replays=[np.load(path) for path in args.replay]
    replay={key:np.concatenate([d[key] for d in replays],axis=0) for key in ['observations','reference_height','reference_vertical']}
    joint_goals=hasattr(student.actor,'arm_reference_indices')
    data=WorkspaceDataset(build,bank,replay,teacher,args.device,cfg['actions']['arm'].get('operating_limits'),joint_goals=joint_goals)
    if args.student_checkpoint is None and not split:
        with torch.no_grad():
            student.mean[:,data.columns]=0.;student.std[:,data.columns]=1.
            student.actor[0].weight[:,data.columns]=0.
            output=next(m for m in reversed(student.actor) if isinstance(m,torch.nn.Linear))
            output.weight[16:22]=0.;output.bias[16:22]=0.
            output.bias[17]=torch.atanh(output.bias.new_tensor(-.8));output.bias[18]=torch.atanh(output.bias.new_tensor(.8))
    expert=None;expert_validation=None
    if args.expert_replay:
        training=[];validation=[]
        expert_device='cpu' if args.expert_on_cpu else args.device
        for path in args.expert_replay:
            raw=np.load(path)
            heldout=6*int(raw['episode_steps']) if 'episode_steps' in raw.files else 6000
            cut=len(raw['observations'])-heldout
            if cut<=0:raise ValueError('Expert replay needs more than one initial-state group for held-out validation')
            entries=[torch.tensor(raw[key],device=expert_device,dtype=torch.float32) for key in ['observations','actions','joint_reference']]
            if joint_goals:
                joint_goal_history(entries[0],entries[2],data.scale.to(expert_device),data.offset.to(expert_device),int(raw['episode_steps']) if 'episode_steps' in raw.files else 1000)
            valid=torch.tensor(raw['valid_labels'],device=expert_device) if 'valid_labels' in raw.files else torch.ones(len(entries[0]),device=expert_device,dtype=torch.bool)
            training.append(tuple(item[:cut][valid[:cut]] for item in entries));validation.append(tuple(item[cut:][valid[cut:]] for item in entries))
        if args.balanced_expert_datasets:expert,expert_validation=training,validation
        else:
            expert=tuple(torch.cat([entry[i] for entry in training]) for i in range(3))
            expert_validation=tuple(torch.cat([entry[i] for entry in validation]) for i in range(3))
        del training,validation,entries,valid,raw
    optimizer=torch.optim.Adam(student.parameters(),lr=args.learning_rate)
    output_root=ROOT/'logs/rsl_rl/wf_arm_tbot_wbc_workspace_bootstrap'/datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y-%m-%d_%H-%M-%S')
    output_root.mkdir(parents=True)
    config={'status':'supervised_initialization_only_not_approved','source_base_checkpoint':str(source),
        'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'template_checkpoint':str(args.template.resolve()),
        'replay':[str(path.resolve()) for path in args.replay],'seed':args.seed,'steps':args.steps,'batch_size':args.batch_size,
        'student_initial_checkpoint':str(args.student_checkpoint.resolve()) if args.student_checkpoint else None,
        'posture_height_augmentation':True,
        'actor_architecture':('split_base_arm_full_tcp_v2' if len(student.actor.feature_indices)>114 else 'split_base_arm_v1') if split else 'shared_mlp',
        'method':('Split neural actor with frozen accepted base during bootstrap; ' if split else 'Shared neural actor; ')+
                 'offline continuous IK from observed joints for fixed world-height WBC; gravity and servo damping feedforward; joint, position and orientation losses; fresh PPO optimizer required.',
        'offline_cache_size':args.cache_size,
        'workspace_file':str(bank_path),'workspace_sha256':hashlib.sha256(bank_path.read_bytes()).hexdigest(),
        'expert_replay':[str(path.resolve()) for path in args.expert_replay or []],
        'expert_weight':args.expert_weight,'orientation_weight':args.orientation_weight,
        'expert_storage_device':'cpu' if args.expert_on_cpu else args.device,
        'expert_dataset_sampling':'equal_per_dataset' if args.balanced_expert_datasets else 'uniform_samples',
        'kinematic_joint_goal_planning':joint_goals,
        'motor_control':'joint-goal plus learned compensation; runtime kinematics supplies task references' if joint_goals else 'neural Cartesian-to-joint actor',
        'expert_hard_example_fraction':.5 if args.prioritized_experts else 0.,
        'joint_imitation_steps':args.joint_imitation_steps,
        'joint_imitation_learning_rate':args.joint_imitation_learning_rate,'joint_loss_weight':args.joint_loss_weight,
        'expert_hard_pool_fraction':args.hard_pool_fraction,
        'expert_validation_split':'Last complete six-case initial-state group of each replay; excluded from training',
        'runtime_teacher_or_ik_in_policy_inference':False,'actor_normalization_frozen':True,'history':[]}
    (output_root/'supervised_training.json').write_text(json.dumps(config,indent=2)+'\n')
    print('Supervised output:',output_root,flush=True)
    own_source=Path(__file__).read_bytes();teacher_source=Path(wf_arm_supervision.__file__).read_bytes()
    def progress(**fields):
        if args.progress_log is None:return
        state={'status':'running','activity':'supervised_training','workflow_pid':__import__('os').getpid(),
            'current_stage':'arm_supervised_pose_mapping','current_log':str(args.progress_log.resolve()),
            'directory':str(output_root),'stages':[],'updated_at':datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')}
        args.progress_root.mkdir(parents=True,exist_ok=True)
        state.update(fields);path=args.progress_root/'latest_status.json';temp=path.with_suffix('.tmp')
        temp.write_text(json.dumps(state,indent=2)+'\n');temp.replace(path)
    progress(supervised_steps=0)
    start=time.monotonic()
    cached={}
    if args.cache_size:
        for fraction in ([1.] if args.all_fractions else [.25,.5,.75,1.]):
            chunks=[]
            for offset in range(0,args.cache_size,2048):
                obs,label=data.batch(min(2048,args.cache_size-offset),fraction)
                chunks.append((obs,label,data.last_joint_reference.clone()))
            cached[fraction]=tuple(torch.cat([c[i] for c in chunks]) for i in range(3))
            print('Offline IK cache ready:',fraction,args.cache_size,flush=True)
    def measure(fraction):
        with torch.no_grad():
            obs,label=data.batch(4096,fraction);pred=student(obs)
            error=pred-label
            metrics={'fraction':fraction,'arm_target_rms_rad':float((error[:,16:22]*data.scale).square().mean().sqrt()),
                    'base_action_rms':float(error[:,:16].square().mean().sqrt()),
                    'gripper_action_rms':float(error[:,22].square().mean().sqrt()),
                    'arm_target_max_error_rad':float((error[:,16:22]*data.scale).abs().max())}
            predicted=data.kin.forward(data.last_joint_reference+error[:,16:22]*data.scale)
            target=data.kin.forward(data.last_joint_reference)
            metrics['synthetic_tcp_rms_m']=float((predicted[:,:3]-target[:,:3]).square().sum(-1).mean().sqrt())
            metrics['synthetic_orientation_rms_rad']=float((2*torch.acos((predicted[:,3:]*target[:,3:]).sum(-1).abs().clamp(max=1.))).square().mean().sqrt())
            if expert_validation is not None:
                if args.balanced_expert_datasets:obs,label,reference=sample_expert_replays(expert_validation,4096,args.device)
                else:
                    ids=torch.randint(len(expert_validation[0]),(4096,),device=expert_validation[0].device)
                    obs,label,reference=[item[ids].to(args.device) for item in expert_validation]
                pred=student(obs);error=pred-label
                predicted=data.kin.forward(reference+error[:,16:22]*data.scale);target=data.kin.forward(reference)
                metrics['heldout_expert_tcp_rms_m']=float((predicted[:,:3]-target[:,:3]).square().sum(-1).mean().sqrt())
                metrics['heldout_expert_action_rms']=float(error.square().mean().sqrt())
                metrics['heldout_expert_orientation_rms_rad']=float((2*torch.acos((predicted[:,3:]*target[:,3:]).sum(-1).abs().clamp(max=1.))).square().mean().sqrt())
            return metrics
    def save(step,metrics):
        folder=output_root/f'step_{step:06d}';folder.mkdir()
        shutil.copytree(args.template.parent/'params',folder/'params')
        (folder/'workspace_bank.json').write_bytes(bank_source)
        artifact_cfg=copy.deepcopy(cfg)
        artifact_cfg['commands']['ee_pose']['workspace_file']=str(folder/'workspace_bank.json')
        (folder/'params/env.yaml').write_text(yaml.safe_dump(artifact_cfg,sort_keys=False))
        if args.workspace_file:(folder/'params/env.pkl').unlink(missing_ok=True)
        checkpoint=torch.load(args.template,map_location='cpu',weights_only=True)
        state=checkpoint['model_state_dict']
        for name,value in student.actor.state_dict().items():state['actor.'+name]=value.detach().cpu().clone()
        state['actor_obs_normalizer._mean']=student.mean.detach().cpu().clone()
        state['actor_obs_normalizer._std']=student.std.detach().cpu().clone()
        state['actor_obs_normalizer._var']=student.std.detach().cpu().square()
        state['actor_obs_normalizer.count'].fill_(1000000000)
        state['log_std'][16:23]=math.log(.005 if joint_goals else .03)
        checkpoint['iter']=0;checkpoint['infos']=None
        target=folder/'model_0.pt';torch.save(checkpoint,target)
        metadata=config|{'supervised_steps_completed':step,'validation':metrics,'wall_time_s':time.monotonic()-start}
        (folder/'workspace_supervised.json').write_text(json.dumps(metadata,indent=2)+'\n')
        (folder/'pretrain_source.py').write_bytes(own_source)
        (folder/'supervision_source.py').write_bytes(teacher_source)
        (folder/'wf_actor_source.py').write_bytes((ROOT/'scripts/rsl_rl/wf_actor.py').read_bytes())
        torch.jit.script(student.cpu()).save(str(folder/'policy.pt'));student.to(args.device)
        (folder/'policy.pt.contract.json').write_text(json.dumps(artifact_cfg,indent=2)+'\n')
        args.progress_root.mkdir(parents=True,exist_ok=True)
        (args.progress_root/'supervised_candidate.json').write_text(json.dumps({'checkpoint':str(target),'metadata':str(folder/'workspace_supervised.json'),'status':'not_approved'},indent=2)+'\n')
        print('Saved',target,flush=True)
    hard_indices=None
    def refresh_hard_examples():
        result=[]
        with torch.no_grad():
            for replay in expert:
                scores=[]
                for begin in range(0,len(replay[0]),8192):
                    obs,label,reference=[entry[begin:begin+8192].to(args.device) for entry in replay]
                    error=(student(obs)[:,16:22]-label[:,16:22])*data.scale
                    predicted=data.kin.forward(reference+error);target=data.kin.forward(reference)
                    score=4*error.square().mean(-1)+400*(predicted[:,:3]-target[:,:3]).square().sum(-1)
                    score+=args.orientation_weight*(1-(predicted[:,3:]*target[:,3:]).sum(-1).square())
                    scores.append(score.cpu())
                score=torch.cat(scores);ids=score.topk(max(1,int(len(score)*args.hard_pool_fraction))).indices.to(replay[0].device)
                result.append(ids)
        print('Hard-example training pools:',[len(ids) for ids in result],flush=True)
        return result
    for step in range(1,args.steps+1):
        if args.prioritized_experts and step%2000==1:hard_indices=refresh_hard_examples()
        fraction=1. if args.all_fractions else [.25,.5,.75,1.][min(3,(step-1)*4//args.steps)]
        if fraction in cached:
            ids=torch.randint(0,args.cache_size,(args.batch_size,),device=args.device)
            obs,label,reference=[item[ids] for item in cached[fraction]]
        else:
            obs,label=data.batch(args.batch_size,fraction);reference=data.last_joint_reference
        if expert is not None:
            count=args.batch_size//2
            if args.balanced_expert_datasets:sampled=sample_expert_replays(expert,count,args.device,hard_indices)
            else:
                ids=torch.randint(len(expert[0]),(count,),device=expert[0].device)
                sampled=[replay_tensor[ids].to(args.device) for replay_tensor in expert]
            for tensor,values in zip([obs,label,reference],sampled):tensor[:count]=values
        pred=student(obs);error=pred-label
        joint_error=error[:,16:22]*data.scale
        predicted_pose=data.kin.forward(reference+joint_error)
        with torch.no_grad():reference_pose=data.kin.forward(reference)
        tcp_loss=(predicted_pose[:,:3]-reference_pose[:,:3]).square().sum(-1)
        orientation_loss=1-(predicted_pose[:,3:]*reference_pose[:,3:]).sum(-1).square()
        imitation=step<=args.joint_imitation_steps
        optimizer.param_groups[0]['lr']=args.joint_imitation_learning_rate if imitation and args.joint_imitation_learning_rate else args.learning_rate
        per_sample=(error[:,:12].square().mean(-1)*25+error[:,12:16].square().mean(-1)*50
              +joint_error.square().mean(-1)*(max(40,args.joint_loss_weight) if imitation else args.joint_loss_weight)+error[:,22].square()*5
              +(tcp_loss*400+orientation_loss*args.orientation_weight)*(0 if imitation else 1))
        weights=torch.ones_like(per_sample)
        if expert is not None:weights[:args.batch_size//2]=args.expert_weight
        loss=(per_sample*weights).sum()/weights.sum()
        optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(student.parameters(),5.);optimizer.step()
        if step%200==0:
            metrics=measure(fraction);metrics.update(step=step,loss=float(loss),elapsed_s=time.monotonic()-start,
                optimization_phase='joint_imitation' if imitation else 'task_space_precision')
            config['history'].append(metrics)
            (output_root/'supervised_training.json').write_text(json.dumps(config,indent=2)+'\n')
            print(json.dumps(metrics),flush=True)
            progress(supervised_steps=step,supervised_metrics=metrics)
        if step%(args.steps//4)==0:
            metrics=[measure(f) for f in [.25,.5,.75,1.] if f<=fraction]
            save(step,metrics)
    config.update(status='supervised_initialization_complete_not_approved',finished_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat())
    (output_root/'supervised_training.json').write_text(json.dumps(config,indent=2)+'\n')
    progress(status='checkpoint_ready',activity='awaiting_physical_checks',supervised_steps=args.steps)


if __name__=='__main__':main()

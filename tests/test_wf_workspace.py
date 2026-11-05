"""Folded pose, full arm targets, FK, and cleanup retention checks."""
import importlib.util,sys,json,os,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import mujoco
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'mujoco/deploy/deploy_mujoco/wf_arm_tbot'))
import build_model
import wf_arm_tbot as deploy


def test_arm_fk_matches_physical_model_through_folded_and_expanded_poses(tmp_path):
    r=deploy.robot
    kin=build_model.arm_kinematics.ArmKinematics(r.URDF_PATH,r.ARM_BASE_BODY,r.END_EFFECTOR_BODY,r.ARM_JOINTS,r.TCP_OFFSET)
    model=mujoco.MjModel.from_xml_path(str(deploy.build_model(tmp_path/'model.xml')))
    data=mujoco.MjData(model);io=deploy.RobotIO(model);io.reset(data)
    bank=json.loads((ROOT/'data/wf_arm_workspace_v1.json').read_text())
    angles=np.array(bank['joint_goals'][:21])
    poses=kin.forward(torch.tensor(angles,dtype=torch.float64)).numpy()
    for q,expected in zip(angles,poses):
        data.qpos[io.qadr[16:22]]=q;mujoco.mj_forward(model,data)
        actual=io.tcp_pose(data)
        np.testing.assert_allclose(actual[:3],expected[:3],atol=1e-9)
        assert abs(np.dot(actual[3:],expected[3:]))>1-1e-9
    np.testing.assert_allclose(poses[0,:3],[.238597928,0,.229199517],atol=1e-8)


def test_arm_targets_cover_folded_home_joint_limits_and_slew():
    kin=build_model.arm_kinematics.ArmKinematics(deploy.robot.URDF_PATH,deploy.robot.ARM_BASE_BODY,
        deploy.robot.END_EFFECTOR_BODY,deploy.robot.ARM_JOINTS,deploy.robot.TCP_OFFSET)
    limits=torch.tensor(kin.limits);scales=torch.tensor(kin.scales)
    target=torch.zeros(2,6);action=torch.tensor([[1.]*6,[-1.]*6])
    for _ in range(250):
        updated=build_model.arm_kinematics.limited_joint_target(target,action,scales,limits,.016)
        assert (updated-target).abs().max()<.016001
        target=updated
    torch.testing.assert_close(target[0],limits[:,1]);torch.testing.assert_close(target[1],limits[:,0])
    for _ in range(250):target=build_model.arm_kinematics.limited_joint_target(target,torch.zeros_like(action),scales,limits,.016)
    torch.testing.assert_close(target,torch.zeros_like(target))


def test_affine_arm_mapping_has_no_discarded_half_axis_and_can_hold_exact_home():
    kin=build_model.arm_kinematics.ArmKinematics(deploy.robot.URDF_PATH,deploy.robot.ARM_BASE_BODY,
        deploy.robot.END_EFFECTOR_BODY,deploy.robot.ARM_JOINTS,deploy.robot.TCP_OFFSET)
    limits=torch.tensor(kin.limits,dtype=torch.float64)
    offset=limits.mean(-1);scale=(limits[:,1]-limits[:,0])/2
    home=-offset/scale
    target=build_model.arm_kinematics.limited_joint_target(torch.zeros(6,dtype=torch.float64),home,scale,limits,.016,offset)
    torch.testing.assert_close(target,torch.zeros_like(target))
    # For one-sided joints, -1, 0 and +1 have three distinct physical targets.
    samples=torch.stack([build_model.arm_kinematics.limited_joint_target(torch.zeros(6,dtype=torch.float64),
        torch.full((6,),a,dtype=torch.float64),scale,limits,10.,offset) for a in [-1.,0.,1.]])
    torch.testing.assert_close(samples[0],limits[:,0]);torch.testing.assert_close(samples[2],limits[:,1])
    assert torch.all(samples[1]>samples[0]) and torch.all(samples[2]>samples[1])


def test_saved_operating_limits_clip_targets_without_reinterpreting_old_weights(tmp_path):
    r=deploy.robot
    kin=build_model.arm_kinematics.ArmKinematics(r.URDF_PATH,r.ARM_BASE_BODY,r.END_EFFECTOR_BODY,r.ARM_JOINTS,r.TCP_OFFSET)
    limits=np.asarray(kin.limits);scale=(limits[:,1]-limits[:,0])/2;offset=limits.mean(-1)
    operating=np.deg2rad(json.loads((ROOT/'wf-arm-tbot/config/piper_x_operating_limits.json').read_text())['joint_limits_deg'])
    cfg={'scene':{'robot':{'init_state':{'joint_pos':dict(r.DEFAULT_JOINT_POS)|{n:0. for n in r.ARM_JOINTS}}}},
        'actions':{'arm':{'class_type':'FoldedArmAction','mapping':'joint_limits_affine_v2',
            'scale':dict(zip(r.ARM_JOINTS,scale)),'offset':dict(zip(r.ARM_JOINTS,offset)),
            'operating_limits':dict(zip(r.ARM_JOINTS,operating.tolist()))}}}
    model=mujoco.MjModel.from_xml_path(str(deploy.build_model(tmp_path/'scene.xml')))
    data=mujoco.MjData(model);io=deploy.RobotIO(model,'wbc',cfg);io.reset(data)
    for _ in range(300):io.apply_action(data,np.ones(23))
    np.testing.assert_allclose(np.rad2deg(data.ctrl[io.actuator_ids[21]]),165.,atol=1e-6)
    np.testing.assert_allclose(io.arm_scale,scale)
    del cfg['actions']['arm']['operating_limits']
    legacy=deploy.RobotIO(model,'wbc',cfg)
    np.testing.assert_allclose(legacy.arm_limits,limits)


def test_workspace_teleoperation_projects_targets_and_homes_at_joint_zero(tmp_path):
    from workspace_control import WorkspaceControl
    from gamepad import GamepadCommands,PadState
    r=deploy.robot;kin=build_model.arm_kinematics.ArmKinematics(r.URDF_PATH,r.ARM_BASE_BODY,r.END_EFFECTOR_BODY,r.ARM_JOINTS,r.TCP_OFFSET)
    limits=np.asarray(kin.limits);scale=(limits[:,1]-limits[:,0])/2;offset=limits.mean(-1)
    cfg={'scene':{'robot':{'init_state':{'joint_pos':dict(r.DEFAULT_JOINT_POS)|{n:0. for n in r.ARM_JOINTS}}}},
        'actions':{'arm':{'class_type':'FoldedArmAction','mapping':'joint_limits_affine_v2','scale':dict(zip(r.ARM_JOINTS,scale)),
                          'offset':dict(zip(r.ARM_JOINTS,offset))}},
        'commands':{'ee_pose':{'workspace_file':str(ROOT/'data/wf_arm_workspace_v1.json'),'workspace_fraction':.25}}}
    model=mujoco.MjModel.from_xml_path(str(deploy.build_model(tmp_path/'scene.xml')));data=mujoco.MjData(model)
    io=deploy.RobotIO(model,'wbc',cfg);io.reset(data)
    np.testing.assert_array_equal(data.ctrl[io.actuator_ids[16:22]],0)
    commands=deploy.Commands(io,data,[0,0,0],None,.04,431)
    # Wheel ground contact must not reject a collision-free arm target.
    data.qpos[2]-=.03;mujoco.mj_forward(model,data)
    pose=commands.snapshot()
    assert commands.position_bounds[0][2]<=pose[5]<=commands.position_bounds[1][2]
    assert commands.workspace.project(data,commands.workspace.home_pose(data))
    goal=commands.workspace.home_pose(data);goal[2]+=.02
    assert commands.workspace.project(data,goal)
    invalid=goal.copy();invalid[0]=5.
    assert not commands.workspace.project(data,invalid)
    mapper=GamepadCommands(commands)
    mapper.update(PadState(enable=True,dpad_y=-1),.02)
    assert not commands.arm_home
    mapper.update(PadState(home=True),.02)
    assert commands.arm_home
    io.apply_action(data,np.ones(23),hold_arm_home=True)
    np.testing.assert_array_equal(data.ctrl[io.actuator_ids[16:22]],0)
    np.testing.assert_allclose(io.previous_action[16:22],io.arm_home_action)
    assert io.action_contract=='folded_workspace_v2'


def test_workspace_commands_do_not_require_mujoco_in_isaac_python(tmp_path):
    import subprocess
    import yaml
    params=tmp_path/'params';params.mkdir()
    (params/'env.yaml').write_text(yaml.safe_dump({'commands':{'ee_pose':{'workspace_file':str(ROOT/'data/wf_arm_workspace_v1.json'),
        'workspace_fraction':.25}},'actions':{'arm':{'mapping':'joint_limits_affine_v2'}}}))
    program=("import sys; sys.modules['mujoco']=None; "
        "from pathlib import Path; from types import SimpleNamespace; "
        f"sys.path.insert(0,{str(ROOT/'scripts')!r}); from wf_workspace import references; "
        f"args=SimpleNamespace(checkpoint=Path({str(tmp_path/'model.pt')!r}),seed=42,seeds=1); "
        "q,p=references(args,0.); assert q.shape==(6,6) and p.shape==(6,7) and (q==0).all(); "
        "q,p=references(args,20.); assert (q==0).all(); print('passed without MuJoCo')")
    result=subprocess.run([sys.executable,'-c',program],capture_output=True,text=True)
    assert result.returncode==0,result.stdout+result.stderr


def test_acceptance_rejects_departing_folded_home_before_any_target():
    sys.path.insert(0,str(ROOT/'scripts'))
    from wf_workspace import finish
    args=SimpleNamespace(_initial_arm_max=0.,_workspace_fraction=.25,_workspace_action_mapping='joint_limits_affine_v2')
    times=np.arange(1000)*.02
    samples=[{'time':np.array(t),'arm_joint_position':np.zeros((6,6)),
        'arm_target':np.zeros((6,6)),'arm_contact_force':np.zeros(6)} for t in times]
    quality=SimpleNamespace(samples=samples)
    assert finish(args,{'passed':True,'gates':{}},quality)['passed']
    for sample in samples:
        if .2<=float(sample['time'])<=1.:sample['arm_joint_position'][:]=.2
    result=finish(args,{'passed':True,'gates':{}},quality)
    assert not result['passed'] and not result['folded_gates']['startup_folded_hold']
    assert result['folded_gates']['return_to_folded_joint_rms']


def test_folded_io_uses_saved_contract_and_keeps_legacy_defaults(tmp_path):
    r=deploy.robot;kin=build_model.arm_kinematics.ArmKinematics(r.URDF_PATH,r.ARM_BASE_BODY,r.END_EFFECTOR_BODY,r.ARM_JOINTS,r.TCP_OFFSET)
    cfg={'scene':{'robot':{'init_state':{'joint_pos':dict(r.DEFAULT_JOINT_POS)|{n:0. for n in r.ARM_JOINTS}}}},
         'actions':{'arm':{'class_type':'FoldedArmAction','scale':dict(zip(r.ARM_JOINTS,kin.scales))}}}
    model=mujoco.MjModel.from_xml_path(str(deploy.build_model(tmp_path/'scene.xml')));data=mujoco.MjData(model)
    legacy=deploy.RobotIO(model);legacy.reset(data);original=legacy.tcp_pose(data)
    folded=deploy.RobotIO(model,'flat',cfg);folded.reset(data)
    np.testing.assert_array_equal(data.qpos[folded.qadr[16:22]],0)
    np.testing.assert_allclose(folded.tcp_pose(data)[:3],[.238597928,0,.229199517],atol=1e-8)
    folded.apply_action(data,np.ones(23));np.testing.assert_allclose(folded.arm_targets,[.016,.016,0,.016,.016,.016])
    folded.apply_action(data,np.zeros(23));np.testing.assert_array_equal(folded.arm_targets,0)
    legacy.reset(data);np.testing.assert_allclose(legacy.tcp_pose(data),original,atol=1e-10)


def test_cleanup_protects_referenced_final_and_recent_models(tmp_path,monkeypatch):
    spec=importlib.util.spec_from_file_location('wf_cleanup',ROOT/'scripts/organize_wf_artifacts.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);module.ROOT=tmp_path
    run=tmp_path/'logs/rsl_rl/test/old';run.mkdir(parents=True)
    old=time.time()-7200
    for index in [0,50,100]:
        p=run/f'model_{index}.pt';p.write_bytes(b'checkpoint');os.utime(p,(old,old))
    docs=tmp_path/'docs';docs.mkdir();(docs/'record.md').write_text('logs/rsl_rl/test/old/model_50.pt')
    recent=tmp_path/'logs/rsl_rl/test/recent';recent.mkdir();(recent/'model_0.pt').write_bytes(b'recent')
    (tmp_path/'outputs').mkdir()
    monkeypatch.setattr(sys,'argv',['organize_wf_artifacts.py','--apply']);module.main()
    assert not (run/'model_0.pt').exists()
    assert (run/'model_50.pt').exists() and (run/'model_100.pt').exists()
    assert (recent/'model_0.pt').exists()
    report=json.loads(next((tmp_path/'logs/cleanup').glob('*.json')).read_text())
    assert len(report['deleted_intermediate_checkpoints'])==1


def test_offline_ik_jacobian_matches_finite_differences_and_recovers_height():
    r=deploy.robot
    kin=build_model.arm_kinematics.ArmKinematics(r.URDF_PATH,r.ARM_BASE_BODY,r.END_EFFECTOR_BODY,r.ARM_JOINTS,r.TCP_OFFSET)
    q=torch.tensor([[.2,.7,-1.4,.1,.3,-.2],[-.3,1.1,-1.9,-.2,.5,.4]],dtype=torch.float64)
    jac=kin.jacobian(q)
    for index in range(6):
        step=torch.zeros_like(q);step[:,index]=1e-6
        finite=(kin.forward(q+step)[:,:3]-kin.forward(q-step)[:,:3])/2e-6
        torch.testing.assert_close(jac[:,:3,index],finite,atol=1e-8,rtol=1e-5)
    target=kin.forward(q);target[:,2]+=.008
    solved,position,orientation=kin.inverse(target,q,iterations=32)
    assert position.max()<.001 and orientation.max()<.01
    assert (solved-q).abs().max()>.001


def test_urdf_gravity_labels_match_mujoco_inverse_dynamics(tmp_path):
    sys.path.insert(0,str(ROOT/'scripts'))
    from wf_arm_supervision import ArmGravity
    model=mujoco.MjModel.from_xml_path(str(deploy.build_model(tmp_path/'gravity.xml')))
    data=mujoco.MjData(model);io=deploy.RobotIO(model);io.reset(data)
    q=np.array([.2,.7,-1.4,.1,.3,-.2]);opening=.045
    data.qpos[io.qadr[16:22]]=q;data.qpos[io.qadr[22:24]]=[opening/2,-opening/2]
    mujoco.mj_forward(model,data)
    vertical=data.xmat[io.reference_id].reshape(3,3)[2]
    torque,grip=ArmGravity(build_model).torque(torch.tensor(q[None]),torch.tensor(vertical[None]),torch.tensor([opening],dtype=torch.float64),True)
    np.testing.assert_allclose(torque[0],data.qfrc_bias[io.vadr[16:22]],atol=1e-8)
    np.testing.assert_allclose(grip[0],(data.qfrc_bias[io.vadr[22]]-data.qfrc_bias[io.vadr[23]])/2,atol=1e-8)


def test_training_rehearsal_retains_reference_without_freezing_actor(tmp_path):
    sys.path.insert(0,str(ROOT/'scripts/rsl_rl'))
    from wf_rehearsal import install_rehearsal
    class Policy(torch.nn.Module):
        def __init__(self):
            super().__init__();self.actor=torch.nn.Sequential(torch.nn.Linear(273,23),torch.nn.Tanh())
            self.actor_obs_normalizer=torch.nn.Identity()
        def get_actor_obs(self,obs):return obs
    torch.manual_seed(7);policy=Policy()
    checkpoint=tmp_path/'reference.pt'
    torch.save({'model_state_dict':policy.state_dict()},checkpoint)
    rollout=torch.randn(2,4,273)
    initial=policy.actor(rollout.flatten(0,1)).detach().clone()
    algorithm=SimpleNamespace(policy=policy,device='cpu',max_grad_norm=1.,
        storage=SimpleNamespace(observations=rollout),optimizer=torch.optim.SGD(policy.parameters(),lr=.001))
    record=install_rehearsal(algorithm,checkpoint,batch_size=8)
    for _ in range(20):
        algorithm.optimizer.zero_grad();(-policy.actor(rollout.flatten(0,1)).mean()).backward();algorithm.optimizer.step()
    change=(policy.actor(rollout.flatten(0,1))-initial).abs().mean().item()
    assert 0<change<.01
    assert record['optimizer_steps']==20 and record['last_loss']>0


def test_stage_reinitialization_preserves_approval_and_requires_new_ppo(tmp_path):
    sys.path.insert(0,str(ROOT/'scripts'))
    from train_wf_workspace import WorkspaceSequence
    old=tmp_path/'approved.pt';old.write_bytes(b'old')
    replacement=tmp_path/'improved.pt';replacement.write_bytes(b'new')
    sequence=WorkspaceSequence.__new__(WorkspaceSequence)
    sequence.args=SimpleNamespace(initial_checkpoint=old,chunk_iterations=500,num_envs=64,
        rehearsal_checkpoint=replacement)
    approved={'id':'arm_0.25_speed_0.2','status':'approved','checkpoint':str(old)}
    sequence.state={'stages':[approved],'experiment_name':'test_workspace',
        'stage_initializations':{'arm_0.50_speed_0.2':str(replacement)}}
    sequence.directory=tmp_path
    sequence.update=lambda **changes:sequence.state.update(changes)
    captured=[]
    class CapturedTraining(Exception):pass
    def execute(command,*args,**kwargs):
        captured.extend(command);raise CapturedTraining()
    sequence.execute=execute
    try:sequence.run()
    except CapturedTraining:pass
    else:raise AssertionError('Must train the replacement before accepting it')
    assert sequence.state['stages'][0]==approved
    assert sequence.state['stages'][1]['status']=='training'
    assert sequence.state['stages'][1]['iterations']==0
    assert captured[captured.index('--wf_init_checkpoint')+1]==str(replacement)
    assert captured[captured.index('--max_iterations')+1]=='500'


@pytest.mark.parametrize('full_tcp',[False,True])
def test_split_arm_head_is_independent_of_horizontal_drive_and_exports(full_tcp):
    sys.path.insert(0,str(ROOT/'scripts/rsl_rl'))
    from wf_actor import WorkspaceActor,arm_feature_columns
    torch.manual_seed(14)
    actor=WorkspaceActor(torch.nn.Sequential(torch.nn.Linear(273,23),torch.nn.Tanh()),full_tcp=full_tcp).eval()
    observation=torch.randn(8,273)
    changed=observation.clone();irrelevant=sorted(set(range(273))-set(arm_feature_columns(full_tcp)))
    changed[:,irrelevant]=torch.randn(8,len(irrelevant))*10
    with torch.inference_mode():
        first=actor(observation);second=actor(changed)
        torch.testing.assert_close(first[:,16:],second[:,16:],rtol=0,atol=0)
        assert not torch.allclose(first[:,:16],second[:,:16])
        torch.testing.assert_close(torch.jit.script(actor)(observation),first,rtol=0,atol=0)
        relevant=observation.clone();relevant[:,242]+=.1
        assert not torch.allclose(actor(relevant)[:,16:],first[:,16:])
        if full_tcp:
            for index in range(252,273):
                measured=observation.clone();measured[:,index]+=.1
                assert not torch.allclose(actor(measured)[:,16:],first[:,16:])


def test_target_refinement_cannot_bypass_preflight_or_joint_training():
    sys.path.insert(0,str(ROOT/'scripts'))
    from train_wf_workspace import WorkspaceSequence
    sequence=WorkspaceSequence.__new__(WorkspaceSequence)
    sequence.state={'target_refinement':True}
    assert sequence.stage_specs()==[(1.,1.)]
    # A new mild-terrain refinement already has a full-workspace policy.
    # Supplying its bank/lateral commands must not restart the 0.5 curriculum.
    sequence.state.update(workspace_file='piper_x_v2.json',lateral_limit_m_s=.1)
    assert sequence.stage_specs()==[(1.,1.)]
    try:sequence.run()
    except RuntimeError as error:assert 'preflight' in str(error)
    else:raise AssertionError('Missing target preflight must stop refinement')
    try:sequence.approve({'iterations':0},Path('/unused'),1.,1.,{})
    except RuntimeError as error:assert '500 joint PPO' in str(error)
    else:raise AssertionError('Initialization must never become final approval')
    sequence.args=SimpleNamespace(initial_checkpoint=Path('/unused'))
    sequence.state.update(initial_preflight={},stages=[{'id':'arm_0.50_speed_1.0','status':'approved'}])
    try:sequence.run()
    except ValueError as error:assert 'does not match requested stage' in str(error)
    else:raise AssertionError('A changed stage list must not silently skip required full-range training')


def test_training_restores_split_structure_without_changing_exploration(tmp_path):
    import yaml
    sys.path.insert(0,str(ROOT/'scripts/rsl_rl'))
    from wf_policy import restore_actor_architecture
    params=tmp_path/'params';params.mkdir()
    cfg=SimpleNamespace(policy=SimpleNamespace(wheel_min_std=.1,yaw_assistance=.2))
    for split in [True,False]:
        (params/'agent.yaml').write_text(yaml.safe_dump({'policy':{'workspace_split':split,'yaw_assistance':0.}}))
        restore_actor_architecture(cfg,tmp_path/'model.pt')
        assert cfg.policy.workspace_split is split
        assert cfg.policy.wheel_min_std==.1 and cfg.policy.yaw_assistance==.2


def test_cpu_acceptance_does_not_publish_gpu_default(tmp_path,monkeypatch):
    sys.path.insert(0,str(ROOT/'scripts'))
    import train_wf_workspace as workflow
    monkeypatch.setattr(workflow,'BASE',tmp_path/'workspace')
    monkeypatch.setattr(workflow,'ROOT',tmp_path)
    checkpoint=tmp_path/'model.pt';checkpoint.write_bytes(b'candidate')
    reports={};folded={key:True for key in ['folded_initialization','startup_folded_hold','return_to_folded_joint_rms','arm_target_rate_limit','no_arm_collision']}
    for name in ['isaac','mujoco','isaac_negative_yaw','mujoco_negative_yaw']:
        path=tmp_path/(name+'.json');path.write_text(json.dumps({'passed':True,'evaluation_protocol':workflow.PROTOCOL,
            'checkpoint':str(checkpoint),'workspace_fraction':1.,'arm_action_mapping':'joint_limits_affine_v2',
            'folded_gates':folded,'gates':folded}));reports[name]=str(path)
    sequence=workflow.WorkspaceSequence.__new__(workflow.WorkspaceSequence)
    sequence.state={'training_device':'cpu'};sequence.args=SimpleNamespace(evaluation_seeds=6)
    sequence.directory=tmp_path;sequence.update=lambda **changes:sequence.state.update(changes)
    record={'iterations':500}
    assert not sequence.approve(record,checkpoint,1.,1.,reports)
    assert record['status']=='cpu_validated'
    assert sequence.state['status']=='awaiting_gpu_validation'
    assert (tmp_path/'workspace/cpu_validated_wbc.json').exists()
    assert not (tmp_path/'logs/wf_training_sequence/approved_wbc.json').exists()

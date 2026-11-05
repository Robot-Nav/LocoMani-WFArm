"""Deployment requires complete evidence for the exact policy and terrain."""
import sys,json
from pathlib import Path
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from continue_wf_whole_robot import NOMINAL,ROUGH,ROBUST,validate_final_reports
from wf_robustness import push_velocity


def evidence(tmp_path):
    checkpoint=tmp_path/'model.pt';checkpoint.touch()
    def report(name,protocol,**extra):
        p=tmp_path/f'{name}.json'
        p.write_text(json.dumps(dict(passed=True,gates={'physical':True},checkpoint=str(checkpoint),
            evaluation_protocol=protocol,base_velocity_reference='root_com_in_body_frame',**extra)));return str(p)
    folded=dict.fromkeys(['folded_initialization','startup_folded_hold','return_to_folded_joint_rms','arm_target_rate_limit','no_arm_collision'],True)
    nominal={k:report(k,'wf_quality_v7_free_contacts_flat',workspace_fraction=1.,folded_gates=folded,
        folded_metrics={'initial_arm_max_abs_rad':0.}) for k in NOMINAL}
    stationary={k:report('stationary_'+k,'wf_stationary_audit_v2_free_contacts') for k in ['isaac','mujoco']}
    cartesian=report('cartesian','wf_cartesian_6dof_v1')
    extra={k:report(k,'wf_quality_v9_shared_mild_terrain',terrain_sha256='same_surface') for k in ROUGH}
    extra.update({k:report(k,'wf_quality_v10_perturbations',recovery_windows=[{},{}]) for k in ROBUST})
    extra['cartesian_isaac']=report('cartesian_isaac','wf_cartesian_6dof_isaac_v1',reference_mujoco_report=cartesian)
    return checkpoint,nominal,stationary,cartesian,extra


def test_all_whole_robot_evidence_is_required(tmp_path):
    items=evidence(tmp_path);validate_final_reports(*items)
    del items[-1][next(iter(ROBUST))]
    with pytest.raises(ValueError,match='every nominal'):
        validate_final_reports(*items)


def test_new_terrain_workflow_preserves_update_protection_and_arm_solver(tmp_path):
    import yaml
    from continue_wf_whole_robot import continuation_training_options
    checkpoint=tmp_path/'model.pt';checkpoint.touch()
    (tmp_path/'code').mkdir();(tmp_path/'params').mkdir()
    (tmp_path/'params/env.yaml').write_text(yaml.safe_dump({'wf_arm_goal_solver':'bounded_dls_v2'}))
    (tmp_path/'code/runtime_contract.json').write_text(json.dumps({
        'grouped_ppo':{'transactional_mean_updates':True,'independent_variance_learning':True},
        'training_robustness_refinement':{'leg_reset_range_rad':.12,'sensor_noise_scale':.2}}))
    options=continuation_training_options(checkpoint)
    for flag in ['--headwise-updates','--transactional-updates','--adaptive-variance','--robust-arm-ik']:
        assert flag in options
    assert options[options.index('--leg-reset-range')+1]=='0.12'
    assert options[options.index('--sensor-noise-scale')+1]=='0.2'
    (tmp_path/'params/env.yaml').write_text(yaml.safe_dump({'wf_arm_goal_solver':'bounded_dls_v3_directional',
        'wf_mujoco_training_envs':128,'scene':{'num_envs':512}}))
    options=continuation_training_options(checkpoint)
    assert '--directional-arm-ik' in options
    assert options[options.index('--mujoco-training-envs')+1]=='128'
    assert options[options.index('--num-envs')+1]=='512'
    # A recorded resume configuration has priority over source defaults.
    options=continuation_training_options(checkpoint,{'sensor_noise_scale':.4,'progressive_workspace_curriculum':True})
    assert options[options.index('--sensor-noise-scale')+1]=='0.4'
    assert '--progressive-workspace-curriculum' in options
    # A direct-MuJoCo checkpoint records the same optimizer contract at root.
    (tmp_path/'code/runtime_contract.json').rename(tmp_path/'mujoco_training.json')
    options=continuation_training_options(checkpoint)
    assert '--transactional-updates' in options
    assert options[options.index('--sensor-noise-scale')+1]=='0.2'


def test_legacy_continuation_does_not_enable_unrequested_training_variants(tmp_path):
    from continue_wf_whole_robot import continuation_training_options
    assert continuation_training_options(tmp_path/'model.pt')==[]


def test_physical_episode_warmup_continues_and_explicit_false_disables_it(tmp_path):
    from continue_wf_whole_robot import continuation_training_options
    (tmp_path/'code').mkdir()
    (tmp_path/'code/runtime_contract.json').write_text(json.dumps({'physical_episode_warmup':{
        'status':'physical_warmup_complete_no_learning'}}))
    assert '--desynchronize-rollouts' in continuation_training_options(tmp_path/'model.pt')
    assert '--desynchronize-rollouts' not in continuation_training_options(
        tmp_path/'model.pt',{'desynchronize_rollouts':False})


def test_observer_domain_balance_survives_continuation_and_explicit_override(tmp_path):
    import yaml
    from continue_wf_whole_robot import continuation_training_options
    (tmp_path/'params').mkdir()
    (tmp_path/'params/env.yaml').write_text(yaml.safe_dump({'wf_balance_observer_domains':True,
        'wf_balance_physics_domains':True}))
    options=continuation_training_options(tmp_path/'model.pt')
    assert '--balance-observer-domains' in options and '--balance-physics-domains' in options
    assert '--balance-observer-domains' not in continuation_training_options(
        tmp_path/'model.pt',{'balance_observer_domains':False})


def test_height_reward_refinement_survives_terrain_continuation_and_explicit_override(tmp_path):
    import yaml
    from continue_wf_whole_robot import continuation_training_options
    (tmp_path/'params').mkdir()
    (tmp_path/'params/env.yaml').write_text(yaml.safe_dump({'rewards':{
        'base_height':{'weight':-100.,'params':{'target_height':.5}}}}))
    options=continuation_training_options(tmp_path/'model.pt')
    assert options[options.index('--base-height-weight')+1]=='-100.0'
    options=continuation_training_options(tmp_path/'model.pt',{'base_height_reward_weight':-60.})
    assert options[options.index('--base-height-weight')+1]=='-60.0'
    assert '--base-height-weight' not in continuation_training_options(
        tmp_path/'model.pt',{'base_height_reward_weight':-20.})


def test_tcp_reward_precision_is_preserved_and_default_can_be_restored(tmp_path):
    import yaml
    from continue_wf_whole_robot import continuation_training_options
    (tmp_path/'params').mkdir()
    (tmp_path/'params/env.yaml').write_text(yaml.safe_dump({'rewards':{
        'tcp_position':{'weight':3.,'params':{'std':.08}}}}))
    options=continuation_training_options(tmp_path/'model.pt')
    assert options[options.index('--tcp-position-std')+1]=='0.08'
    assert '--tcp-position-std' not in continuation_training_options(
        tmp_path/'model.pt',{'tcp_position_reward_std_m':.12})


def test_backtracking_continuation_preserves_all_required_optimizer_flags(tmp_path):
    from continue_wf_whole_robot import continuation_training_options
    (tmp_path/'code').mkdir()
    (tmp_path/'code/runtime_contract.json').write_text(json.dumps({'grouped_ppo':{'backtracking_mean_updates':True}}))
    options=continuation_training_options(tmp_path/'model.pt')
    for flag in ['--headwise-updates','--transactional-updates','--backtracking-updates']:assert flag in options
    assert '--backtracking-updates' not in continuation_training_options(tmp_path/'model.pt',{'backtracking_updates':False})


def test_td3_continuation_preserves_algorithm_and_equal_physics_batches(tmp_path):
    import yaml
    from continue_wf_whole_robot import continuation_training_options
    (tmp_path/'params').mkdir()
    (tmp_path/'params/env.yaml').write_text(yaml.safe_dump(dict(wf_training_algorithm='wf_asymmetric_td3_v1',
        wf_mujoco_training_envs=128,wf_balance_physics_domains=True,scene=dict(num_envs=512))))
    options=continuation_training_options(tmp_path/'model.pt')
    assert '--td3' in options and '--headwise-updates' in options and '--balance-physics-domains' in options
    assert options[options.index('--mujoco-training-envs')+1]=='128'
    assert options[options.index('--num-envs')+1]=='512'
    assert '--adaptive-variance' not in options
    assert '--td3' not in continuation_training_options(tmp_path/'model.pt',{'td3':False})


@pytest.mark.parametrize('change',[{'workspace_fraction':.5},{'workspace_fraction':.75},
    {'folded_metrics':{'initial_arm_max_abs_rad':.1}},{'folded_gates':{}}])
def test_partial_workspace_or_repositioned_arm_cannot_finish_whole_robot_training(tmp_path,change):
    items=evidence(tmp_path);p=Path(items[1]['isaac']);d=json.loads(p.read_text());d.update(change);p.write_text(json.dumps(d))
    with pytest.raises(ValueError,match='full workspace reached from the default folded start'):
        validate_final_reports(*items)


@pytest.mark.parametrize('change',[{'diagnostic_only':True},{'checkpoint':'older.pt'},{'passed':False},
    {'evaluation_protocol':'legacy_loose_protocol'},{'terrain_sha256':'other_surface'}])
def test_stale_diagnostic_failed_or_unmatched_terrain_cannot_publish(tmp_path,change):
    items=evidence(tmp_path);p=Path(items[-1]['rough_positive_mujoco'])
    d=json.loads(p.read_text());d.update(change);p.write_text(json.dumps(d))
    with pytest.raises(ValueError):validate_final_reports(*items)


def test_push_is_a_small_increment_at_two_explicit_instants():
    import numpy as np
    for t in [0.,7.98,8.02,13.98,14.02,20.]:assert not push_velocity(t,18).any()
    assert np.max(np.abs(push_velocity(8.,18)))==.1
    assert np.max(np.abs(push_velocity(14.,18)))==.1
    np.testing.assert_allclose(push_velocity(8.,18)[:6],-push_velocity(8.,18)[6:12])


@pytest.mark.parametrize('solver',['bounded_dls_v2','bounded_dls_v3_directional'])
def test_changed_arm_solver_requires_fresh_consistent_physical_reports(tmp_path,solver):
    import yaml
    items=evidence(tmp_path);params=tmp_path/'params';params.mkdir()
    (params/'agent.yaml').write_text(yaml.safe_dump({'policy':{'workspace_arm_joint_goal':True}}))
    (params/'env.yaml').write_text(yaml.safe_dump({'wf_arm_goal_solver':solver}))
    for path in list(items[1].values())+list(items[2].values())+[items[3]]+list(items[4].values()):
        p=Path(path);d=json.loads(p.read_text());d['arm_goal_solver']=solver;p.write_text(json.dumps(d))
    for path,protocol in [(items[3],'wf_cartesian_6dof_planned_v2'),(items[4]['cartesian_isaac'],'wf_cartesian_6dof_isaac_planned_v2')]:
        p=Path(path);d=json.loads(p.read_text());d.update(evaluation_protocol=protocol,
            kinematic_joint_goal_planning=True,policy_driven_motor_targets=True,initial_home_servo_hold_s=0.)
        p.write_text(json.dumps(d))
    validate_final_reports(*items)
    p=Path(items[1]['isaac']);d=json.loads(p.read_text());d.pop('arm_goal_solver');p.write_text(json.dumps(d))
    with pytest.raises(ValueError,match='exact saved arm goal solver'):validate_final_reports(*items)


def test_cartesian_engines_must_use_the_same_targets(tmp_path):
    items=evidence(tmp_path);p=Path(items[-1]['cartesian_isaac']);d=json.loads(p.read_text())
    d['reference_mujoco_report']='older_targets.json';p.write_text(json.dumps(d))
    with pytest.raises(ValueError,match='targets must match'):validate_final_reports(*items)


def test_legacy_link_velocity_cannot_certify_mujoco_against_isaac_com_velocity(tmp_path):
    items=evidence(tmp_path);p=Path(items[1]['mujoco']);d=json.loads(p.read_text())
    d.pop('base_velocity_reference');p.write_text(json.dumps(d))
    with pytest.raises(ValueError,match='same base COM'):validate_final_reports(*items)


def test_planned_arm_acceptance_identifies_the_planner_and_has_no_motor_override(tmp_path):
    import yaml
    items=evidence(tmp_path);checkpoint=items[0]
    params=tmp_path/'params';params.mkdir()
    (params/'agent.yaml').write_text(yaml.safe_dump({'policy':{'workspace_arm_joint_goal':True}}))
    # Legacy evidence cannot silently certify a different observation contract.
    with pytest.raises(ValueError,match='protocol'):validate_final_reports(*items)
    for path,protocol in [(items[3],'wf_cartesian_6dof_planned_v2'),(items[4]['cartesian_isaac'],'wf_cartesian_6dof_isaac_planned_v2')]:
        p=Path(path);d=json.loads(p.read_text());d.update(evaluation_protocol=protocol,
            kinematic_joint_goal_planning=True,policy_driven_motor_targets=True,initial_home_servo_hold_s=0.)
        p.write_text(json.dumps(d))
    validate_final_reports(*items)
    p=Path(items[3]);d=json.loads(p.read_text());d['initial_home_servo_hold_s']=.5;p.write_text(json.dumps(d))
    with pytest.raises(ValueError,match='motor overrides'):validate_final_reports(*items)


def test_simulator_leases_bound_concurrency_and_release_after_errors(tmp_path,monkeypatch):
    import train_wf_sequence as sequence
    monkeypatch.setattr(sequence,'ROOT',tmp_path)
    def no_block(_):raise RuntimeError('would wait')
    states=[]
    with sequence.isaac_gpu_slot(lambda **s:states.append(s)):
        with sequence.isaac_gpu_slot(lambda **s:states.append(s)):
            with monkeypatch.context() as patch:
                patch.setattr(sequence.time,'sleep',no_block)
                with pytest.raises(RuntimeError,match='would wait'):
                    with sequence.isaac_gpu_slot(lambda **s:states.append(s)):pass
    assert any(s.get('waiting_for_gpu_slot') for s in states)
    # The two completed contexts leave their slots available for later work.
    with sequence.isaac_gpu_slot(lambda **s:states.append(s)):pass
def test_fixed_replay_continuation_keeps_frozen_reference_and_explicit_workflow_choice(tmp_path):
    import hashlib
    from continue_wf_whole_robot import continuation_rehearsal_checkpoint
    checkpoint=tmp_path/'model.pt';checkpoint.write_bytes(b'new trained policy')
    reference=tmp_path/'frozen.pt';reference.write_bytes(b'exact reference')
    (tmp_path/'code').mkdir()
    (tmp_path/'code/runtime_contract.json').write_text(json.dumps({'workspace_rehearsal':{
        'checkpoint':str(reference),'sha256':hashlib.sha256(reference.read_bytes()).hexdigest(),
        'fixed_body_replay':{'rows':64}}}))
    assert continuation_rehearsal_checkpoint(checkpoint)==reference
    assert continuation_rehearsal_checkpoint(checkpoint,mild=True)==checkpoint
    assert continuation_rehearsal_checkpoint(checkpoint,{'rehearsal_checkpoint':str(checkpoint)})==checkpoint
    reference.write_bytes(b'changed reference')
    with pytest.raises(ValueError,match='exact saved frozen reference'):
        continuation_rehearsal_checkpoint(checkpoint)


def test_legacy_reference_continuation_remains_the_source_policy(tmp_path):
    from continue_wf_whole_robot import continuation_rehearsal_checkpoint
    checkpoint=tmp_path/'model.pt'
    assert continuation_rehearsal_checkpoint(checkpoint)==checkpoint



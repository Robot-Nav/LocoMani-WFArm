"""Bounded training-only static-support bootstrap, with moving-actor retention.

Inverse-static actions are labels during collection, never an inference rule.
The physical arm remains free and is controlled by the original neural head.
Only the base controller is fitted; the arm, observer and normalizer are frozen.
Every resulting checkpoint still requires independent free-base rollouts.
"""
import argparse
import copy
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'mujoco/deploy/deploy_mujoco/wf_arm_tbot'))
import wf_arm_tbot as deploy


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def home_command(io, data):
    """Follow the base with the folded pose, including its world height."""
    from build_model import arm_kinematics
    if not hasattr(io, '_bootstrap_home_pose'):
        r = deploy.robot
        kin = arm_kinematics.ArmKinematics(r.URDF_PATH, r.ARM_BASE_BODY,
                                          r.END_EFFECTOR_BODY, r.ARM_JOINTS, r.TCP_OFFSET)
        io._bootstrap_home_pose = kin.forward(torch.zeros(1, 6, dtype=torch.float64))[0].numpy()
    pose = io._bootstrap_home_pose.copy()
    rotation = data.xmat[io.reference_id].reshape(3, 3)
    pose[2] = data.xpos[io.reference_id, 2] + (rotation @ pose[:3])[2]
    return np.r_[np.zeros(3), pose, .04]


def collect(actor, cfg, model, leg_target, episodes, seed, student_fraction=0.):
    """DAgger training states; teacher interventions are explicitly diagnostic."""
    import mujoco
    from wf_teacher_observation import mujoco_base_velocity_b
    rng = np.random.default_rng(seed)
    observations, targets, episode_ids, rows = [], [], [], []
    for episode in range(episodes):
        data = mujoco.MjData(model)
        io = deploy.RobotIO(model, 'wbc', cfg)
        io.reset(data)
        data.qpos[io.qadr[:12]] += rng.uniform(-.015, .015, 12)
        yaw = rng.uniform(-np.pi, np.pi)
        data.qpos[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        mujoco.mj_forward(model, data)
        samples = []
        with torch.inference_mode():
            for step in range(500):
                observation = io.observe(data, home_command(io, data), planned_reference=np.zeros(6))
                action = actor(torch.from_numpy(observation)[None])[0].cpu().numpy()
                label = np.r_[leg_target, np.zeros(4)].astype(np.float32)
                observations.append(observation.copy())
                targets.append(label)
                episode_ids.append(episode)
                # Smooth mixing creates off-reference states during training.
                action[:16] = label * (1 - student_fraction) + action[:16] * student_fraction
                io.apply_action(data, action)
                mujoco.mj_step(model, data, nstep=deploy.policy_decimation(model))
                if step >= 100:
                    velocity = mujoco_base_velocity_b(model, data, io.base_id)
                    samples.append(np.r_[velocity[:2], data.qvel[io.vadr[12:16]],
                                         data.xpos[io.base_id, 2], data.qpos[io.qadr[16:22]]])
        a = np.asarray(samples)
        rows.append(dict(episode=episode, xy_rms_m_s=float(np.mean(np.sum(a[:, :2]**2, -1))**.5),
                         wheel_rms_rad_s=float(np.sqrt(np.mean(a[:, 2:6]**2, 0)).max()),
                         median_height_m=float(np.median(a[:, 6])),
                         arm_max_abs_rad=float(np.abs(a[:, 7:]).max())))
    return np.stack(observations), np.stack(targets), np.asarray(episode_ids), rows


def fit_static_controller(student, reference, static_obs, targets, episode_ids,
                          moving_obs, steps, device, seed, domain_ids=None,static_wheel_weight=10.):
    """Fit static support while keeping moving actions close to the source."""
    torch.manual_seed(seed)
    student.to(device)
    reference.to(device)
    for parameter in student.parameters():
        parameter.requires_grad_(False)
    for parameter in student.actor.base.core.parameters():
        parameter.requires_grad_(True)
    optimizer = torch.optim.Adam(student.actor.base.core.parameters(), lr=3e-5)
    x = torch.as_tensor(static_obs, device=device)
    y = torch.as_tensor(targets, device=device)
    episodes = torch.as_tensor(episode_ids, device=device)
    domains = torch.zeros_like(episodes) if domain_ids is None else torch.as_tensor(domain_ids, device=device)
    hold = torch.zeros_like(episodes, dtype=torch.bool)
    train_groups = []
    for domain in domains.unique():
        members = domains == domain
        held = members & (episodes == episodes[members].max())
        hold |= held
        group = torch.where(members & ~held)[0]
        if not len(group) or not held.any():
            raise ValueError('Static collection needs independent held-out trajectories in every domain')
        train_groups.append(group)
    move = torch.as_tensor(moving_obs, device=device)
    if not torch.isfinite(move).all() or move.shape[1] != 273:
        raise ValueError('Moving replay must contain finite deployable actor inputs')
    if (move[:, 225:228].abs().amax(-1) < 1e-6).any():
        raise ValueError('Moving retention replay must exclude static commands')
    with torch.inference_mode():
        move_target = torch.cat([reference(chunk)[:, :16] for chunk in move.split(2048)])
        old_static = reference(x[hold])
    history = []
    for step in range(1, steps + 1):
        # Equal static label influence for each engine, independent of row count.
        static_ids = torch.cat([group[torch.randint(len(group), (max(1,512//len(train_groups)),), device=device)]
                                for group in train_groups])
        move_ids = torch.randint(len(move), (512,), device=device)
        pred = student(x[static_ids])[:, :16]
        moving_error = student(move[move_ids])[:, :16] - move_target[move_ids]
        # All losses balance leg and wheel groups, independent of joint count.
        static_error = pred - y[static_ids]
        loss = (static_error[:, :12].square().mean() + static_wheel_weight * static_error[:, 12:].square().mean()
                + 10 * moving_error[:, :12].square().mean() + 100 * moving_error[:, 12:].square().mean())
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.actor.base.core.parameters(), 1.)
        optimizer.step()
        if step % 200 == 0 or step == steps:
            with torch.inference_mode():
                pred = student(x[hold])
                new_move = torch.cat([student(chunk)[:, :16] for chunk in move.split(2048)])
                row = dict(step=step, loss=float(loss),
                           heldout_leg_label_rms=float((pred[:, :12]-y[hold, :12]).square().mean().sqrt()),
                           heldout_wheel_target_rms_rad_s=float((pred[:, 12:16]*12).square().mean().sqrt()),
                           retained_leg_action_rms_change=float((new_move[:, :12]-move_target[:, :12]).square().mean().sqrt()),
                           retained_wheel_target_rms_change_rad_s=float(((new_move[:, 12:]-move_target[:, 12:])*12).square().mean().sqrt()),
                           arm_output_max_abs_change=float((pred[:, 16:]-old_static[:, 16:]).abs().max()))
            history.append(row)
            print(json.dumps(row), flush=True)
    student.cpu()
    reference.cpu()
    return history


def save_candidate(source, student, output, metadata):
    output.mkdir(parents=True, exist_ok=False)
    shutil.copytree(source.parent / 'params', output / 'params')
    for name in ['env.pkl', 'agent.pkl']:
        (output / 'params' / name).unlink(missing_ok=True)
    raw = torch.load(source, map_location='cpu', weights_only=True)
    before = raw['model_state_dict']
    changed = []
    for name, value in student.actor.state_dict().items():
        key = 'actor.' + name
        value = value.detach().cpu()
        if not torch.equal(before[key], value):
            if not key.startswith('actor.base.core.'):
                raise RuntimeError(f'Unexpected parameter change: {key}')
            changed.append(key)
        before[key] = value
    raw.update(iter=0, infos=None)
    raw.pop('optimizer_state_dict', None)
    path = output / 'model_0.pt'
    torch.save(raw, path)
    marker = source.parent / 'workspace_supervised.json'
    inherited = json.loads(marker.read_text()) if marker.exists() else {}
    # This bootstrap intentionally changes the controller mean. Do not inherit
    # an ancestor's exact-preservation claim from its observer initialization.
    inherited.pop('mean_action_preservation_max_abs', None)
    inherited.update(status='static_support_bootstrap_requires_physics_not_approved',
                     source_checkpoint=str(source), source_sha256=sha(source),
                     optimizer_must_reset=True, automatic_deployment=False,
                     static_support_bootstrap=metadata | dict(changed_tensors=changed, checkpoint_sha256=sha(path)))
    (output / 'workspace_supervised.json').write_text(json.dumps(inherited, indent=2)+'\n')
    code = output / 'code'
    code.mkdir()
    shutil.copy2(__file__, code / Path(__file__).name)
    with torch.inference_mode():
        restored = deploy.CheckpointActor(path)
        probe = torch.zeros(4, 273)
        if not torch.equal(restored(probe), student(probe)):
            raise RuntimeError('Saved candidate differs from fitted actor')
    return path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--moving-replay', type=Path, required=True)
    p.add_argument('--moving-checkpoint',type=Path,help='Exact immutable collecting ancestor for retained moving observations')
    p.add_argument('--static-replay', type=Path, action='append', default=[], help='Additional independently collected engine-specific static labels')
    p.add_argument('--on-policy-static-replay',type=Path,action='append',default=[],help='Unmodified current-policy collection: retain its standing leg actions while fitting wheel precision')
    p.add_argument('--student-state-fraction',type=float,default=0.,help='Training-only DAgger collection mixture in [0,1]')
    p.add_argument('--static-wheel-weight',type=float,default=10.)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--steps', type=int, default=1200)
    p.add_argument('--episodes', type=int, default=6)
    p.add_argument('--device', default='cpu')
    p.add_argument('--seed', type=int, default=73129)
    args = p.parse_args()
    if args.output.exists() or not 1 <= args.steps <= 2000 or not 2 <= args.episodes <= 12:
        p.error('Use a new output directory, 1..2000 fit steps and 2..12 collection episodes')
    if not 0<=args.student_state_fraction<=1 or not 0<args.static_wheel_weight<=1000:
        p.error('Expected bounded collection mixture and static fitting weight')
    import mujoco
    from wf_rehearsal import load_fixed_body_replay
    torch.set_num_threads(4)
    source = args.checkpoint.resolve()
    cfg = deploy.training_config(source)
    reference = deploy.CheckpointActor(source).eval()
    if not hasattr(reference.actor.base, 'estimator'):
        raise ValueError('Static bootstrap requires the existing velocity-observer actor')
    moving_source=(args.moving_checkpoint or source).resolve()
    if moving_source!=source:
        ancestry=json.loads((source.parent/'workspace_supervised.json').read_text()).get('static_support_bootstrap',{})
        if ancestry.get('source_checkpoint')!=str(moving_source) or ancestry.get('source_sha256')!=sha(moving_source):
            raise ValueError('Retained moving observations require the exact recorded collecting ancestor')
    replay, provenance = load_fixed_body_replay(args.moving_replay, moving_source, 'cpu')
    stance_path = ROOT / 'logs/wf_base_height_feasibility/2026-11-01/analysis.json'
    stance = next(row for row in json.loads(stance_path.read_text())['results'] if row['root_height_m'] == .5)
    if not stance['geometrically_feasible'] or not stance['static_load_check']['within_existing_leg_target_range']:
        raise ValueError('Static reference must be physically feasible with unchanged action limits')
    target = np.array(stance['static_load_check']['required_leg_target_normalized'])
    temporary = args.output.parent / (args.output.name + '_collection')
    temporary.mkdir(parents=True, exist_ok=False)
    model = mujoco.MjModel.from_xml_path(str(deploy.build_model(temporary / 'scene.xml')))
    start = time.monotonic()
    x, y, ids, rows = collect(reference, cfg, model, target, args.episodes, args.seed,args.student_state_fraction)
    np.savez_compressed(temporary / 'training.npz', observations=x, targets=y, episode_ids=ids)
    (temporary / 'teacher_rollouts.json').write_text(json.dumps(rows, indent=2)+'\n')
    if any(row['xy_rms_m_s'] > .005 or row['wheel_rms_rad_s'] > .05 for row in rows):
        raise RuntimeError('Training reference did not itself stand still with the physical arm free')
    domains = np.zeros(len(x), dtype=np.int64)
    extra_provenance = []
    for domain, path in enumerate(args.static_replay, 1):
        metadata = json.loads(path.with_suffix('.metadata.json').read_text())
        if (metadata.get('status')!='static_support_training_only_not_acceptance'
                or metadata.get('seed')==42 or metadata.get('checkpoint_sha256')!=sha(source)
                or metadata.get('reference_sha256')!=sha(stance_path)
                or metadata.get('diagnostic_solver_velocity_iterations') is not None
                or metadata.get('diagnostic_solver_position_iterations') is not None
                or metadata.get('diagnostic_solver_type') is not None
                or metadata.get('diagnostic_physics_dt') is not None
                or metadata.get('replay_sha256')!=sha(path)):
            raise ValueError('Static replay must be independent training states of the exact reference')
        with np.load(path, allow_pickle=False) as data:
            a, b, c = (data[key].copy() for key in ['observations', 'targets', 'environment_ids'])
        if (a.shape!=(len(a),273) or b.shape!=(len(a),16) or c.shape!=(len(a),)
                or not all(np.isfinite(value).all() for value in [a,b,c])
                or not np.all(np.abs(a[:,225:228])<1e-6)
                or not np.allclose(b,np.r_[target,np.zeros(4)],atol=1e-7,rtol=0)):
            raise ValueError('Static replay contains incompatible observations or support targets')
        x, y, ids = np.concatenate([x,a]), np.concatenate([y,b]), np.concatenate([ids,c])
        domains = np.r_[domains, np.full(len(a),domain)]
        extra_provenance.append(metadata)
    for path in args.on_policy_static_replay:
        metadata=json.loads(path.with_suffix('.metadata.json').read_text())
        if (metadata.get('status')!='state_estimator_training_data_only_not_acceptance'
                or metadata.get('seed')==42 or metadata.get('checkpoint_sha256')!=sha(source)):
            raise ValueError('Standing policy states must use an independent training seed and exact current actor')
        with np.load(path,allow_pickle=False) as data:
            a=data['observations'].copy();c=data['environment_ids'].copy()
        stopped=np.abs(a[:,219:228]).max(-1)<1e-6
        a,c=a[stopped],c[stopped]
        if a.shape!=(len(a),273) or len(np.unique(c))<2 or not np.isfinite(a).all():
            raise ValueError('Expected finite independently held-out standing policy trajectories')
        with torch.inference_mode():
            b=torch.cat([reference(torch.from_numpy(chunk))[:,:16] for chunk in np.array_split(a,max(1,len(a)//2048))]).numpy()
        b[:,12:16]=0.
        domain=1 if metadata.get('backend')=='isaac' else 0
        c=c+10000*(len(extra_provenance)+1)
        x,y,ids=np.concatenate([x,a]),np.concatenate([y,b]),np.concatenate([ids,c])
        domains=np.r_[domains,np.full(len(a),domain)]
        extra_provenance.append(metadata|dict(label_rule='retain_current_standing_leg_actions_zero_wheel_reference',rows_used=len(a)))
    student = copy.deepcopy(reference)
    history = fit_static_controller(student, reference, x, y, ids, replay.numpy(),
                                    args.steps, args.device, args.seed, domain_ids=domains,
                                    static_wheel_weight=args.static_wheel_weight)
    metadata = dict(source_checkpoint=str(source), source_sha256=sha(source),
                    teacher_rollouts=rows, moving_replay=provenance,
                    collection_path=str(temporary.resolve()), collection_seed=args.seed,
                    teacher_training_only=True, physical_arm_constrained=False,
                    actor_uses_simulator_truth=False, runtime_override=False,
                    observer_and_arm_unchanged=True, normalizer_unchanged=True,
                    static_domains_equal_training_weight=True, additional_static_replay=extra_provenance,
                    student_state_collection_fraction=args.student_state_fraction,
                    static_wheel_fitting_weight=args.static_wheel_weight,
                    history=history, elapsed_s=time.monotonic()-start)
    checkpoint = save_candidate(source, student, args.output, metadata)
    print(json.dumps(dict(checkpoint=str(checkpoint), requires_independent_physical_audits=True)), flush=True)


if __name__ == '__main__':
    # The rehearsal loader lives beside the training actor, without Isaac imports.
    sys.path.insert(0, str(ROOT / 'scripts/rsl_rl'))
    main()

"""WF-ARM-TBOT Isaac Lab -> MuJoCo rollout, with no Isaac Sim dependency.

Accepts the project's RSL-RL checkpoint (including observation normalization)
or its exported TorchScript actor. GUI keys are documented in --help.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
import json
import math
from pathlib import Path
import threading
import time

import mujoco
import numpy as np
import torch
from torch import nn
import yaml

from build_model import MODEL_PATH, POLICY_DT, ROOT, build_model, drive_parameters, geometry, robot


class TrainingYamlLoader(yaml.SafeLoader):
    """Read Isaac Lab's tuple/slice tags without constructing Python objects."""


def policy_decimation(model):
    dt = float(model.opt.timestep)
    steps = round(POLICY_DT / dt)
    if steps < 1 or abs(steps * dt - POLICY_DT) > 1e-9:
        raise ValueError("MuJoCo physics timestep must divide the 20ms WF policy period")
    return steps


TrainingYamlLoader.add_constructor("tag:yaml.org,2002:python/tuple", lambda loader, node: loader.construct_sequence(node))
TrainingYamlLoader.add_constructor(
    "tag:yaml.org,2002:python/object/apply:builtins.slice", lambda loader, node: loader.construct_sequence(node),
)


def training_config(checkpoint=None,config=None):
    if config is None:
        path = Path(checkpoint).parent / "params/env.yaml"
        with path.open() as file:cfg = yaml.load(file, Loader=TrainingYamlLoader)
    else:cfg=config
    policy = cfg["observations"]["policy"]
    expected_terms = ["base_ang_vel", "projected_gravity", "joint_pos", "joint_vel", "actions",
                      "velocity_commands", "pose_commands", "gripper_commands", "tcp_state"]
    actual_terms = [key for key, value in policy.items() if isinstance(value, dict) and "func" in value]
    if actual_terms != expected_terms or policy["history_length"] != 3:
        raise ValueError("Checkpoint does not use the WF 273-dimensional observation/history contract")
    planned=bool(cfg.get('wf_arm_joint_goal_observation',False))
    solver=cfg.get('wf_arm_goal_solver','legacy_dls_v1')
    if solver not in ('legacy_dls_v1','bounded_dls_v2','bounded_dls_v3_directional') or solver!='legacy_dls_v1' and not planned:
        raise ValueError('Unsupported arm goal solver or observation version')
    for group in ['policy','critic']:
        term=cfg['observations'].get(group,{}).get('actions',{})
        if group=='critic' and not term:continue
        goal_history='arm_joint_goal_actions' in str(term.get('func',''))
        if goal_history!=planned:raise ValueError('Checkpoint planned joint-goal observation semantics differ from its version flag')
    if checkpoint is not None:
        agent_path=Path(checkpoint).parent/'params/agent.yaml'
        if agent_path.is_file():
            agent=yaml.safe_load(agent_path.read_text())
            if bool(agent.get('policy',{}).get('workspace_arm_joint_goal',False))!=planned:
                raise ValueError('Checkpoint actor and environment disagree on planned joint-goal observation semantics')
    for term, names in (("joint_pos", robot.POSITION_JOINTS), ("joint_vel", robot.ALL_JOINTS)):
        if policy[term]["params"]["asset_cfg"]["joint_names"] != names:
            raise ValueError(f"Checkpoint {term} joint order differs from the deployment contract")
    if policy["base_ang_vel"]["scale"] != 0.25 or policy["joint_vel"]["scale"] != 0.05:
        raise ValueError("Checkpoint observation scales differ from the deployment contract")
    import sys
    scripts=str(ROOT/'scripts')
    if scripts not in sys.path:sys.path.insert(0,scripts)
    from wf_physics import validate_saved_physics
    validate_saved_physics(cfg)
    actions = cfg["actions"]
    folded='FoldedArmAction' in str(actions['arm']['class_type'])
    if folded:
        kin=__import__('build_model').arm_kinematics.ArmKinematics(robot.URDF_PATH,robot.ARM_BASE_BODY,robot.END_EFFECTOR_BODY,robot.ARM_JOINTS,robot.TCP_OFFSET)
        mapping=actions['arm'].get('mapping','clipped_zero_v1')
        if mapping not in ['clipped_zero_v1','joint_limits_affine_v2']:raise ValueError('Unknown folded arm action mapping')
        affine=mapping=='joint_limits_affine_v2'
        expected_scale=[(b-a)/2 for a,b in kin.limits] if affine else kin.scales
        expected_offset=dict(zip(robot.ARM_JOINTS,[(a+b)/2 for a,b in kin.limits])) if affine else None
        if (actions['arm']['scale']!=dict(zip(robot.ARM_JOINTS,expected_scale)) or actions['arm']['max_velocity']!=.8
                or (affine and actions['arm'].get('offset')!=expected_offset)
                or (not affine and any(actions['arm'].get('offset',{}).values()))):
            raise ValueError('Folded arm action limits differ from deployment')
    if (actions["legs"]["scale"] != 0.25 or (not folded and actions["arm"]["scale"] != 0.5)
            or actions["gripper"]["max_opening"] != 0.1):
        raise ValueError("Checkpoint action scales differ from the deployment contract")
    for term, names in (("legs", robot.LEG_JOINTS), ("wheels", robot.WHEEL_JOINTS), ("arm", robot.ARM_JOINTS),
                        ("gripper", robot.GRIPPER_JOINTS)):
        if actions[term]["joint_names"] != names:
            raise ValueError(f"Checkpoint {term} action order differs from the deployment contract")
    signs = {name: 12 * sign for name, sign in zip(robot.WHEEL_JOINTS, robot.WHEEL_FORWARD_SIGNS)}
    if actions["wheels"]["scale"] != signs:
        raise ValueError("Checkpoint wheel action directions differ from the deployment contract")
    asset = cfg["scene"]["robot"]
    expected_defaults=dict(robot.DEFAULT_JOINT_POS)
    if folded:expected_defaults.update({n:0. for n in robot.ARM_JOINTS})
    if asset["init_state"]["joint_pos"] != expected_defaults:
        raise ValueError("Checkpoint default joint positions differ from the robot bundle")
    tcp = policy["tcp_state"]["params"]
    if (tcp["asset_cfg"]["body_names"] != robot.END_EFFECTOR_BODY
            or tcp["reference_cfg"]["body_names"] != robot.ARM_BASE_BODY
            or not np.allclose(tcp["offset"], robot.TCP_OFFSET)
            or tcp["world_height"] != cfg["commands"]["ee_pose"]["world_height"]):
        raise ValueError("Checkpoint TCP calibration or coordinate frame differs from deployment")
    for group, name in (("legs", robot.LEG_JOINTS[0]), ("calves", robot.LEG_JOINTS[2]),
                        ("wheels", robot.WHEEL_JOINTS[0]), ("arm", robot.ARM_JOINTS[0]),
                        ("gripper", robot.GRIPPER_JOINTS[0])):
        drive = asset["actuators"][group]
        if (drive["stiffness"], drive["damping"], drive["effort_limit_sim"]) != drive_parameters(name):
            raise ValueError(f"Checkpoint {group} actuator gains/effort limits differ from deployment")
    return cfg


class CheckpointActor(nn.Module):
    """RSL-RL feedforward actor with frozen empirical normalization."""

    def __init__(self, checkpoint,allow_privileged=False):
        super().__init__()
        checkpoint = Path(checkpoint)
        with (checkpoint.parent / "params/agent.yaml").open() as file:
            cfg = yaml.safe_load(file)
        policy_cfg = cfg.get("policy", {})
        if policy_cfg.get("class_name") not in ("ActorCritic", "WFActorCritic") or policy_cfg.get("state_dependent_std", False):
            raise ValueError("Only feedforward ActorCritic checkpoints with fixed action variance are supported")
        if cfg.get("clip_actions") != 1.0:
            raise ValueError("Expected training action clipping at [-1, 1]")
        activations = {"elu": nn.ELU, "relu": nn.ReLU, "tanh": nn.Tanh, "selu": nn.SELU,
                       "leakyrelu": nn.LeakyReLU, "sigmoid": nn.Sigmoid}
        activation = activations[policy_cfg["activation"]]
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)["model_state_dict"]
        input_dim=state['actor_obs_normalizer._mean'].shape[-1]
        if input_dim!=273 and not allow_privileged:
            raise ValueError('Privileged teacher checkpoint requires student distillation before deployment')
        if input_dim not in [273,395]:raise ValueError('Unsupported WF actor observation dimension')
        dims = [input_dim, *policy_cfg["actor_hidden_dims"], 23]
        layers = []
        for index, (inputs, outputs) in enumerate(zip(dims, dims[1:])):
            layers.append(nn.Linear(inputs, outputs))
            if index < len(dims) - 2:
                layers.append(activation())
        if policy_cfg["class_name"] == "WFActorCritic":
            layers.append(nn.Tanh())
        self.actor = nn.Sequential(*layers)
        if policy_cfg.get('workspace_split',False):
            import sys
            sys.path.insert(0,str(ROOT/'scripts/rsl_rl'))
            from wf_actor import WorkspaceActor,ResidualWorkspaceActor,FeedbackWorkspaceActor,JointGoalWorkspaceActor
            actor_type=JointGoalWorkspaceActor if policy_cfg.get('workspace_arm_joint_goal',False) else FeedbackWorkspaceActor if policy_cfg.get('workspace_arm_feedback',False) else ResidualWorkspaceActor if policy_cfg.get('workspace_arm_residual',False) else WorkspaceActor
            self.actor=actor_type(self.actor,full_tcp=policy_cfg.get('workspace_full_tcp',False),
                body_velocity=policy_cfg.get('workspace_body_velocity',False))
            if policy_cfg.get('workspace_body_velocity',False):
                scale=float(policy_cfg.get('workspace_velocity_feature_scale',1.))
                if not 0.<scale<=100.:raise ValueError('Invalid checkpoint velocity feature scale')
                self.actor.base.velocity_feature_scale=scale
            if policy_cfg.get('workspace_wheel_precision',False):
                if not policy_cfg.get('workspace_body_velocity',False):
                    raise ValueError('Wheel precision head requires the velocity body architecture')
                self.actor.base.enable_wheel_precision()
        self.actor.load_state_dict({key.removeprefix("actor."): value for key, value in state.items()
                                    if key.startswith("actor.")}, strict=True)
        if policy_cfg.get('workspace_gripper_independent',False):
            from wf_velocity_estimator import lock_gripper_independence
            if not policy_cfg.get('workspace_body_velocity',False):raise ValueError('Gripper independence requires velocity body')
            lock_gripper_independence(self.actor.base,validate=True)
        if policy_cfg.get('workspace_base_proprioception_only',False):
            from wf_velocity_estimator import lock_base_proprioception
            if not policy_cfg.get('workspace_body_velocity',False):raise ValueError('Base proprioception constraint requires velocity body')
            lock_base_proprioception(self.actor.base,validate=True)
        if not policy_cfg.get("actor_obs_normalization"):
            raise ValueError("Expected WF checkpoint with actor observation normalization")
        self.register_buffer("mean", state["actor_obs_normalizer._mean"])
        self.register_buffer("std", state["actor_obs_normalizer._std"])
        if self.mean.shape != (1,input_dim) or self.std.shape != (1,input_dim):
            raise ValueError('Actor observation normalizer shape differs from its network input')
        self.eval()

    def forward(self, observation):
        return self.actor((observation - self.mean) / (self.std + 0.01))


class TermHistory:
    """Isaac Lab flattens each term's oldest-to-newest history separately."""

    def __init__(self):
        self.buffers = None

    def append(self, terms):
        if self.buffers is None:
            # CircularBuffer fills every history slot with the first sample.
            self.buffers = [np.repeat(np.asarray(term)[None, :], 3, axis=0) for term in terms]
        else:
            for buf, term in zip(self.buffers, terms):
                buf[:-1] = buf[1:]
                buf[-1] = term
        return np.concatenate([buf.reshape(-1) for buf in self.buffers]).astype(np.float32)


class RobotIO:
    def __init__(self, model, mode="flat", training_cfg=None):
        self.model = model
        self.mode = mode
        self.joint_ids = np.array([model.joint(name).id for name in robot.ALL_JOINTS])
        self.qadr = model.jnt_qposadr[self.joint_ids]
        self.vadr = model.jnt_dofadr[self.joint_ids]
        self.actuator_ids = np.array([model.actuator(name).id for name in robot.ALL_JOINTS])
        self.position_indices = np.array([robot.ALL_JOINTS.index(name) for name in robot.POSITION_JOINTS])
        self.defaults = np.array([robot.DEFAULT_JOINT_POS[name] for name in robot.ALL_JOINTS])
        self.training_cfg=training_cfg
        self.folded=training_cfg is not None and 'FoldedArmAction' in str(training_cfg['actions']['arm']['class_type'])
        self.action_contract='legacy_residual'
        if self.folded:
            self.defaults=np.array([training_cfg['scene']['robot']['init_state']['joint_pos'][n] for n in robot.ALL_JOINTS])
            self.arm_scale=np.array([training_cfg['actions']['arm']['scale'][n] for n in robot.ARM_JOINTS])
            self.arm_targets=np.zeros(6)
            affine=training_cfg['actions']['arm'].get('mapping','clipped_zero_v1')=='joint_limits_affine_v2'
            self.arm_offset=np.array([training_cfg['actions']['arm'].get('offset',{}).get(n,0.) for n in robot.ARM_JOINTS])
            self.arm_home_action=-self.arm_offset/self.arm_scale
            self.arm_limits=model.jnt_range[self.joint_ids[16:22]].copy()
            operating=training_cfg['actions']['arm'].get('operating_limits',{})
            if operating:
                bounds=np.array([operating[n] for n in robot.ARM_JOINTS])
                self.arm_limits[:,0]=np.maximum(self.arm_limits[:,0],bounds[:,0])
                self.arm_limits[:,1]=np.minimum(self.arm_limits[:,1],bounds[:,1])
                if not np.all((self.arm_limits[:,0]<=0.) & (self.arm_limits[:,1]>=0.)):
                    raise ValueError('Operating limits must include the folded home pose')
            self.action_contract='folded_workspace_v2' if affine else 'folded_workspace_v1'
        self.base_id = model.body(robot.BASE_BODY).id
        self.reference_id = model.body(robot.ARM_BASE_BODY).id
        self.ee_id = model.body(robot.END_EFFECTOR_BODY).id
        self.history = TermHistory()
        self.previous_action = np.zeros(23)
        self.use_arm_joint_goal=bool(training_cfg and training_cfg.get('wf_arm_joint_goal_observation',False))
        self.arm_goal_solver=training_cfg.get('wf_arm_goal_solver','legacy_dls_v1') if training_cfg else 'legacy_dls_v1'
        self.robust_arm_ik=self.arm_goal_solver in ('bounded_dls_v2','bounded_dls_v3_directional')
        self.arm_reference=np.zeros(6)
        if self.use_arm_joint_goal:
            self.arm_reference_work=mujoco.MjData(model)
            self.arm_reference_site=model.site('tcp').id
            if self.robust_arm_ik:
                from build_model import arm_kinematics
                self.arm_reference_kin=arm_kinematics.ArmKinematics(robot.URDF_PATH,robot.ARM_BASE_BODY,
                    robot.END_EFFECTOR_BODY,robot.ARM_JOINTS,robot.TCP_OFFSET)

    def reset(self, data):
        mujoco.mj_resetData(self.model, data)
        data.qpos[self.qadr] = self.defaults
        self.previous_action[:] = 0
        self.arm_reference[:]=0.
        if self.folded:self.arm_targets[:]=0
        self.history = TermHistory()
        initial=self.previous_action.copy()
        if self.folded:initial[16:22]=self.arm_home_action
        self.apply_action(data,initial)
        self.previous_action[:]=0
        mujoco.mj_forward(self.model, data)

    def tcp_pose(self, data):
        # Use link frames, not inertial/COM frames, for the calibrated TCP.
        return geometry.tcp_pose_relative(
            torch.tensor(data.xpos[self.ee_id]), torch.tensor(data.xquat[self.ee_id]),
            torch.tensor(data.xpos[self.reference_id]), torch.tensor(data.xquat[self.reference_id]),
            torch.tensor(robot.TCP_OFFSET, dtype=torch.float64), world_height=self.mode == "wbc",
        ).numpy()

    def terms(self, data, command, planned_reference=None):
        rotation = data.xmat[self.base_id].reshape(3, 3)
        # MuJoCo freejoint angular velocities are in the local body frame.
        omega = data.qvel[3:6]
        q = data.qpos[self.qadr] - self.defaults
        previous=self.previous_action.copy()
        if self.use_arm_joint_goal:
            if planned_reference is None:self.arm_reference=self.resolve_arm_reference(data,command)
            else:
                reference=np.asarray(planned_reference,dtype=float)
                if reference.shape!=(6,) or not np.isfinite(reference).all():raise ValueError('Expected a finite six-joint planned reference')
                self.arm_reference=np.clip(reference,self.arm_limits[:,0],self.arm_limits[:,1])
            previous[16:22]=np.clip((self.arm_reference-self.arm_offset)/self.arm_scale,-1.,1.)
        return [omega * 0.25, rotation.T @ np.array([0., 0., -1.]), q[self.position_indices],
                data.qvel[self.vadr] * 0.05, previous, command[:3], command[3:10],
                command[10:11], self.tcp_pose(data)]

    def resolve_arm_reference(self,data,command):
        """Plan a bounded joint reference; do not write actuator controls."""
        from workspace_control import quat_product
        pose=command[3:10].copy();matrix=data.xmat[self.reference_id].reshape(3,3)
        if self.mode=='wbc':pose[2]=(pose[2]-data.xpos[self.reference_id,2]-np.dot(pose[:2],matrix[2,:2]))/max(matrix[2,2],.5)
        world=data.xpos[self.reference_id]+matrix@pose[:3]
        orientation=quat_product(data.xquat[self.reference_id],pose[3:])
        work=self.arm_reference_work;work.qpos[:]=data.qpos;work.qvel[:]=0.
        q=np.clip(self.arm_reference,self.arm_limits[:,0],self.arm_limits[:,1]).copy()
        self.arm_goal_local_pose=pose.copy()
        self.arm_goal_seed=q.copy()
        jp=np.zeros((3,self.model.nv));jr=jp.copy()
        for _ in range(4):
            work.qpos[self.qadr[16:22]]=q;mujoco.mj_forward(self.model,work)
            actual=np.zeros(4);mujoco.mju_mat2Quat(actual,work.site_xmat[self.arm_reference_site])
            delta=quat_product(orientation,actual*np.array([1.,-1.,-1.,-1.]))
            if delta[0]<0:delta=-delta
            length=np.linalg.norm(delta[1:]);rotation=delta[1:]*(2*np.arctan2(length,delta[0])/max(length,1e-12))
            linear=world-work.site_xpos[self.arm_reference_site]
            if np.linalg.norm(linear)<.001 and np.linalg.norm(rotation)<.01:break
            mujoco.mj_jacSite(self.model,work,jp,jr,self.arm_reference_site)
            jac=np.r_[jp[:,self.vadr[16:22]],.2*jr[:,self.vadr[16:22]]]
            step=np.linalg.solve(jac.T@jac+.0004*np.eye(6),jac.T@np.r_[linear,.2*rotation])
            q=np.clip(q+np.clip(step,-.12,.12),self.arm_limits[:,0],self.arm_limits[:,1])
        if self.robust_arm_ik:
            with torch.no_grad():
                target=torch.tensor(pose[None]);initial=torch.tensor(q[None])
                actual=self.arm_reference_kin.forward(initial)
                pe=(actual[:,:3]-target[:,:3]).norm(dim=-1)
                oe=2*torch.acos((actual[:,3:]*target[:,3:]).sum(-1).abs().clamp(max=1))
                refined,pe,oe=self.arm_reference_kin.refine_failed(target,initial,pe,oe,limits=self.arm_limits,
                    preserve_direction=self.arm_goal_solver=='bounded_dls_v3_directional')
                self.arm_goal_position_residual=float(pe.item())
                self.arm_goal_orientation_residual=float(oe.item())
                q=refined[0].numpy()
        return q

    def observe(self, data, command, planned_reference=None):
        return self.history.append(self.terms(data, command,planned_reference))

    def apply_action(self, data, action, hold_arm_home=False):
        action = np.asarray(action)
        if action.shape != (23,) or not np.isfinite(action).all():
            raise ValueError("Policy must produce 23 finite actions")
        action = np.clip(action, -1, 1)
        if self.folded and hold_arm_home and not self.use_arm_joint_goal:
            action=action.copy();action[16:22]=self.arm_home_action
        targets = self.defaults.copy()
        targets[:12] += 0.25 * action[:12]
        targets[12:16] = 12 * np.asarray(robot.WHEEL_FORWARD_SIGNS) * action[12:16]
        targets[16:22] += 0.5 * action[16:22]
        if self.folded:
            limits=self.arm_limits
            desired=np.clip(action[16:22]*self.arm_scale+self.arm_offset,limits[:,0],limits[:,1])
            self.arm_targets+=np.clip(desired-self.arm_targets,-.8*POLICY_DT,.8*POLICY_DT)
            targets[16:22]=self.arm_targets
        targets[22:] = 0.025 * (action[22] + 1) * np.array([1, -1])
        data.ctrl[self.actuator_ids] = targets
        self.previous_action = action.copy()


class Commands:
    def __init__(self, io, data, velocity, tcp_position, opening, seed, velocity_limits=(0.6, 0.6)):
        self.default = np.concatenate([velocity, io.tcp_pose(data), [opening]])
        if tcp_position is not None:
            self.default[3:6] = tcp_position
        self.value = self.default.copy()
        self.lock = threading.Lock()
        self.reset_requested = False
        self.rng = np.random.default_rng(seed)
        self.mode = io.mode
        self.next_sample = 0.0
        self.velocity_limits = tuple(velocity_limits)
        ranges=(getattr(io,'training_cfg',None) or {}).get('commands',{}).get('base_velocity',{}).get('ranges',{})
        self.lateral_limit=max(abs(v) for v in ranges.get('lin_vel_y',(0.,0.)))
        self.io,self.data=io,data
        self.workspace=None
        self.arm_home=False
        self.arm_focus=False;self.ready_requested=False;self.cancel_transition=False
        self.control_status='Cartesian policy control';self.rejected_goals=0
        self.trusted_workspace_path=False
        self.position_bounds=(np.array([.36,-.15,1.1 if self.mode=='wbc' else .57]),
                              np.array([.49,.02,1.3 if self.mode=='wbc' else .73]))
        if io.folded:
            from workspace_control import WorkspaceControl
            self.workspace=WorkspaceControl(io,data,self.rng)
            self.position_bounds=self.workspace.bounds(data)
            self.arm_home=tcp_position is None
            self._accepted_pose=self.workspace.home_pose(data)

    def sample(self, sim_time):
        if self.workspace:
            pose,new=self.workspace.sample(sim_time,self.data)
            with self.lock:
                self.trusted_workspace_path=True;self.arm_home=sim_time<=1.
                if new:
                    self.value[:3]=[self.rng.uniform(-self.velocity_limits[0],self.velocity_limits[0]),self.rng.uniform(-self.lateral_limit,self.lateral_limit),
                                    self.rng.uniform(-self.velocity_limits[1],self.velocity_limits[1])]
                    if self.rng.random()<.15:self.value[:3]=0
                    self.value[10]=self.rng.uniform(0,.08)
                self.value[3:10]=pose
            return
        if sim_time < self.next_sample:
            return
        self.next_sample = sim_time + self.rng.uniform(6, 10)
        linear_limit, yaw_limit = self.velocity_limits
        velocity = np.array([self.rng.uniform(-linear_limit, linear_limit), self.rng.uniform(-self.lateral_limit,self.lateral_limit), self.rng.uniform(-yaw_limit, yaw_limit)])
        if self.rng.random() < 0.15:
            velocity[:] = 0
        z_range = (1.1, 1.3) if self.mode == "wbc" else (0.57, 0.73)
        pos = self.rng.uniform([0.36, -0.15, z_range[0]], [0.49, 0.02, z_range[1]])
        r, p, y = self.rng.uniform(-0.1, 0.1, 3) / 2
        delta = torch.tensor([math.cos(r)*math.cos(p)*math.cos(y) + math.sin(r)*math.sin(p)*math.sin(y),
                              math.sin(r)*math.cos(p)*math.cos(y) - math.cos(r)*math.sin(p)*math.sin(y),
                              math.cos(r)*math.sin(p)*math.cos(y) + math.sin(r)*math.cos(p)*math.sin(y),
                              math.cos(r)*math.cos(p)*math.sin(y) - math.sin(r)*math.sin(p)*math.cos(y)])
        quat = geometry.quat_multiply(torch.tensor(robot.DEFAULT_TCP_QUAT), delta).numpy()
        with self.lock:
            self.value[:] = np.concatenate([velocity, pos, quat, [self.rng.uniform(0, 0.08)]])

    def snapshot(self):
        with self.lock:
            if self.workspace:
                if self.cancel_transition:
                    self.workspace.transition=None;self.cancel_transition=False
                if self.ready_requested:
                    self.ready_requested=False
                    if self.workspace.begin_ready(self.data):
                        self.arm_home=False;self.control_status='Moving to Cartesian working pose'
                    else:self.control_status=self.workspace.last_rejection_reason
                if self.workspace.transition is not None:
                    self.value[3:10]=self.workspace.transition_pose(self.data)
                    self._accepted_pose=self.value[3:10].copy();self.trusted_workspace_path=self.workspace.transition is not None
                    if self.workspace.transition is None:self.control_status='Working-pose goal ready: Cartesian 6-DOF control'
                self.position_bounds=self.workspace.bounds(self.data)
                if self.arm_home:
                    self.value[3:10]=self.workspace.home_pose(self.data)
                    self._accepted_pose=self.value[3:10].copy()
                elif not self.trusted_workspace_path and not np.array_equal(self.value[3:10],self._accepted_pose):
                    if self.workspace.project(self.data,self.value[3:10]):
                        self._accepted_pose=self.value[3:10].copy();self.control_status='Cartesian goal accepted'
                    else:
                        self.value[3:10]=self._accepted_pose;self.rejected_goals+=1
                        self.control_status=self.workspace.last_rejection_reason
                if self.io.use_arm_joint_goal:self.io.arm_reference=np.zeros(6) if self.arm_home else self.workspace.seed.copy()
            return self.value.copy()

    def overlay_text(self):
        from gamepad import relative_rpy
        pose=self.io.tcp_pose(self.data)
        with self.lock:goal=self.value.copy()
        current_rpy=np.rad2deg(relative_rpy(np.array([1.,0.,0.,0.]),pose[3:]))
        goal_rpy=np.rad2deg(relative_rpy(np.array([1.,0.,0.,0.]),goal[6:10]))
        label='Layout\nXYZ frame\nTCP XYZ\nTarget XYZ\nRPY deg\nTarget RPY\nArm joints deg\nGoal status'
        number=lambda value:' '.join(f'{v:+.2f}' for v in value)
        values='\n'.join(['ARM 6-DOF; base stopped' if self.arm_focus else 'Base + Cartesian arm',
            'arm-base XY / world Z' if self.mode=='wbc' else 'arm-base XYZ',number(pose[:3]),number(goal[3:6]),
            number(current_rpy),number(goal_rpy),number(np.rad2deg(self.data.qpos[self.io.qadr[16:22]])),self.control_status])
        return label,values

    def on_reset(self):
        if self.workspace:
            self.arm_home=True;self.trusted_workspace_path=False
            self.workspace.start=None;self.workspace.next_sample=0.;self.workspace.seed[:]=0
            self.workspace.old[:]=0;self.workspace.next[:]=0
            self.workspace.anchor=float(self.data.xpos[self.io.reference_id,2])
            self._accepted_pose=self.workspace.home_pose(self.data)
            self.workspace.transition=None
        self.ready_requested=False;self.cancel_transition=False

    def key(self, code):
        with self.lock:
            key = chr(code).upper() if 32 <= code < 127 else ""
            if key in ("W", "S"):
                limit = self.velocity_limits[0]
                self.value[0] = np.clip(self.value[0] + (0.1 if key == "W" else -0.1), -limit, limit)
            elif key in ('A','D'):
                self.value[1]=np.clip(self.value[1]+(.05 if key=='A' else -.05),-self.lateral_limit,self.lateral_limit)
            elif key in ("Q", "E"):
                limit = self.velocity_limits[1]
                self.value[2] = np.clip(self.value[2] + (0.1 if key == "Q" else -0.1), -limit, limit)
            elif key in "IKJLUO" and key:
                index, sign = {"I": (3, 1), "K": (3, -1), "J": (4, 1), "L": (4, -1),
                               "U": (5, 1), "O": (5, -1)}[key]
                bounds=list(zip(*self.position_bounds))
                self.value[index] = np.clip(self.value[index] + sign * 0.01, *bounds[index - 3])
                self.arm_home=False
                self.cancel_transition=True;self.trusted_workspace_path=False
            elif key in ("[", "]"):
                self.value[10] = np.clip(self.value[10] + (0.01 if key == "]" else -0.01), 0, 0.08)
            elif key in '123456' and key:
                from gamepad import multiply_quaternions
                axis=(int(key)-1)//2;angle=np.deg2rad(1.)*(1 if int(key)%2 else -1)
                delta=np.r_[np.cos(angle/2),np.eye(3)[axis]*np.sin(angle/2)]
                self.value[6:10]=multiply_quaternions(delta,self.value[6:10]);self.arm_home=False
                self.cancel_transition=True;self.trusted_workspace_path=False
            elif key=='T':self.ready_requested=True
            elif key == " ":
                self.value[:3] = 0
                self.cancel_transition=True
            elif key == "R":
                self.value[:] = self.default
                self.arm_home=self.workspace is not None
                self.cancel_transition=True
            elif code == 259:  # GLFW_KEY_BACKSPACE
                self.reset_requested = True


def find_checkpoint(mode):
    approval = ROOT / "logs/wf_training_sequence" / f"approved_{mode}.json"
    if approval.is_file():
        approved = json.loads(approval.read_text())
        checkpoint = Path(approved["checkpoint"])
        if approved.get("status") == "revoked":
            raise ValueError(f"Invalid approved checkpoint manifest (revoked: {approved.get('revocation_reason', 'failed acceptance')}): {approval}")
        if approved["mode"] != mode or not checkpoint.is_file():
            raise ValueError(f"Invalid approved checkpoint manifest: {approval}")
        return checkpoint
    runs = ROOT / "logs/rsl_rl" / f"wf_arm_tbot_{mode}"
    files = list(runs.glob("*/model_*.pt"))
    if not files:
        raise FileNotFoundError(f"No checkpoints found in {runs}; pass --checkpoint or --policy")
    # Prefer the most recently modified run, then the largest iteration.
    run = max({p.parent for p in files}, key=lambda path: max(p.stat().st_mtime for p in path.glob("model_*.pt")))
    return max(run.glob("model_*.pt"), key=lambda path: int(path.stem.split("_")[-1]))


def parser():
    p = argparse.ArgumentParser(description=__doc__, epilog=(
        "Viewer keys: W/S forward/back, A/D lateral (trained policies), Q/E turn, SPACE stop; I/K TCP X, J/L TCP Y, U/O TCP Z; 1/2 Roll, 3/4 Pitch, 5/6 Yaw; T working pose; "
        "[/] gripper; R restore commands; BACKSPACE reset robot. Click the viewer first."))
    p.add_argument("config", nargs="?", default=str(Path(__file__).with_name("config.yaml")))
    group = p.add_mutually_exclusive_group()
    group.add_argument("--checkpoint", type=Path, help="RSL-RL model_N.pt, with adjacent params/{agent,env}.yaml")
    group.add_argument("--policy", type=Path, help="Exported TorchScript policy INCLUDING observation normalization")
    p.add_argument("--mode", choices=("flat", "wbc"), default=None)
    p.add_argument("--headless", action="store_true")
    p.add_argument("--duration", type=float)
    p.add_argument("--velocity", type=float, nargs=3, metavar=("VX", "VY", "YAW"))
    p.add_argument("--tcp-position", type=float, nargs=3)
    p.add_argument("--gripper-opening", type=float)
    control = p.add_mutually_exclusive_group()
    control.add_argument("--random-commands", action="store_true", help="Resample commands within training ranges every 6-10 s")
    control.add_argument("--gamepad", action="store_true", help="Linux Xbox-compatible gamepad; hold LB to enable")
    p.add_argument("--gamepad-device", type=Path, help="Optional evdev path; otherwise automatically find a gamepad")
    p.add_argument("--gamepad-deadzone", type=float, default=0.12)
    p.add_argument("--seed", type=int)
    p.add_argument("--report", type=Path, help="Write rollout metrics as JSON")
    p.add_argument('--terrain-heightfield',type=Path,help='Shared mild terrain exported from Isaac evaluation')
    p.add_argument("--export-policy", type=Path, help="Also save the checkpoint actor as normalized TorchScript")
    return p


@contextmanager
def managed_passive_viewer(model, data, key_callback):
    from mujoco import viewer as mujoco_viewer

    existing_threads = set(threading.enumerate())
    handle = mujoco_viewer.launch_passive(model, data, key_callback=key_callback)
    render_threads = [thread for thread in threading.enumerate() if thread not in existing_threads
                      and "_launch_internal" in thread.name]
    try:
        yield handle
    finally:
        # close() requests exit without joining MuJoCo's daemon render thread.
        # Keep model/data and Python alive through GL cleanup, also on Ctrl-C.
        handle.close()
        for thread in render_threads:
            thread.join(timeout=5)
            if thread.is_alive():
                raise RuntimeError("MuJoCo viewer did not finish closing within 5 seconds")


def main():
    args = parser().parse_args()
    if args.gamepad_device and not args.gamepad:
        parser().error("--gamepad-device requires --gamepad")
    with Path(args.config).open() as file:
        cfg = yaml.safe_load(file)
    mode = args.mode or cfg["mode"]
    velocity_limits = tuple(cfg.get("velocity_limits", (0.6, 0.6)))
    checkpoint = args.checkpoint
    env_cfg=None
    if args.policy is None:
        checkpoint = checkpoint or find_checkpoint(mode)
        env_cfg = training_config(checkpoint)
        ranges = env_cfg["commands"]["base_velocity"]["ranges"]
        velocity_limits = (max(abs(v) for v in ranges["lin_vel_x"]), max(abs(v) for v in ranges["ang_vel_z"]))
        checkpoint_mode = "wbc" if env_cfg["commands"]["ee_pose"]["world_height"] else "flat"
        if args.mode is not None and mode != checkpoint_mode:
            raise ValueError(f"Checkpoint is {checkpoint_mode}; --mode {mode} would use the wrong TCP frame")
        mode = checkpoint_mode
    elif args.export_policy:
        raise ValueError("--export-policy requires a checkpoint")
    elif args.policy.with_suffix(args.policy.suffix+'.contract.json').is_file():
        env_cfg=training_config(config=json.loads(args.policy.with_suffix(args.policy.suffix+'.contract.json').read_text()))
        ranges=env_cfg['commands']['base_velocity']['ranges']
        velocity_limits=(max(abs(v) for v in ranges['lin_vel_x']),max(abs(v) for v in ranges['ang_vel_z']))
        checkpoint_mode='wbc' if env_cfg['commands']['ee_pose']['world_height'] else 'flat'
        if args.mode is not None and mode!=checkpoint_mode:raise ValueError('TorchScript contract and TCP frame differ')
        mode=checkpoint_mode
    torch.set_num_threads(1)
    policy = torch.jit.load(str(args.policy), map_location="cpu").eval() if args.policy else CheckpointActor(checkpoint)
    with torch.inference_mode():
        test_output = policy(torch.zeros(1, 273))
    if test_output.shape != (1, 23) or not torch.isfinite(test_output).all():
        raise ValueError("Policy must map 273 observations to 23 finite actions")
    if args.export_policy:
        args.export_policy.parent.mkdir(parents=True, exist_ok=True)
        torch.jit.script(policy).save(str(args.export_policy))
        args.export_policy.with_suffix(args.export_policy.suffix+'.contract.json').write_text(json.dumps(env_cfg,indent=2)+'\n')
    duration = cfg["duration"] if args.duration is None else args.duration
    velocity = cfg["velocity"] if args.velocity is None else args.velocity
    opening = cfg["gripper_opening"] if args.gripper_opening is None else args.gripper_opening
    ranges=(env_cfg or {}).get('commands',{}).get('base_velocity',{}).get('ranges',{})
    lateral_limit=max(abs(v) for v in ranges.get('lin_vel_y',(0.,0.)))
    seed = cfg["seed"] if args.seed is None else args.seed
    tcp_position = cfg["tcp_position"] if args.tcp_position is None else args.tcp_position
    if (len(velocity_limits) != 2 or not np.isfinite(velocity_limits).all()
            or not 0 < velocity_limits[0] <= 1.0 or not 0 < velocity_limits[1] <= 0.6):
        raise ValueError("Deployment limits require vx in (0, 1.0] m/s and yaw in (0, 0.6] rad/s")
    if (not np.isfinite(duration) or duration <= 0 or not np.isfinite(velocity).all() or abs(velocity[1])>lateral_limit
            or abs(velocity[0]) > velocity_limits[0] or abs(velocity[2]) > velocity_limits[1] or not 0 <= opening <= 0.08):
        raise ValueError(f"Use duration > 0, |vx| <= {velocity_limits[0]}, |vy| <= {lateral_limit}, |yaw| <= {velocity_limits[1]}, opening in [0, 0.08]")
    if tcp_position is not None:
        lower, upper = [0.36, -0.15, 1.1 if mode == "wbc" else 0.57], [0.49, 0.02, 1.3 if mode == "wbc" else 0.73]
        if env_cfg is not None and 'FoldedArmAction' in str(env_cfg['actions']['arm']['class_type']):
            ranges=env_cfg['commands']['ee_pose']['ranges']
            lower=[ranges['pos_'+axis][0] for axis in 'xyz'];upper=[ranges['pos_'+axis][1] for axis in 'xyz']
        if not np.isfinite(tcp_position).all() or np.any(np.asarray(tcp_position) < lower) or np.any(np.asarray(tcp_position) > upper):
            raise ValueError(f"TCP target must be within the training range {lower} to {upper}")
    scene=MODEL_PATH if args.terrain_heightfield is None else MODEL_PATH.with_name('shared_mild_scene.xml')
    build_model(scene,args.terrain_heightfield)
    model = mujoco.MjModel.from_xml_path(str(scene))
    control_steps = policy_decimation(model)
    data = mujoco.MjData(model)
    io = RobotIO(model, mode, env_cfg)
    io.reset(data)
    commands = Commands(io, data, velocity, tcp_position, opening, seed, velocity_limits=velocity_limits)
    if io.folded and tcp_position is not None and not commands.workspace.project(data,commands.value[3:10]):
        raise ValueError('TCP target is unreachable or collides within the trained workspace')
    gamepad = None
    gamepad_description = None
    if args.gamepad:
        from gamepad import GamepadCommands, GamepadDevice, GamepadDisconnected

        gamepad = GamepadDevice(args.gamepad_device, args.gamepad_deadzone)
        gamepad_mapping = GamepadCommands(commands)
        gamepad_description = gamepad.description
        print(f"[INFO] Gamepad: {gamepad_description}", flush=True)
        print("Hold LB: left stick drives/turns; LB+X: left stick drives/strafe (trained policies); right stick moves TCP XY; D-pad up/down moves Z; "
              "LT/RT closes/opens gripper. LB+RB: right stick adjusts roll/pitch, D-pad left/right yaw. "
              "Y toggles ARM 6-DOF layout: left stick XY, right stick Roll/Pitch, D-pad Z/Yaw; RB fine. "
              "LB+R3 sets a reachable working-pose goal; A homes, B stops, START resets. Release LB to stop.", flush=True)
    print(f"[INFO] {mode.upper()} policy: {args.policy or checkpoint}", flush=True)
    print(f"[INFO] Checkpoint command limits: vx +/-{velocity_limits[0]} m/s, vy +/-{lateral_limit} m/s, yaw +/-{velocity_limits[1]} rad/s", flush=True)
    print(f"[INFO] {model.nbody - 1} links, {model.njnt - 1} movable joints, 273 observations, 23 actions; "
          f"{1/model.opt.timestep:g} Hz physics / {1/POLICY_DT:g} Hz policy", flush=True)
    if not args.headless:
        print("Gamepad mode: BACKSPACE resets the robot; task commands come from the gamepad."
              if gamepad else parser().epilog, flush=True)
        # Gamepad mode owns task commands; allow only the keyboard robot reset.
        key_callback = (lambda code: commands.key(code) if code == 259 else None) if gamepad else commands.key
        context = managed_passive_viewer(model, data, key_callback)
    else:
        context = nullcontext(None)
    samples = []
    failed = None
    reset_count = 0
    steps = int(math.ceil(duration / model.opt.timestep))
    simulated_steps = 0
    start = time.perf_counter()
    with context as viewer, (gamepad or nullcontext()), torch.inference_mode():
        if viewer:
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            viewer.cam.trackbodyid = io.base_id
            viewer.cam.distance, viewer.cam.elevation, viewer.cam.azimuth = 3.0, -20, 135
            viewer.opt.geomgroup[3] = 0
        pacing_start = time.perf_counter()
        for step in range(steps):
            if viewer and not viewer.is_running():
                break
            if commands.reset_requested:
                io.reset(data)
                commands.on_reset()
                commands.reset_requested = False
                reset_count += 1
            if step % control_steps == 0:
                # mj_step integrates qpos after computing link transforms.
                # Refresh transforms so TCP and joint observations share a timestamp.
                mujoco.mj_forward(model, data)
                if args.random_commands:
                    commands.sample(step * model.opt.timestep)
                if gamepad:
                    try:
                        gamepad_mapping.update(gamepad.poll(), POLICY_DT)
                    except GamepadDisconnected as error:
                        with commands.lock:
                            commands.value[:3] = 0
                        failed = str(error)
                        break
                command = commands.snapshot()
                observation = io.observe(data, command)
                output = policy(torch.from_numpy(observation).unsqueeze(0)).squeeze(0).numpy()
                io.apply_action(data, output, hold_arm_home=commands.arm_home)
                rotation = data.xmat[io.base_id].reshape(3, 3)
                linear = rotation.T @ data.qvel[:3]
                pose = io.tcp_pose(data)
                orientation_error = 2 * np.arccos(np.clip(abs(np.dot(pose[3:], command[6:10])), 0, 1))
                samples.append([step * model.opt.timestep, data.xpos[io.base_id, 2],
                                np.linalg.norm(linear[:2] - command[:2]), abs(data.qvel[5] - command[2]),
                                np.linalg.norm(pose[:3] - command[3:6]), orientation_error,
                                abs((data.qpos[io.qadr[22]] - data.qpos[io.qadr[23]]) - command[10])])
            mujoco.mj_step(model, data)
            simulated_steps += 1
            if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
                failed = "non-finite physics state"
                break
            tilt = math.acos(np.clip(data.xmat[io.base_id].reshape(3, 3)[2, 2], -1, 1))
            if tilt > 0.9 or data.xpos[io.base_id, 2] < 0.2:
                failed = f"robot fell at t={step * model.opt.timestep:.3f}s (tilt={tilt:.3f}rad)"
                break
            if viewer:
                if step % max(1,round(.1/model.opt.timestep))==0 and hasattr(viewer,'set_texts'):
                    labels,values=commands.overlay_text()
                    viewer.set_texts([(mujoco.mjtFontScale.mjFONTSCALE_100,mujoco.mjtGridPos.mjGRID_TOPLEFT,labels,values),
                        (mujoco.mjtFontScale.mjFONTSCALE_100,mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                         'LB enable | Y layout | R3 working pose | A home\nARM: left XY | right Roll/Pitch | D-pad Z/Yaw | RB fine','')])
                if step % control_steps == 0:
                    viewer.sync()
            if viewer or gamepad:
                time.sleep(max(0, pacing_start + simulated_steps * model.opt.timestep - time.perf_counter()))
    for index in (mujoco.mjtWarning.mjWARN_BADQPOS, mujoco.mjtWarning.mjWARN_BADQVEL, mujoco.mjtWarning.mjWARN_BADQACC):
        if data.warning[index].number:
            failed = failed or f"MuJoCo numerical warning: {index.name}"
    values = np.asarray(samples).reshape(-1, 7)
    # Exclude the first 2 seconds of settling when enough samples exist.
    measured = values[values[:, 0] >= 2] if len(values) and values[-1, 0] >= 2 else values
    metrics = {}
    for index, name in enumerate(["base_height_m", "linear_velocity_error_m_s", "yaw_velocity_error_rad_s",
                                  "tcp_position_error_m", "tcp_orientation_error_rad", "gripper_error_m"], 1):
        if len(measured):
            metrics[name] = {"mean": float(measured[:, index].mean()), "p95": float(np.percentile(measured[:, index], 95)),
                             "max": float(measured[:, index].max())}
    report = dict(policy=str(args.policy or checkpoint), mode=mode, seed=seed, random_commands=args.random_commands,
                  initial_command=commands.default.tolist(),
                  input_mode="gamepad" if gamepad else ("random" if args.random_commands else "keyboard"),
                  gamepad=gamepad_description, final_command=commands.snapshot().tolist(),
                  requested_duration_s=duration, simulated_duration_s=simulated_steps * model.opt.timestep,
                  wall_time_s=time.perf_counter() - start, failed=failed, manual_resets=reset_count,
                  physics_dt_s=float(model.opt.timestep), policy_dt_s=POLICY_DT,
                  arm_action_contract=io.action_contract,
                  arm_task_control='Cartesian XYZ + Roll/Pitch/Yaw',arm_control_frame='arm-base XY/orientation; world Z' if mode=='wbc' else 'arm-base XYZ/orientation',
                  final_cartesian_layout='arm_6dof' if commands.arm_focus else 'coordinated',rejected_cartesian_goals=commands.rejected_goals,
                  initial_arm_joint_pos_rad=io.defaults[16:22].tolist(),
                  final_arm_joint_pos_rad=data.qpos[io.qadr[16:22]].tolist(),arm_home_hold=commands.arm_home,
                  metrics_start_s=float(measured[0, 0]) if len(measured) else None, metrics=metrics)
    print(json.dumps(report, indent=2))
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n")
    return 2 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

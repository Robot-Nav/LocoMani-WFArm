"""Commands, actions, and rewards specific to the WF-arm-tbot model."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.assets import Articulation
from isaaclab.envs.mdp.commands import UniformPoseCommandCfg, UniformVelocityCommand, UniformVelocityCommandCfg
from isaaclab.managers import ActionTerm, ActionTermCfg, CommandTerm, CommandTermCfg, SceneEntityCfg
from isaaclab.markers import VisualizationMarkers
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_error_magnitude, quat_from_euler_xyz

from LeggedManip_Lab.assets.wf_arm_tbot.robot_spec import (
    ARM_BASE_BODY,
    ARM_JOINTS,
    DEFAULT_TCP_QUAT,
    END_EFFECTOR_BODY,
    GRIPPER_JOINTS,
    LEG_JOINTS,
    TCP_OFFSET,
    WHEEL_JOINTS,
    WHEEL_RADIUS,
)

from .math_utils import (
    gripper_joint_targets,
    quat_multiply,
    quat_conjugate,
    quat_rotate,
    tcp_pose_relative,
    tcp_pose_to_world,
    wheel_contact_velocity,
    wheel_ground_clearance,
    wheel_support_mask,
    wheel_rolling_targets,
    stratify_velocity_commands,
    support_force_deficit,
    zero_command_motion_cost,
    action_curvature_cost,
    velocity_command_progress,
    bounded_precision_cost,
    workspace_boundary_pool,
    sample_workspace_indices,
)
from LeggedManip_Lab.assets.wf_arm_tbot.arm_kinematics import ArmKinematics, limited_joint_target
from LeggedManip_Lab.assets.wf_arm_tbot.robot_spec import URDF_PATH

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class BalancedVelocityCommand(UniformVelocityCommand):
    """Cover command axes and speed boundaries with nonzero probability."""

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        if self.cfg.heading_command:
            raise ValueError("WF balanced commands require heading_command=False")
        commands = self.vel_command_b[env_ids]
        selector = torch.rand(len(env_ids), device=self.device)
        endpoints = torch.rand(commands.shape, device=self.device) < self.cfg.endpoint_fraction
        ranges = self.cfg.ranges
        lower = commands.new_tensor([ranges.lin_vel_x[0], ranges.lin_vel_y[0], ranges.ang_vel_z[0]])
        upper = commands.new_tensor([ranges.lin_vel_x[1], ranges.lin_vel_y[1], ranges.ang_vel_z[1]])
        commands, standing = stratify_velocity_commands(
            commands, selector, endpoints, lower, upper, self.cfg.rel_standing_envs,self.cfg.moving_proportions,
            self.cfg.mixed_plane_proportions,
        )
        self.vel_command_b[env_ids] = commands
        self.is_standing_env[env_ids] = standing


@configclass
class BalancedVelocityCommandCfg(UniformVelocityCommandCfg):
    class_type: type = BalancedVelocityCommand
    endpoint_fraction: float = .5
    moving_proportions: tuple[float,float,float,float] | None = None
    mixed_plane_proportions: tuple[float,float,float] | None = None


class SymmetricGripperAction(ActionTerm):
    """Use one normalized action to synchronize both gripper finger joints."""

    def __init__(self, cfg: SymmetricGripperActionCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._joint_ids, _ = self._asset.find_joints(cfg.joint_names, preserve_order=True)
        if len(self._joint_ids) != 2:
            raise ValueError("SymmetricGripperAction requires exactly two finger joints in (+, -) order.")
        if cfg.max_opening <= 0.0:
            raise ValueError("Gripper max_opening must be positive.")
        limits = self._asset.data.joint_pos_limits[0, self._joint_ids]
        if limits[0, 1] + 1.0e-6 < cfg.max_opening / 2.0 or limits[1, 0] - 1.0e-6 > -cfg.max_opening / 2.0:
            raise ValueError("Gripper max_opening exceeds the configured finger joint limits.")
        self._raw_actions = torch.zeros(self.num_envs, 1, device=self.device)
        self._processed_actions = gripper_joint_targets(self._raw_actions, cfg.max_opening)

    @property
    def action_dim(self) -> int:
        return 1

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw_actions

    @property
    def processed_actions(self) -> torch.Tensor:
        return self._processed_actions

    def process_actions(self, actions: torch.Tensor):
        self._raw_actions[:] = actions
        self._processed_actions[:] = gripper_joint_targets(actions, self.cfg.max_opening)

    def apply_actions(self):
        self._asset.set_joint_position_target(self._processed_actions, joint_ids=self._joint_ids)

    def reset(self, env_ids: Sequence[int] | None = None):
        if env_ids is None:
            env_ids = slice(None)
        self._raw_actions[env_ids] = 0.0
        self._processed_actions[env_ids] = gripper_joint_targets(self._raw_actions[env_ids], self.cfg.max_opening)


@configclass
class SymmetricGripperActionCfg(ActionTermCfg):
    class_type: type = SymmetricGripperAction
    joint_names: list[str] = list(GRIPPER_JOINTS)
    max_opening: float = 0.1


def tcp_pose(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=END_EFFECTOR_BODY),
    reference_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=ARM_BASE_BODY),
    offset: tuple[float, float, float] = TCP_OFFSET,
    world_height: bool = False,
) -> torch.Tensor:
    """Observe the same offset TCP and coordinate convention used by commands."""
    robot: Articulation = env.scene[asset_cfg.name]
    body_id, reference_id = asset_cfg.body_ids[0], reference_cfg.body_ids[0]
    data = robot.data
    return tcp_pose_relative(
        data.body_link_pos_w[:, body_id],
        data.body_link_quat_w[:, body_id],
        data.body_link_pos_w[:, reference_id],
        data.body_link_quat_w[:, reference_id],
        torch.as_tensor(offset, device=env.device, dtype=data.body_link_pos_w.dtype),
        world_height=world_height,
        env_origin_z=env.scene.env_origins[:, 2],
    )


class TcpPoseCommand(CommandTerm):
    """Sample reachable TCP poses, with optional WBC world-height targets."""

    def __init__(self, cfg: TcpPoseCommandCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.robot: Articulation = env.scene[cfg.asset_name]
        body_ids, _ = self.robot.find_bodies(cfg.body_name)
        reference_ids, _ = self.robot.find_bodies(cfg.reference_body_name)
        if len(body_ids) != 1 or len(reference_ids) != 1:
            raise ValueError("TCP command requires exactly one body and one reference body.")
        self.asset_cfg = SceneEntityCfg(cfg.asset_name, body_ids=body_ids)
        self.reference_cfg = SceneEntityCfg(cfg.asset_name, body_ids=reference_ids)
        self._command = torch.zeros(self.num_envs, 7, device=self.device)
        self._orientation = torch.as_tensor(cfg.orientation, device=self.device, dtype=self._command.dtype)
        self._orientation = self._orientation / self._orientation.norm().clamp_min(1.0e-9)
        self._command[:, 3:] = self._orientation
        self.metrics["position_error"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["orientation_error"] = torch.zeros(self.num_envs, device=self.device)

    @property
    def command(self) -> torch.Tensor:
        return self._command

    def current_pose(self) -> torch.Tensor:
        return tcp_pose(self._env, self.asset_cfg, self.reference_cfg, self.cfg.offset, self.cfg.world_height)

    def _update_metrics(self):
        current = self.current_pose()
        self.metrics["position_error"][:] = (current[:, :3] - self.command[:, :3]).norm(dim=-1)
        self.metrics["orientation_error"][:] = quat_error_magnitude(current[:, 3:], self.command[:, 3:])

    def _resample_command(self, env_ids: Sequence[int]):
        count = len(env_ids)
        positions = torch.empty(count, 3, device=self.device)
        angles = torch.empty_like(positions)
        for index, axis in enumerate(("x", "y", "z")):
            positions[:, index].uniform_(*getattr(self.cfg.ranges, f"pos_{axis}"))
        for index, axis in enumerate(("roll", "pitch", "yaw")):
            angles[:, index].uniform_(*getattr(self.cfg.ranges, axis))
        delta = quat_from_euler_xyz(angles[:, 0], angles[:, 1], angles[:, 2])
        orientation = quat_multiply(self._orientation.expand_as(delta), delta)
        orientation = torch.where(orientation[:, :1] < 0.0, -orientation, orientation)
        self._command[env_ids, :3] = positions
        self._command[env_ids, 3:] = orientation

    def _update_command(self):
        pass

    def _set_debug_vis_impl(self, debug_vis: bool):
        if debug_vis and not hasattr(self, "goal_visualizer"):
            self.goal_visualizer = VisualizationMarkers(self.cfg.goal_pose_visualizer_cfg)
            self.current_visualizer = VisualizationMarkers(self.cfg.current_pose_visualizer_cfg)
        if hasattr(self, "goal_visualizer"):
            self.goal_visualizer.set_visibility(debug_vis)
            self.current_visualizer.set_visibility(debug_vis)

    def _debug_vis_callback(self, event):
        if not self.robot.is_initialized:
            return
        data = self.robot.data
        reference_id = self.reference_cfg.body_ids[0]
        reference_pos = data.body_link_pos_w[:, reference_id]
        reference_quat = data.body_link_quat_w[:, reference_id]
        kwargs = {"world_height": self.cfg.world_height, "env_origin_z": self._env.scene.env_origins[:, 2]}
        goal = tcp_pose_to_world(self.command, reference_pos, reference_quat, **kwargs)
        current = tcp_pose_to_world(self.current_pose(), reference_pos, reference_quat, **kwargs)
        self.goal_visualizer.visualize(goal[:, :3], goal[:, 3:])
        self.current_visualizer.visualize(current[:, :3], current[:, 3:])


@configclass
class TcpPoseCommandCfg(UniformPoseCommandCfg):
    class_type: type = TcpPoseCommand
    reference_body_name: str = ARM_BASE_BODY
    offset: tuple[float, float, float] = TCP_OFFSET
    orientation: tuple[float, float, float, float] = DEFAULT_TCP_QUAT
    world_height: bool = False
    debug_vis: bool = False


class FoldedArmAction(ActionTerm):
    """Full arm joint ranges with a bounded target slew from the folded reset."""
    def __init__(self, cfg, env):
        super().__init__(cfg,env)
        self._joint_ids,_=self._asset.find_joints(cfg.joint_names,preserve_order=True)
        self._raw_actions=torch.zeros(self.num_envs,6,device=self.device)
        self._processed_actions=torch.zeros_like(self._raw_actions)
        self._limits=self._asset.data.joint_pos_limits[:,self._joint_ids].clone()
        if cfg.operating_limits:
            bounds=self._raw_actions.new_tensor([cfg.operating_limits[n] for n in cfg.joint_names])
            self._limits[...,0]=torch.maximum(self._limits[...,0],bounds[:,0])
            self._limits[...,1]=torch.minimum(self._limits[...,1],bounds[:,1])
            if not torch.all((self._limits[...,0]<=0.) & (self._limits[...,1]>=0.)):
                raise ValueError('Operating limits must include the folded home pose')
        self._scale=self._raw_actions.new_tensor([cfg.scale[n] for n in cfg.joint_names])
        self._offset=self._raw_actions.new_tensor([cfg.offset.get(n,0.) for n in cfg.joint_names])

    @property
    def action_dim(self):return 6
    @property
    def raw_actions(self):return self._raw_actions
    @property
    def processed_actions(self):return self._processed_actions

    def process_actions(self,actions):
        self._raw_actions[:]=actions
        self._processed_actions[:]=limited_joint_target(self._processed_actions,actions,self._scale,self._limits,
                                                       self.cfg.max_velocity*self._env.step_dt,self._offset)

    def apply_actions(self):
        self._asset.set_joint_position_target(self._processed_actions,joint_ids=self._joint_ids)

    def reset(self,env_ids=None):
        env_ids=slice(None) if env_ids is None else env_ids
        self._raw_actions[env_ids]=0
        self._processed_actions[env_ids]=0


@configclass
class FoldedArmActionCfg(ActionTermCfg):
    class_type:type=FoldedArmAction
    joint_names:list[str]=list(ARM_JOINTS)
    scale:dict[str,float]={}
    offset:dict[str,float]={}
    mapping:str='joint_limits_affine_v2'
    max_velocity:float=.8
    operating_limits:dict[str,tuple[float,float]]={}


class FoldedWorkspaceCommand(TcpPoseCommand):
    """Start at folded home, then follow collision-checked joint-space FK paths."""
    def __init__(self,cfg,env):
        import json
        from pathlib import Path
        super().__init__(cfg,env)
        bank=json.loads(Path(cfg.workspace_file).read_text())
        self._goals=torch.tensor(bank['joint_goals'],device=self.device,dtype=self._command.dtype)
        self._kinematics=ArmKinematics(URDF_PATH,ARM_BASE_BODY,END_EFFECTOR_BODY,ARM_JOINTS,TCP_OFFSET)
        self._boundary_pool=(workspace_boundary_pool(self._kinematics.forward(self._goals*cfg.workspace_fraction)[:,:3])
            if cfg.boundary_fraction else None)
        self.reference_joints=torch.zeros(self.num_envs,6,device=self.device)
        self._old=torch.zeros_like(self.reference_joints);self._next=self._old.clone()
        self._elapsed=torch.zeros(self.num_envs,device=self.device)
        self._initial=torch.ones(self.num_envs,device=self.device,dtype=torch.bool)
        self._resetting=self._initial.clone();self._height=torch.zeros_like(self._elapsed)

    def reset(self,env_ids=None):
        self._resetting[slice(None) if env_ids is None else env_ids]=True
        return super().reset(env_ids)

    def _resample_command(self,env_ids):
        ids=torch.as_tensor(env_ids,device=self.device,dtype=torch.long)
        first=self._resetting[ids]
        self._old[ids]=torch.where(first[:,None],0.,self._next[ids])
        chosen=sample_workspace_indices(len(self._goals),len(ids),self.device,self.cfg.home_fraction,
            self.cfg.boundary_fraction,self._boundary_pool)
        self._next[ids]=self._goals[chosen]*self.cfg.workspace_fraction
        self._initial[ids]=first;self._resetting[ids]=False;self._elapsed[ids]=0
        self.reference_joints[ids]=torch.where(first[:,None],0.,self._old[ids])
        self._write_pose(ids)

    def _write_pose(self,ids):
        pose=self._kinematics.forward(self.reference_joints[ids])
        if self.cfg.world_height:
            reference_z=self.robot.data.body_link_pos_w[ids,self.reference_cfg.body_ids[0],2]-self._env.scene.env_origins[ids,2]
            anchor=self._initial[ids] & (self._elapsed[ids]<=self.cfg.home_hold_s)
            self._height[ids]=torch.where(anchor,reference_z,self._height[ids])
            active_z=pose[:,2]+self._height[ids]
            if self.cfg.home_follow_base:
                reference_quat=self.robot.data.body_link_quat_w[ids,self.reference_cfg.body_ids[0]]
                folded_z=reference_z+quat_rotate(reference_quat,pose[:,:3])[:,2]
                weight=(self.reference_joints[ids].abs().max(dim=-1).values/.15).clamp(0,1)
                weight=weight.square()*(3-2*weight)
                pose[:,2]=folded_z*(1-weight)+active_z*weight
            else:pose[:,2]=active_z
        self._command[ids]=pose

    def _update_command(self):
        self._elapsed+=self._env.step_dt
        duration=self.cfg.path_duration_s
        reverse=(self._elapsed/duration).clamp(0,1)
        reverse=reverse.square()*(3-2*reverse)
        delay=torch.where(self._initial,self.cfg.home_hold_s,duration)
        forward=((self._elapsed-delay)/duration).clamp(0,1)
        forward=forward.square()*(3-2*forward)
        self.reference_joints[:]=torch.where(self._initial[:,None],0.,self._old*(1-reverse[:,None]))+self._next*forward[:,None]
        self._write_pose(torch.arange(self.num_envs,device=self.device))


@configclass
class FoldedWorkspaceCommandCfg(TcpPoseCommandCfg):
    class_type:type=FoldedWorkspaceCommand
    workspace_file:str=''
    workspace_fraction:float=.25
    home_hold_s:float=1.
    path_duration_s:float=5.
    home_fraction:float=.2
    home_follow_base:bool=True
    boundary_fraction:float=0.


def arm_reference_error(env,command_name='ee_pose'):
    term=env.command_manager.get_term(command_name)
    ids,_=term.robot.find_joints(ARM_JOINTS,preserve_order=True)
    return (term.robot.data.joint_pos[:,ids]-term.reference_joints).square().mean(dim=-1)


def arm_joint_goal_actions(env):
    """Versioned observation: arm slots contain a continuous planned joint goal.

    Base and gripper slots retain previous actions. Kinematics supplies task
    references; the policy remains responsible for motor commands and balance.
    """
    robot=env.scene['robot'];term=env.command_manager.get_term('ee_pose')
    if not hasattr(env,'_wf_joint_goal_kin'):
        from LeggedManip_Lab.assets.wf_arm_tbot.robot_spec import URDF_PATH
        env._wf_joint_goal_kin=ArmKinematics(URDF_PATH,ARM_BASE_BODY,END_EFFECTOR_BODY,ARM_JOINTS,TCP_OFFSET)
        env._wf_joint_goal_ref=robot.find_bodies(ARM_BASE_BODY)[0][0]
        env._wf_joint_goal_ids=robot.find_joints(ARM_JOINTS,preserve_order=True)[0]
        cfg=env.cfg.actions.arm
        env._wf_joint_goal_scale=torch.tensor([cfg.scale[n] for n in ARM_JOINTS],device=env.device)
        env._wf_joint_goal_offset=torch.tensor([cfg.offset[n] for n in ARM_JOINTS],device=env.device)
        env._wf_joint_goal_bounds=torch.tensor([cfg.operating_limits[n] for n in ARM_JOINTS],device=env.device)
        env._wf_joint_goal_previous=torch.zeros(env.num_envs,6,device=env.device)
        env._wf_joint_goal_step=-1
    external=getattr(env,'_wf_external_arm_reference',None)
    explicit=external is not None or hasattr(term,'reference_joints')
    seed=external if external is not None else term.reference_joints if hasattr(term,'reference_joints') else env._wf_joint_goal_previous
    goal=term.command
    step=int(env.common_step_counter)
    cached=(env._wf_joint_goal_step==step and torch.equal(goal,env._wf_joint_goal_command)
        and torch.equal(seed,env._wf_joint_goal_seed))
    if not cached:
        target=goal.clone();ref=env._wf_joint_goal_ref
        if term.cfg.world_height:
            height=robot.data.body_link_pos_w[:,ref,2]-env.scene.env_origins[:,2]
            up=target.new_tensor([0.,0.,1.]).expand(env.num_envs,3)
            vertical=quat_rotate(quat_conjugate(robot.data.body_link_quat_w[:,ref]),up)
            target[:,2]=(target[:,2]-height-(target[:,:2]*vertical[:,:2]).sum(-1))/vertical[:,2].clamp_min(.5)
        if not explicit:
            seed=seed.clone();seed[env.episode_length_buf<=1]=0.
            home=env._wf_joint_goal_kin.forward(torch.zeros_like(seed))
            near_home=((target[:,:3]-home[:,:3]).norm(dim=-1)<.005)&((target[:,3:]*home[:,3:]).sum(-1).abs()>.999)
            seed[near_home]=0.
        q,pe,oe=env._wf_joint_goal_kin.inverse(target,seed,iterations=4,limits=env._wf_joint_goal_bounds)
        solver=getattr(env.cfg,'wf_arm_goal_solver','legacy_dls_v1')
        if solver in ('bounded_dls_v2','bounded_dls_v3_directional'):
            q,pe,oe=env._wf_joint_goal_kin.refine_failed(target,q,pe,oe,limits=env._wf_joint_goal_bounds,
                preserve_direction=solver=='bounded_dls_v3_directional')
        env._wf_joint_goal_position_residual=pe
        env._wf_joint_goal_orientation_residual=oe
        env._wf_joint_goal_previous=q;env._wf_joint_goal_command=goal.clone()
        env._wf_joint_goal_seed=(seed if explicit else q).clone();env._wf_joint_goal_step=step
        env._wf_joint_goal_encoded=((q-env._wf_joint_goal_offset)/env._wf_joint_goal_scale).clamp(-1,1)
    action=env.action_manager.action.clone();action[:,16:22]=env._wf_joint_goal_encoded
    return action


def arm_joint_goal_error(env):
    # Rewards follow physics and precede command resampling. Judge the goal
    # held during that completed step; the next observation plans the next
    # goal once, after command update. Replanning here doubles IK work and
    # scores a different height compensation than the action actually saw.
    if not hasattr(env,'_wf_joint_goal_previous'):arm_joint_goal_actions(env)
    return (env.scene['robot'].data.joint_pos[:,env._wf_joint_goal_ids]-env._wf_joint_goal_previous).square().mean(-1)


def tcp_position_error_exp(env: ManagerBasedRLEnv, command_name: str, std: float) -> torch.Tensor:
    term: TcpPoseCommand = env.command_manager.get_term(command_name)
    error = term.current_pose()[:, :3] - term.command[:, :3]
    return torch.exp(-error.square().sum(dim=-1) / std**2)


def tcp_orientation_error(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    term: TcpPoseCommand = env.command_manager.get_term(command_name)
    return quat_error_magnitude(term.current_pose()[:, 3:], term.command[:, 3:])


class UniformGripperCommand(CommandTerm):
    """Request a total distance between the opposing fingers in meters."""

    def __init__(self, cfg: UniformGripperCommandCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.robot: Articulation = env.scene[cfg.asset_name]
        self.joint_ids, _ = self.robot.find_joints(cfg.joint_names, preserve_order=True)
        if len(self.joint_ids) != 2 or not 0.0 <= cfg.ranges[0] <= cfg.ranges[1] <= 0.1:
            raise ValueError("Gripper commands require two finger joints and an opening range within [0, 0.1] m.")
        self._command = torch.zeros(self.num_envs, 1, device=self.device)
        self.metrics["opening_error"] = torch.zeros(self.num_envs, device=self.device)

    @property
    def command(self) -> torch.Tensor:
        return self._command

    def current_opening(self) -> torch.Tensor:
        positions = self.robot.data.joint_pos[:, self.joint_ids]
        return positions[:, 0] - positions[:, 1]

    def _update_metrics(self):
        self.metrics["opening_error"][:] = (self.current_opening() - self.command[:, 0]).abs()

    def _resample_command(self, env_ids: Sequence[int]):
        self._command[env_ids, 0] = torch.empty(len(env_ids), device=self.device).uniform_(*self.cfg.ranges)

    def _update_command(self):
        pass


@configclass
class UniformGripperCommandCfg(CommandTermCfg):
    class_type: type = UniformGripperCommand
    asset_name: str = "robot"
    joint_names: list[str] = list(GRIPPER_JOINTS)
    ranges: tuple[float, float] = (0.0, 0.1)
    resampling_time_range: tuple[float, float] = (6.0, 10.0)


def gripper_opening_error_exp(env: ManagerBasedRLEnv, command_name: str, std: float = 0.02) -> torch.Tensor:
    term: UniformGripperCommand = env.command_manager.get_term(command_name)
    return torch.exp(-((term.current_opening() - term.command[:, 0]) / std).square())


def wheel_contact_forces(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Return the magnitude of each ordered wheel's measured contact force."""
    sensor = env.scene.sensors[sensor_cfg.name]
    return sensor.data.net_forces_w[:, sensor_cfg.body_ids].norm(dim=-1)


def wheel_slip_l2(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg,
    radius: float = WHEEL_RADIUS,
    center_offsets: tuple[tuple[float, float, float], ...] = (
        (0.0, -0.016, 0.0),
        (0.0, 0.016, 0.0),
        (0.0, -0.016, 0.0),
        (0.0, 0.016, 0.0),
    ),
) -> torch.Tensor:
    """Penalize horizontal ground-contact velocity, allowing normal wheel rolling.

    Asset and sensor body lists must both use FL, FR, RL, RR order. The link
    angular velocity already includes spin, so joint velocity is not added again.
    """
    robot: Articulation = env.scene[asset_cfg.name]
    sensor = env.scene.sensors[sensor_cfg.name]
    contact = sensor.data.net_forces_w[:, sensor_cfg.body_ids].norm(dim=-1) > 1.0
    quat = robot.data.body_link_quat_w[:, asset_cfg.body_ids]
    offsets = torch.as_tensor(center_offsets, device=env.device, dtype=quat.dtype)
    if len(asset_cfg.body_ids) != len(center_offsets):
        raise ValueError("Wheel center_offsets must match the ordered wheel bodies.")
    axle = torch.tensor((0.0, 1.0, 0.0), device=env.device, dtype=quat.dtype)
    velocity = wheel_contact_velocity(
        robot.data.body_link_lin_vel_w[:, asset_cfg.body_ids],
        robot.data.body_link_ang_vel_w[:, asset_cfg.body_ids],
        radius=radius,
        center_offset_w=quat_rotate(quat, offsets),
        axle_w=quat_rotate(quat, axle),
    )
    return (velocity[..., :2].square().sum(dim=-1) * contact).sum(dim=-1)


def wheel_support_state(env, sensor_cfg, asset_cfg, radius=WHEEL_RADIUS):
    """Ordered FL/FR/RL/RR tire geometry and upward contact force."""
    robot = env.scene[asset_cfg.name]
    ids = asset_cfg.body_ids
    quat = robot.data.body_link_quat_w[:, ids]
    offsets = quat.new_tensor([[0.0, -0.016, 0.0], [0.0, 0.016, 0.0]] * 2)
    clearance = wheel_ground_clearance(
        robot.data.body_link_pos_w[:, ids], quat, offsets, radius, 0.02, env.scene.env_origins[:, 2],
    )
    force = env.scene.sensors[sensor_cfg.name].data.net_forces_w[:, sensor_cfg.body_ids, 2]
    terrain=getattr(env.scene,'terrain',None)
    if terrain is not None and terrain.cfg.terrain_type=='generator':
        # The flat z=origin clearance test is invalid on raised/uneven ground.
        # In this mild-terrain baseline upward contact force defines support.
        return clearance,force>5.
    return clearance, wheel_support_mask(clearance, force)


def terrain_relative_base_height_l2(env,sensor_cfg,target_height=.5):
    hits=env.scene.sensors[sensor_cfg.name].data.ray_hits_w[...,2]
    valid=torch.isfinite(hits)
    height=torch.where(valid,hits,0.).sum(-1)/valid.sum(-1).clamp_min(1)
    height=torch.where(valid.any(-1),height,env.scene.env_origins[:,2])
    return (env.scene['robot'].data.root_link_pos_w[:,2]-height-target_height).square()


def mild_terrain_levels(env,env_ids):
    from isaaclab_tasks.manager_based.locomotion.velocity.mdp.curriculums import terrain_levels_vel
    return terrain_levels_vel(env,env_ids)


def _settled(env):
    # Do not punish the intentional 2.55 cm drop at episode initialization.
    return env.episode_length_buf * env.step_dt >= 0.3


def wheel_contact_deficit(env, sensor_cfg, asset_cfg):
    _, supported = wheel_support_state(env, sensor_cfg, asset_cfg)
    return (~supported).float().sum(dim=-1) * _settled(env)


def wheel_clearance_l2(env, sensor_cfg, asset_cfg):
    clearance, _ = wheel_support_state(env, sensor_cfg, asset_cfg)
    return (clearance - 0.001).clamp(0.0, 0.03).square().sum(dim=-1) * _settled(env)


def wheel_camber_l2(env, asset_cfg):
    """Keep wheel axles near horizontal on flat ground, independent of spin."""
    quat = env.scene[asset_cfg.name].data.body_link_quat_w[:, asset_cfg.body_ids]
    axle = quat_rotate(quat, quat.new_tensor([0., 1., 0.]))
    return axle[..., 2].square().sum(dim=-1) * _settled(env)


def wheel_load_margin(env, sensor_cfg, minimum_force=20.0):
    """Encourage a small load reserve on each tire, not equal load sharing.

    Use the lowest force in the last three physics samples to discourage
    short unload/reload cycles that disappear in a mean contact statistic.
    """
    sensor = env.scene.sensors[sensor_cfg.name]
    history = getattr(sensor.data, "net_forces_w_history", None)
    if history is not None and history.shape[1] > 0:
        vertical = history[:, :, sensor_cfg.body_ids, 2].amin(dim=1)
    else:
        vertical = sensor.data.net_forces_w[:, sensor_cfg.body_ids, 2]
    deficit = ((minimum_force - vertical) / minimum_force).clamp(0., 1.)
    return deficit.square().sum(dim=-1) * _settled(env)


def wheel_air_spin_l2(env, sensor_cfg, asset_cfg, joint_cfg):
    _, supported = wheel_support_state(env, sensor_cfg, asset_cfg)
    speed = env.scene[joint_cfg.name].data.joint_vel[:, joint_cfg.joint_ids]
    return (speed.square() * ~supported).sum(dim=-1) * _settled(env)


def wheel_standstill_l2(env, asset_cfg, command_name="base_velocity",linear_threshold=.05,yaw_threshold=.05,max_cost=None,precision_scale=None,coarse_scale=None):
    command = env.command_manager.get_command(command_name)
    standing = (command[:, :2].norm(dim=-1) < linear_threshold) & (command[:, 2].abs() < yaw_threshold)
    speed = env.scene[asset_cfg.name].data.joint_vel[:, asset_cfg.joint_ids]
    cost = speed.square().sum(dim=-1)
    if precision_scale is not None:
        if max_cost is None:raise ValueError('Precision cost requires an explicit unchanged cap')
        error=speed.square().mean(dim=-1)
        cost=bounded_precision_cost(error,max_cost,precision_scale,coarse_scale)
    elif max_cost is not None:cost=cost.clamp(max=max_cost)
    return cost * standing * _settled(env)


def stationary_base_motion_l2(env,command_name="base_velocity",max_cost=.0025,precision_scale=None,coarse_scale=None):
    command=env.command_manager.get_command(command_name)
    data=env.scene['robot'].data
    cost=zero_command_motion_cost(command,data.root_lin_vel_b[:,:2],data.root_ang_vel_b[:,2],max_cost,precision_scale,coarse_scale)
    return cost*_settled(env)


def total_support_deficit(env,sensor_cfg,required_force=262.5):
    """Prefer stable support without imposing four contacts or a leg sequence."""
    vertical=env.scene.sensors[sensor_cfg.name].data.net_forces_w[:,sensor_cfg.body_ids,2]
    return support_force_deficit(vertical,required_force)*_settled(env)


def track_velocity_xy_exp(env,command_name="base_velocity",std_x=.5,std_y=.1):
    command=env.command_manager.get_command(command_name)
    error=command[:,:2]-env.scene['robot'].data.root_lin_vel_b[:,:2]
    return torch.exp(-(error/error.new_tensor([std_x,std_y])).square().sum(-1))


def lateral_velocity_error(env,command_name='base_velocity',scale=.1):
    """Dense task error outside the exponential tracking reward's useful region."""
    command=env.command_manager.get_command(command_name)
    error=command[:,1]-env.scene['robot'].data.root_lin_vel_b[:,1]
    return (error/scale).square().clamp(max=4.)


def command_progress(env,command_name='base_velocity'):
    return velocity_command_progress(env.command_manager.get_command(command_name),env.scene['robot'].data.root_lin_vel_b)


def small_velocity_push(env,env_ids,max_delta=.1):
    """Training perturbation preserving the current commanded movement."""
    robot=env.scene['robot']
    ids=torch.arange(env.num_envs,device=env.device) if env_ids is None else env_ids
    velocity=robot.data.root_vel_w[ids].clone()
    velocity[:,:2]+=torch.empty_like(velocity[:,:2]).uniform_(-max_delta,max_delta)
    robot.write_root_velocity_to_sim(velocity,env_ids=ids)


def wheel_rolling_error_l2(env, sensor_cfg, asset_cfg, joint_cfg, command_name="base_velocity"):
    _, supported = wheel_support_state(env, sensor_cfg, asset_cfg)
    robot = env.scene[asset_cfg.name]
    data = robot.data
    quat = data.body_link_quat_w[:, asset_cfg.body_ids]
    offsets = quat.new_tensor([[0., -.016, 0.], [0., .016, 0.]] * 2)
    centers_w = data.body_link_pos_w[:, asset_cfg.body_ids] + quat_rotate(quat, offsets)
    centers_b = quat_rotate(quat_conjugate(data.root_link_quat_w[:, None]),
                            centers_w - data.root_link_pos_w[:, None])
    reference = wheel_rolling_targets(env.command_manager.get_command(command_name), centers_b)
    error_m_s = (data.joint_vel[:, joint_cfg.joint_ids] - reference) * WHEEL_RADIUS
    return (error_m_s.square() * supported).sum(dim=-1) * _settled(env)


def wheel_action_rate_l2(env):
    # Fixed 23-action contract, checked by check_wf_arm_tbot.py and smoke tests.
    delta = env.action_manager.action[:, 12:16] - env.action_manager.prev_action[:, 12:16]
    return delta.square().sum(dim=-1) * _settled(env)


def leg_action_rate_l2(env):
    delta=env.action_manager.action[:,:12]-env.action_manager.prev_action[:,:12]
    return delta.square().sum(-1)*_settled(env)


def leg_action_curvature(env):
    step=int(env.common_step_counter)
    if getattr(env,'_wf_leg_curvature_step',None)!=step:
        delta=env.action_manager.action[:,:12]-env.action_manager.prev_action[:,:12]
        previous=getattr(env,'_wf_leg_previous_delta',torch.zeros_like(delta))
        cost=action_curvature_cost(delta,previous)
        env._wf_leg_curvature_cost=torch.where(env.episode_length_buf<=1,0.,cost)
        env._wf_leg_previous_delta=delta.clone();env._wf_leg_curvature_step=step
    return env._wf_leg_curvature_cost*_settled(env)


def joint_acceleration_clipped_l2(env, asset_cfg, limit=500.0):
    acceleration = env.scene[asset_cfg.name].data.joint_acc[:, asset_cfg.joint_ids]
    return acceleration.clamp(-limit, limit).square().sum(dim=-1) * _settled(env)


def reset_wf_joints(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor | None,
    leg_arm_cfg: SceneEntityCfg = SceneEntityCfg("robot", joint_names=LEG_JOINTS + ARM_JOINTS),
    wheel_cfg: SceneEntityCfg = SceneEntityCfg("robot", joint_names=WHEEL_JOINTS),
    gripper_cfg: SceneEntityCfg = SceneEntityCfg("robot", joint_names=GRIPPER_JOINTS, preserve_order=True),
    position_range: tuple[float, float] = (-0.05, 0.05),
    arm_home: tuple[float, ...] | None = None,
):
    """Reset legs/arm near home, zero wheel speeds, and preserve finger symmetry."""
    robot: Articulation = env.scene[leg_arm_cfg.name]
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    position = robot.data.default_joint_pos[env_ids].clone()
    velocity = torch.zeros_like(position)
    random_shape = position[:, leg_arm_cfg.joint_ids].shape
    position[:, leg_arm_cfg.joint_ids] += torch.empty(random_shape, device=env.device).uniform_(*position_range)
    position[:, wheel_cfg.joint_ids] = 0.0
    gripper = position[:, gripper_cfg.joint_ids]
    opening = (gripper[:, :1] - gripper[:, 1:2]).clamp(0.0, 0.1)
    position[:, gripper_cfg.joint_ids] = torch.cat((0.5 * opening, -0.5 * opening), dim=-1)
    limits = robot.data.soft_joint_pos_limits[env_ids]
    position.clamp_(limits[..., 0], limits[..., 1])
    if arm_home is not None:
        arm_ids,_=robot.find_joints(ARM_JOINTS,preserve_order=True)
        position[:,arm_ids]=position.new_tensor(arm_home)
    robot.write_joint_state_to_sim(position, velocity, env_ids=env_ids)
    robot.set_joint_position_target(position, env_ids=env_ids)
    robot.set_joint_velocity_target(velocity, env_ids=env_ids)

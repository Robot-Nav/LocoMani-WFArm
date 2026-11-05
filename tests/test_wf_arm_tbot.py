"""Numerical contract checks; torch/pytest suffice, Isaac Sim is not imported."""

import importlib.util
import ast
import __future__
import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "source/LocoMani-WFArm/LeggedManip_Lab/assets/wf_arm_tbot"
TASK = ROOT / "source/LocoMani-WFArm/LeggedManip_Lab/tasks/manager_based/leggedmanip_lab/config/wf_arm_tbot"


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


geometry = load_file("wf_geometry", TASK / "math_utils.py")
robot = load_file("wf_robot_spec", ASSETS / "robot_spec.py")


def test_workspace_training_samples_keep_home_and_cover_geometric_boundaries():
    # Six geometric faces are selected from FK positions, independent of
    # any evaluation target list. Boundary draws do not remove interior goals.
    positions=torch.cat((torch.zeros(1,3),torch.randn(1000,3,generator=torch.Generator().manual_seed(91))))
    pool=geometry.workspace_boundary_pool(positions)
    assert not (pool==0).any()
    for axis in range(3):
        assert int(positions[1:,axis].argmin())+1 in pool.tolist()
        assert int(positions[1:,axis].argmax())+1 in pool.tolist()
    indices=geometry.sample_workspace_indices(len(positions),50000,'cpu',.2,.375,pool,torch.Generator().manual_seed(92))
    assert abs(float((indices==0).float().mean())-.2)<.01
    boundary=torch.isin(indices,pool)
    assert .31<float(boundary.float().mean())<.37
    assert len(torch.unique(indices))==len(positions)
    with pytest.raises(ValueError):geometry.workspace_boundary_pool(torch.zeros(4,2))


def test_disabled_boundary_sampling_preserves_legacy_random_sequence():
    first=torch.Generator().manual_seed(93);second=torch.Generator().manual_seed(93)
    expected=torch.randint(1,1025,(128,),generator=first)
    expected[torch.rand(128,generator=first)<.2]=0
    actual=geometry.sample_workspace_indices(1025,128,'cpu',generator=second)
    assert torch.equal(actual,expected)


def test_asset_contract_from_other_working_directory(tmp_path):
    result = subprocess.run(
        [sys.executable, "-S", str(ROOT / "scripts/check_wf_arm_tbot.py")],
        cwd=tmp_path, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "TCP FK" in result.stdout


def test_gripper_saturation_symmetry_and_meters():
    actions = torch.tensor([[-4.0], [-1.0], [0.0], [1.0], [4.0]])
    fingers = geometry.gripper_joint_targets(actions)
    expected_opening = torch.tensor([0.0, 0.0, 0.05, 0.10, 0.10])
    torch.testing.assert_close(fingers[:, 0] - fingers[:, 1], expected_opening)
    torch.testing.assert_close(fingers[:, 0] + fingers[:, 1], torch.zeros(5))
    with pytest.raises(ValueError, match="one action"):
        geometry.gripper_joint_targets(torch.zeros(3, 2))


def test_motion_sampling_covers_stationary_straight_turn_and_both_limits():
    velocity = torch.tensor([[.06, 0., .03], [-.05, 0., -.04], [.06, 0., .04],
                             [-.05, 0., -.04], [.05, 0., .04], [-.05, 0., -.04]])
    selector = torch.tensor([.1, .4, .6, .6, .8, .8])
    endpoint_mask = torch.ones(6, 3, dtype=torch.bool)
    endpoint_mask[-1] = False
    sampled, standing = geometry.stratify_velocity_commands(
        velocity, selector, endpoint_mask, torch.tensor([-.2, 0., -.2]), torch.tensor([.2, 0., .2]),
    )
    expected = torch.tensor([[0., 0., 0.], [-.2, 0., 0.], [0., 0., .2],
                             [0., 0., -.2], [.2, 0., .2], [-.05, 0., -.04]])
    torch.testing.assert_close(sampled, expected)
    assert standing.tolist() == [True, False, False, False, False, False]
    # Sampling a subset must not change the caller's original command buffer.
    assert velocity[0, 0] == .06


def test_native_wheel_axes_allow_forward_and_reverse_rolling():
    axes = torch.tensor([[0.0, sign, 0.0] for sign in robot.WHEEL_FORWARD_SIGNS])
    native_velocity = torch.tensor(robot.WHEEL_FORWARD_SIGNS) * 8.0
    # Left and right native joint signs differ but their physical omega agree.
    omega = axes * native_velocity[:, None]
    linear = torch.zeros(4, 3)
    linear[:, 0] = 8.0 * robot.WHEEL_RADIUS
    offsets = torch.tensor([[0.0, 0.016 * sign, 0.0] for sign in robot.WHEEL_FORWARD_SIGNS])
    for direction in (-1.0, 1.0):
        contact = geometry.wheel_contact_velocity(
            direction * linear, direction * omega, robot.WHEEL_RADIUS,
            center_offset_w=offsets, axle_w=axes,
        )
        torch.testing.assert_close(contact, torch.zeros_like(contact), atol=1e-6, rtol=0.0)
    spinning = geometry.wheel_contact_velocity(torch.zeros_like(linear), omega, robot.WHEEL_RADIUS)
    assert torch.all(spinning[:, 0].abs() > 0.7)


def test_turning_uses_each_wheel_velocity_and_collision_center():
    # Different front/back/left/right velocities in a turn, including yaw at
    # the wheel's offset collision center. Choose origin velocities for ideal rolling.
    omega = torch.tensor([[[0.0, 4.0, 0.5], [0.0, 7.0, 0.5], [0.0, 5.0, 0.5], [0.0, 8.0, 0.5]]])
    center = torch.tensor([[[0.0, -0.016, 0.0], [0.0, 0.016, 0.0]] * 2])
    contact_arm = center + torch.tensor([0.0, 0.0, -robot.WHEEL_RADIUS])
    linear = -torch.linalg.cross(omega, contact_arm)
    velocity = geometry.wheel_contact_velocity(linear, omega, robot.WHEEL_RADIUS, center_offset_w=center)
    torch.testing.assert_close(velocity, torch.zeros_like(velocity), atol=1e-6, rtol=0.0)
    linear[..., 1] += 0.2
    velocity = geometry.wheel_contact_velocity(linear, omega, robot.WHEEL_RADIUS, center_offset_w=center)
    torch.testing.assert_close(velocity[..., 1], torch.full((1, 4), 0.2))


def matrix_and_quat(roll, pitch, yaw):
    """Independent matrix oracle for the geometry functions under test."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    matrix = torch.tensor([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ], dtype=torch.float64)
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    quat = torch.tensor([
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ], dtype=torch.float64)
    return matrix, quat


@pytest.mark.parametrize("world_height", [False, True])
def test_tcp_offset_and_tilted_reference_have_consistent_coordinates(world_height):
    ref_matrix, ref_quat = matrix_and_quat(0.25, -0.4, 1.2)
    ee_matrix, ee_quat = matrix_and_quat(-0.1, 0.7, -0.3)
    ref_pos = torch.tensor([[2.0, -1.0, 3.1]], dtype=torch.float64)
    body_pos = torch.tensor([[2.4, -0.6, 3.7]], dtype=torch.float64)
    offset = torch.tensor(robot.TCP_OFFSET, dtype=torch.float64)
    env_z = torch.tensor([2.0], dtype=torch.float64)
    expected_world = body_pos + ee_matrix @ offset
    expected_reference = (ref_matrix.T @ (expected_world - ref_pos).T).T
    if world_height:
        expected_reference[:, 2] = expected_world[:, 2] - env_z
    pose = geometry.tcp_pose_relative(
        body_pos, ee_quat, ref_pos, ref_quat, offset, world_height=world_height, env_origin_z=env_z,
    )
    torch.testing.assert_close(pose[:, :3], expected_reference)
    # Orientation is also relative to the arm base, including its tilt.
    basis = torch.eye(3, dtype=torch.float64)
    actual_matrix = geometry.quat_rotate(pose[:, 3:], basis).T
    torch.testing.assert_close(actual_matrix, ref_matrix.T @ ee_matrix)
    world = geometry.tcp_pose_to_world(pose, ref_pos, ref_quat, world_height=world_height, env_origin_z=env_z)
    torch.testing.assert_close(world[:, :3], expected_world)
    assert abs(abs(float((world[0, 3:] * ee_quat).sum())) - 1.0) < 1e-9


def test_wbc_height_is_invariant_to_environment_translation():
    _, quat = matrix_and_quat(0.2, 0.1, 0.7)
    body = torch.tensor([[0.5, 0.2, 0.8]], dtype=torch.float64)
    reference = torch.zeros_like(body)
    offset = torch.tensor(robot.TCP_OFFSET, dtype=torch.float64)
    original = geometry.tcp_pose_relative(body, quat, reference, quat, offset, True, torch.zeros(1))
    shift = torch.tensor([[10.0, -5.0, 7.0]], dtype=torch.float64)
    translated = geometry.tcp_pose_relative(body + shift, quat, reference + shift, quat, offset, True, shift[:, 2])
    torch.testing.assert_close(original, translated)


def test_quaternion_sign_and_batch_broadcast():
    _, quat = matrix_and_quat(0.2, 0.5, -0.4)
    vectors = torch.arange(24, dtype=torch.float64).reshape(2, 4, 3)
    matrix, _ = matrix_and_quat(0.2, 0.5, -0.4)
    actual = geometry.quat_rotate(-quat, vectors)
    torch.testing.assert_close(actual, vectors @ matrix.T)
    inverse = geometry.quat_multiply(quat, geometry.quat_conjugate(quat).expand(2, 4, 4))
    torch.testing.assert_close(inverse, torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64).expand(2, 4, 4))


def support_rewards():
    names = {"wheel_support_state", "_settled", "wheel_contact_deficit", "wheel_clearance_l2",
             "wheel_air_spin_l2", "wheel_standstill_l2", "wheel_action_rate_l2", "joint_acceleration_clipped_l2",
             "wheel_rolling_error_l2", "wheel_load_margin", "wheel_camber_l2","terrain_relative_base_height_l2","leg_action_rate_l2","arm_joint_goal_error"}
    tree = ast.parse((TASK / "mdp.py").read_text())
    tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    namespace = dict(torch=torch, WHEEL_RADIUS=0.093, wheel_ground_clearance=geometry.wheel_ground_clearance,
                     wheel_support_mask=geometry.wheel_support_mask, wheel_rolling_targets=geometry.wheel_rolling_targets,
                     quat_rotate=geometry.quat_rotate, quat_conjugate=geometry.quat_conjugate)
    exec(compile(tree, "mdp.py", "exec", flags=__future__.annotations.compiler_flag), namespace)
    return SimpleNamespace(**{name: namespace[name] for name in names})


def test_arm_reward_tracks_the_goal_held_during_completed_physics_without_replanning():
    # The next command/height plan may change after physics. The reward should
    # still judge the reference that was available when this action was chosen.
    previous=torch.tensor([[.1,.2,.3,.4,.5,.6]])
    actual=previous+torch.tensor([[0.,0.,.06,0.,0.,0.]])
    env=SimpleNamespace(scene={'robot':SimpleNamespace(data=SimpleNamespace(joint_pos=actual))},
        _wf_joint_goal_previous=previous.clone(),_wf_joint_goal_ids=list(range(6)),common_step_counter=123)
    cost=support_rewards().arm_joint_goal_error(env)
    torch.testing.assert_close(cost,torch.tensor([.0006]))
    torch.testing.assert_close(env._wf_joint_goal_previous,previous)


def reward_fixture():
    class Scene(dict):
        pass

    positions = torch.zeros(1, 4, 3)
    positions[..., 2] = 0.093
    data = SimpleNamespace(body_link_pos_w=positions, body_link_quat_w=torch.tensor([[[1., 0, 0, 0]] * 4]),
                           joint_vel=torch.zeros(1, 4), joint_acc=torch.zeros(1, 4),
                           root_link_pos_w=torch.zeros(1, 3), root_link_quat_w=torch.tensor([[1., 0, 0, 0]]))
    forces = torch.zeros(1, 4, 3)
    forces[..., 2] = 100
    scene = Scene(robot=SimpleNamespace(data=data))
    scene.sensors = {"contact_forces": SimpleNamespace(data=SimpleNamespace(net_forces_w=forces))}
    scene.env_origins = torch.zeros(1, 3)
    command = torch.zeros(1, 3)
    env = SimpleNamespace(scene=scene, episode_length_buf=torch.tensor([20]), step_dt=0.02,
                          command_manager=SimpleNamespace(get_command=lambda _: command),
                          action_manager=SimpleNamespace(action=torch.zeros(1, 23), prev_action=torch.zeros(1, 23)))
    bodies = SimpleNamespace(name="robot", body_ids=[0, 1, 2, 3], joint_ids=[0, 1, 2, 3])
    sensor = SimpleNamespace(name="contact_forces", body_ids=[0, 1, 2, 3])
    return env, bodies, sensor, data, forces, command


def test_airborne_spinning_wheel_is_penalized_without_contact():
    f = support_rewards()
    env, body, sensor, data, forces, command = reward_fixture()
    assert f.wheel_contact_deficit(env, sensor, body).item() == 0
    data.body_link_pos_w[0, 2, 2] += 0.013
    forces[0, 2] = 0
    data.joint_vel[0, 2] = -12
    assert f.wheel_contact_deficit(env, sensor, body).item() == 1
    assert f.wheel_air_spin_l2(env, sensor, body, body).item() == 144
    assert f.wheel_standstill_l2(env, body).item() == 144
    assert f.wheel_clearance_l2(env, sensor, body).item() == pytest.approx(0.000144)
    command[0, 0] = 0.2
    assert f.wheel_standstill_l2(env, body).item() == 0
    assert f.wheel_air_spin_l2(env, sensor, body, body).item() == 144


def test_support_rewards_allow_rolling_and_ignore_initial_drop():
    f = support_rewards()
    env, body, sensor, data, forces, command = reward_fixture()
    data.joint_vel[:] = 6
    command[0, 0] = 0.5
    assert f.wheel_air_spin_l2(env, sensor, body, body).item() == 0
    assert f.wheel_standstill_l2(env, body).item() == 0
    env.episode_length_buf[:] = 0
    forces[:] = 0
    data.body_link_pos_w[..., 2] += 0.025
    assert f.wheel_contact_deficit(env, sensor, body).item() == 0
    assert f.wheel_air_spin_l2(env, sensor, body, body).item() == 0


def test_tire_clearance_accounts_for_tilt_width_and_environment_height():
    _, quat = matrix_and_quat(0.4, 0, 0)
    position = torch.tensor([[[0., 0., 2.5]]], dtype=torch.float64)
    offset = torch.tensor([[0., 0.016, 0.]], dtype=torch.float64)
    value = geometry.wheel_ground_clearance(position, quat[None, None], offset, .093, .02, torch.tensor([2.]))
    expected = .5 + .016 * math.sin(.4) - .093 * math.cos(.4) - .02 * math.sin(.4)
    assert value.item() == pytest.approx(expected)
    support = geometry.wheel_support_mask(torch.tensor([[.013, 0., 0.]]), torch.tensor([[100., -10., 100.]]))
    assert support.tolist() == [[False, False, True]]


def test_wheel_acceleration_and_action_change_have_separate_penalties():
    f = support_rewards()
    env, body, sensor, data, forces, command = reward_fixture()
    data.joint_acc[0, 2] = 10000
    assert f.joint_acceleration_clipped_l2(env, body).item() == 500**2
    env.action_manager.action[0, 14] = 1
    assert f.wheel_action_rate_l2(env).item() == 1
    env.action_manager.prev_action[0, 14] = 1
    assert f.wheel_action_rate_l2(env).item() == 0
    # A constant action can have zero change, but airborne speed remains costly.


def test_rolling_reference_distinguishes_forward_and_counterclockwise_turn():
    centers = torch.tensor([[[.2, .25, -.4], [.2, -.25, -.4], [-.3, .25, -.4], [-.3, -.25, -.4]]])
    forward = geometry.wheel_rolling_targets(torch.tensor([[.2, 0, 0]]), centers)
    torch.testing.assert_close(forward, torch.tensor([[-1., 1., -1., 1.]]) * (.2 / .093))
    turn = geometry.wheel_rolling_targets(torch.tensor([[0., 0, .2]]), centers)
    torch.testing.assert_close(turn, torch.full((1, 4), .05 / .093))
    fast = geometry.wheel_rolling_targets(torch.tensor([[1., 0, .6]]), centers)
    assert fast.abs().max() <= 12


def test_rolling_reference_penalizes_opposing_wheels_but_not_airborne_reference():
    f = support_rewards()
    env, body, sensor, data, forces, command = reward_fixture()
    data.body_link_pos_w[0, :, 1] = torch.tensor([.25, -.25, .25, -.25])
    command[0, 2] = .2
    # Collision centers extend 1.6 cm farther out than the link origin.
    centers = data.body_link_pos_w.clone()
    centers[0, :, 1] += torch.tensor([-.016, .016, -.016, .016])
    data.joint_vel[:] = geometry.wheel_rolling_targets(command, centers)
    assert f.wheel_rolling_error_l2(env, sensor, body, body).item() == pytest.approx(0, abs=1e-12)
    data.joint_vel[0, 0] = -2.5
    assert f.wheel_rolling_error_l2(env, sensor, body, body).item() > .05
    forces[0, 0] = 0
    data.body_link_pos_w[0, 0, 2] += .02
    assert f.wheel_rolling_error_l2(env, sensor, body, body).item() == pytest.approx(0, abs=1e-12)
    assert f.wheel_air_spin_l2(env, sensor, body, body).item() > 0


def test_support_load_margin_requires_reserve_and_detects_short_unloading():
    f = support_rewards()
    env, body, sensor, data, forces, command = reward_fixture()
    assert f.wheel_load_margin(env, sensor).item() == 0
    forces[0, 0, 2] = 10
    assert f.wheel_load_margin(env, sensor).item() == pytest.approx(.25)
    forces[0, 0, 2] = 100
    history = forces[:, None].repeat(1, 3, 1, 1)
    history[0, 1, 0, 2] = 0
    env.scene.sensors[sensor.name].data.net_forces_w_history = history
    assert f.wheel_load_margin(env, sensor).item() == 1
    # Other tires can carry different loads; only the 20 N minimum is shaped.
    history[0, 1, 0, 2] = 20
    history[0, :, 1, 2] = 60
    history[0, :, 2, 2] = 200
    assert f.wheel_load_margin(env, sensor).item() == 0
    env.episode_length_buf[:] = 0
    history[:] = 0
    assert f.wheel_load_margin(env, sensor).item() == 0


def test_camber_penalty_is_independent_of_wheel_spin_and_heading():
    f = support_rewards()
    env, body, sensor, data, forces, command = reward_fixture()
    assert f.wheel_camber_l2(env, body).item() == 0
    _, roll = matrix_and_quat(.3, 0., 0.)
    _, heading = matrix_and_quat(0., 0., 1.2)
    _, spin = matrix_and_quat(0., 2.1, 0.)
    tilted = geometry.quat_multiply(heading, geometry.quat_multiply(roll, spin))
    data.body_link_quat_w[0, 2] = tilted.float()
    assert f.wheel_camber_l2(env, body).item() == pytest.approx(math.sin(.3)**2, rel=1e-6)
    env.episode_length_buf[:] = 0
    assert f.wheel_camber_l2(env, body).item() == 0


def test_mild_terrain_support_does_not_treat_elevated_ground_as_air():
    f=support_rewards();env,body,sensor,data,forces,command=reward_fixture()
    env.scene.terrain=SimpleNamespace(cfg=SimpleNamespace(terrain_type='generator'))
    data.body_link_pos_w[...,2]+=.03;data.joint_vel[:]=5.
    assert f.wheel_air_spin_l2(env,sensor,body,body).item()==0.
    forces[:,2,2]=0.
    assert f.wheel_air_spin_l2(env,sensor,body,body).item()==25.


def test_base_height_reward_is_relative_to_actual_ground():
    f=support_rewards();env,body,sensor,data,forces,command=reward_fixture()
    hits=torch.zeros(1,6,3);hits[...,2]=.2
    env.scene.sensors['height_scanner']=SimpleNamespace(data=SimpleNamespace(ray_hits_w=hits))
    scanner=SimpleNamespace(name='height_scanner');data.root_link_pos_w[:,2]=.7
    assert f.terrain_relative_base_height_l2(env,scanner).item()<1e-12
    hits[...,2]=.5;data.root_link_pos_w[:,2]=1.
    assert f.terrain_relative_base_height_l2(env,scanner).item()==0.
    data.root_link_pos_w[:,2]=1.05
    assert f.terrain_relative_base_height_l2(env,scanner).item()==pytest.approx(.0025,rel=1e-5)


def test_leg_smoothness_penalty_is_separate_from_wheel_and_arm_actions():
    f=support_rewards();env,*_=reward_fixture()
    env.action_manager.action[:,12:]=1.
    assert f.leg_action_rate_l2(env).item()==0.
    env.action_manager.action[:,0]=.1
    assert f.leg_action_rate_l2(env).item()==pytest.approx(.01)

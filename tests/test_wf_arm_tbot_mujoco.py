"""Cross-simulator contracts; run with torch, mujoco, numpy and pytest only."""

import importlib.util
import errno
from pathlib import Path
import sys
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
DEPLOY = ROOT / "mujoco/deploy/deploy_mujoco/wf_arm_tbot"
sys.path.insert(0, str(DEPLOY))
import wf_arm_tbot as deploy  # noqa: E402
from gamepad import GamepadCommands, GamepadDevice, GamepadDisconnected, PadState  # noqa: E402

robot = deploy.robot


def diagnostic_checkpoint():
    files = list((ROOT / "logs/rsl_rl/wf_arm_tbot_flat").glob("*/model_*.pt"))
    if not files:
        pytest.skip("No local trained WF diagnostic checkpoint")
    return max(files, key=lambda path: int(path.stem.split("_")[-1]))


def test_planned_joint_goal_observation_contract_cannot_mix_with_legacy_actions(tmp_path):
    import copy,yaml
    cfg=copy.deepcopy(deploy.training_config(diagnostic_checkpoint()))
    cfg['wf_arm_joint_goal_observation']=True
    with pytest.raises(ValueError,match='semantics'):
        deploy.training_config(config=cfg)
    for group in ['policy','critic']:
        if group in cfg['observations']:
            cfg['observations'][group]['actions']['func']='wf.mdp:arm_joint_goal_actions'
    params=tmp_path/'params';params.mkdir()
    agent=params/'agent.yaml';agent.write_text(yaml.safe_dump({'policy':{'workspace_arm_joint_goal':False}}))
    with pytest.raises(ValueError,match='actor and environment'):
        deploy.training_config(checkpoint=tmp_path/'model.pt',config=cfg)
    agent.write_text(yaml.safe_dump({'policy':{'workspace_arm_joint_goal':True}}))
    deploy.training_config(checkpoint=tmp_path/'model.pt',config=cfg)
    cfg['wf_arm_joint_goal_observation']=False
    with pytest.raises(ValueError,match='semantics'):
        deploy.training_config(config=cfg)


@pytest.fixture
def simulation(tmp_path):
    model = mujoco.MjModel.from_xml_path(str(deploy.build_model(tmp_path / "scene.xml")))
    data = mujoco.MjData(model)
    io = deploy.RobotIO(model)
    io.reset(data)
    return model, data, io


def test_model_preserves_mass_joints_and_torque_limits(simulation):
    model, data, io = simulation
    assert (model.nbody - 1, model.njnt - 1, model.nu) == (29, 24, 24)
    assert model.body_mass.sum() == pytest.approx(44.59853436199979)
    assert model.nexclude == 28
    for name in robot.ALL_JOINTS:
        actuator = model.actuator(name).id
        kp, kd, effort = deploy.drive_parameters(name)
        np.testing.assert_allclose(model.actuator_forcerange[actuator], [-effort, effort])
        assert model.actuator_biasprm[actuator, 2] == -kd
        assert model.actuator_gainprm[actuator, 0] == (kd if name in robot.WHEEL_JOINTS else kp)


def test_teacher_contact_vectors_match_mujoco_external_forces(simulation):
    sys.path.insert(0,str(ROOT/'scripts'))
    from wf_teacher_observation import mujoco_wheel_forces
    model,data,io=simulation
    bodies=[model.body(name).id for name in robot.WHEEL_BODIES]
    for _ in range(800):mujoco.mj_step(model,data)
    mujoco.mj_rnePostConstraint(model,data)
    forces=mujoco_wheel_forces(model,data,bodies)
    np.testing.assert_allclose(forces,data.cfrc_ext[bodies,3:],atol=1.e-7,rtol=1.e-7)
    assert forces[:,2].sum()>200.


def test_all_link_poses_match_independent_urdf_fk(simulation):
    model, data, io = simulation
    spec = importlib.util.spec_from_file_location("wf_asset_check", ROOT / "scripts/check_wf_arm_tbot.py")
    oracle = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(oracle)
    urdf = ET.parse(robot.URDF_PATH).getroot()
    rng = np.random.default_rng(7)
    for _ in range(4):
        positions = dict(robot.DEFAULT_JOINT_POS)
        for name in robot.LEG_JOINTS + robot.ARM_JOINTS:
            positions[name] += rng.uniform(-0.1, 0.1)
        data.qpos[io.qadr] = [positions[name] for name in robot.ALL_JOINTS]
        mujoco.mj_forward(model, data)
        expected = oracle.forward_kinematics(urdf, positions, robot.BASE_BODY)
        for name, pose in expected.items():
            pose = np.asarray(pose)
            body = model.body(name).id
            np.testing.assert_allclose(data.xpos[body] - data.xpos[io.base_id], pose[:3, 3], atol=1e-9)
            np.testing.assert_allclose(data.xmat[body].reshape(3, 3), pose[:3, :3], atol=1e-9)


def test_tcp_frame_and_wbc_height(simulation):
    model, data, io = simulation
    pose = io.tcp_pose(data)
    np.testing.assert_allclose(pose[:3], robot.DEFAULT_TCP_POS_ARM_BASE, atol=1e-7)
    np.testing.assert_allclose(pose[3:], robot.DEFAULT_TCP_QUAT, atol=1e-7)
    data.qpos[:3] += [2, -3, 0.2]
    mujoco.mj_forward(model, data)
    np.testing.assert_allclose(io.tcp_pose(data), pose, atol=1e-9)
    io.mode = "wbc"
    mixed = io.tcp_pose(data)
    np.testing.assert_allclose(mixed[[0, 1, 3, 4, 5, 6]], pose[[0, 1, 3, 4, 5, 6]], atol=1e-9)
    assert mixed[2] == pytest.approx(data.site("tcp").xpos[2])


def test_native_velocity_frame_and_observation_order(simulation):
    model, data, io = simulation
    data.qpos[3:7] = [np.sqrt(0.5), 0, 0, np.sqrt(0.5)]
    data.qvel[3:6] = [0.2, -0.4, 0.6]
    data.qvel[io.vadr] = np.arange(24)
    mujoco.mj_forward(model, data)
    velocity = np.zeros(6)
    # mjOBJ_BODY local frame is the principal-inertia frame. Convert the world
    # angular velocity into the URDF link frame independently instead.
    mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, io.base_id, velocity, 0)
    angular_local = data.xmat[io.base_id].reshape(3, 3).T @ velocity[:3]
    np.testing.assert_allclose(angular_local, data.qvel[3:6], atol=1e-12)
    command = np.r_[0.3, 0, -0.2, io.tcp_pose(data), 0.04]
    terms = io.terms(data, command)
    np.testing.assert_allclose(terms[0], [0.05, -0.1, 0.15])
    np.testing.assert_allclose(terms[1], [0, 0, -1], atol=1e-12)
    np.testing.assert_allclose(terms[2], np.zeros(20))
    np.testing.assert_allclose(terms[3], np.arange(24) * 0.05)
    assert [len(term) for term in terms] == [3, 3, 20, 24, 23, 3, 7, 1, 7]
    assert io.observe(data, command).shape == (273,)


def test_history_is_term_major_and_prefills_first_sample():
    history = deploy.TermHistory()
    np.testing.assert_array_equal(history.append([[1, 2], [10]]), [1, 2, 1, 2, 1, 2, 10, 10, 10])
    np.testing.assert_array_equal(history.append([[3, 4], [20]]), [1, 2, 1, 2, 3, 4, 10, 10, 20])
    np.testing.assert_array_equal(history.append([[5, 6], [30]]), [1, 2, 3, 4, 5, 6, 10, 20, 30])


def test_actions_have_wheel_signs_and_synchronized_fingers(simulation):
    model, data, io = simulation
    io.apply_action(data, np.full(23, 2.0))
    targets = data.ctrl[io.actuator_ids]
    np.testing.assert_allclose(targets[:12], io.defaults[:12] + 0.25)
    np.testing.assert_allclose(targets[12:16], [-12, 12, -12, 12])
    np.testing.assert_allclose(targets[16:22], io.defaults[16:22] + 0.5)
    np.testing.assert_allclose(targets[22:], [0.05, -0.05])
    np.testing.assert_array_equal(io.previous_action, np.ones(23))
    io.apply_action(data, np.full(23, -2.0))
    np.testing.assert_allclose(data.ctrl[io.actuator_ids[22:]], [0, 0])
    with pytest.raises(ValueError, match="finite"):
        io.apply_action(data, np.full(23, np.nan))


def test_checkpoint_normalization_and_script_export(tmp_path):
    checkpoint = diagnostic_checkpoint()
    deploy.training_config(checkpoint)
    actor = deploy.CheckpointActor(checkpoint)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)["model_state_dict"]
    observation = torch.randn(16, 273)
    expected = (observation - state["actor_obs_normalizer._mean"]) / (state["actor_obs_normalizer._std"] + 0.01)
    for index in (0, 2, 4, 6):
        expected = torch.nn.functional.linear(expected, state[f"actor.{index}.weight"], state[f"actor.{index}.bias"])
        if index != 6:
            expected = torch.nn.functional.elu(expected)
    if isinstance(actor.actor[-1], torch.nn.Tanh):
        expected = expected.tanh()
    with torch.inference_mode():
        torch.testing.assert_close(actor(observation), expected, rtol=0, atol=0)
        path = tmp_path / "policy.pt"
        torch.jit.script(actor).save(str(path))
        restored = torch.jit.load(str(path))
        torch.testing.assert_close(restored(observation), expected, rtol=0, atol=0)


def test_bounded_checkpoint_preserves_keys_and_matches_export(tmp_path):
    import yaml
    source = diagnostic_checkpoint()
    with (source.parent / "params/agent.yaml").open() as file:
        cfg = yaml.safe_load(file)
    state = torch.load(source, map_location="cpu", weights_only=True)
    (tmp_path / "params").mkdir()
    cfg["policy"]["class_name"] = "ActorCritic"
    config_path = tmp_path / "params/agent.yaml"
    config_path.write_text(yaml.safe_dump(cfg))
    checkpoint = tmp_path / "model_0.pt"
    torch.save(state, checkpoint)
    legacy = deploy.CheckpointActor(checkpoint)
    cfg["policy"]["class_name"] = "WFActorCritic"
    config_path.write_text(yaml.safe_dump(cfg))
    bounded = deploy.CheckpointActor(checkpoint)
    observations = torch.randn(16, 273)
    with torch.inference_mode():
        expected = legacy(observations).tanh()
        torch.testing.assert_close(bounded(observations), expected, rtol=0, atol=0)
        assert bounded(observations).abs().max() <= 1.
        scripted = torch.jit.script(bounded)
        torch.testing.assert_close(scripted(observations), expected, rtol=0, atol=0)
    assert list(legacy.state_dict()) == list(bounded.state_dict())


def test_inference_policy_selection_keeps_legacy_behavior(tmp_path, monkeypatch):
    import yaml
    sys.path.insert(0, str(ROOT / "scripts/rsl_rl"))
    import wf_policy
    registrations = []
    monkeypatch.setattr(wf_policy, "register_bounded_actor", lambda: registrations.append(True))
    cfg = SimpleNamespace(policy=SimpleNamespace(class_name="ActorCritic"))
    (tmp_path / "params").mkdir()
    saved = tmp_path / "params/agent.yaml"
    for name in ("WFActorCritic", "ActorCritic"):
        saved.write_text(yaml.safe_dump({"policy": {"class_name": name, "wheel_min_std": .1, "yaw_assistance": .4}}))
        wf_policy.configure_policy(cfg, checkpoint=tmp_path / "model.pt")
        assert cfg.policy.class_name == name
        if name == "WFActorCritic":
            assert cfg.policy.wheel_min_std == .1
            assert cfg.policy.yaw_assistance == .4
        else:
            assert not hasattr(cfg.policy, "wheel_min_std")
            assert not hasattr(cfg.policy, "yaw_assistance")
    assert len(registrations) == 1


def test_gamepad_maps_task_commands_and_release_holds_arm(simulation):
    model, data, io = simulation
    commands = deploy.Commands(io, data, [0.3, 0, 0.2], None, 0.04, 42)
    mapper = GamepadCommands(commands)
    assert not commands.snapshot()[:3].any()
    state = PadState(enable=True, left_y=-1, left_x=0.5, right_y=-1, right_x=-1, dpad_y=-1, right_trigger=1)
    for _ in range(200):
        mapper.update(state, 0.02)
    value = commands.snapshot()
    np.testing.assert_allclose(value[:3], [0.6, 0, -0.3])
    np.testing.assert_allclose(value[3:6], [0.49, 0.02, 0.73])
    assert value[10] == pytest.approx(0.08)
    mapper.update(PadState(right_y=1, left_y=-1), 0.02)
    stopped = commands.snapshot()
    np.testing.assert_allclose(stopped[:3], 0)
    np.testing.assert_array_equal(stopped[3:], value[3:])
    mapper.update(PadState(enable=True, stop=True, left_y=-1), 0.02)
    np.testing.assert_allclose(commands.snapshot()[:3], 0)


def test_gamepad_orientation_limits_home_and_reset(simulation):
    model, data, io = simulation
    io.mode = "wbc"
    commands = deploy.Commands(io, data, [0, 0, 0], None, 0.04, 42)
    mapper = GamepadCommands(commands)
    for _ in range(200):
        mapper.update(PadState(enable=True, orientation=True, right_x=1, right_y=-1, dpad_x=-1,
                               dpad_y=1, left_trigger=1), 0.02)
    np.testing.assert_allclose(mapper.rpy, [0.1, 0.1, 0.1])
    value = commands.snapshot()
    assert np.linalg.norm(value[6:10]) == pytest.approx(1)
    assert value[5] == pytest.approx(1.1)
    assert value[10] == pytest.approx(0)
    mapper.update(PadState(home=True), 0.02)
    np.testing.assert_allclose(commands.snapshot(), commands.default)
    np.testing.assert_allclose(mapper.rpy, 0)
    mapper.update(PadState(reset=True), 0.02)
    assert commands.reset_requested
    commands.reset_requested = False
    mapper.update(PadState(reset=True), 0.02)
    assert not commands.reset_requested  # one reset per button press
    mapper.update(PadState(), 0.02)
    mapper.update(PadState(reset=True), 0.02)
    assert commands.reset_requested
    with pytest.raises(ValueError):
        mapper.update(PadState(left_x=float("nan")), 0.02)


def fake_pad_reader(packets):
    reader = GamepadDevice.__new__(GamepadDevice)
    reader.deadzone = 0.12
    reader._sync_lost = False
    reader.evdev = SimpleNamespace(ecodes=SimpleNamespace(EV_SYN=0, EV_KEY=1, EV_ABS=3, SYN_REPORT=0, SYN_DROPPED=3))
    info = lambda low, high: SimpleNamespace(min=low, max=high, value=0)
    reader.axis_info = {code: info(-32768, 32767) for code in (0, 1, 3, 4)}
    reader.axis_info.update({2: info(0, 255), 5: info(0, 255), 16: info(-1, 1), 17: info(-1, 1)})
    reader.values = {code: 0 for code in reader.axis_info}
    reader.buttons = set()
    queue = iter(packets)

    def read():
        packet = next(queue, None)
        if packet is None:
            raise BlockingIOError()
        return packet

    reader.device = SimpleNamespace(read=read, path="/dev/input/test_gamepad")
    return reader


def test_gamepad_event_decode_deadzone_and_button_release():
    event = lambda type, code, value: SimpleNamespace(type=type, code=code, value=value)
    reader = fake_pad_reader([[event(3, 1, -32768), event(3, 0, 100), event(3, 5, 255), event(1, 310, 1)]])
    state = reader.poll()
    assert state.enable and state.left_y == -1 and state.right_trigger == 1
    assert state.left_x == 0  # actual device's centering noise remains in the deadzone
    queue = iter([[event(1, 310, 0)]])

    def read_once():
        result = next(queue, None)
        if result is None:
            raise BlockingIOError()
        return result

    reader.device.read = read_once
    assert not reader.poll().enable


def test_gamepad_disconnect_and_overflow_resync():
    reader = fake_pad_reader([])

    def disconnected():
        raise OSError(errno.ENODEV, "device removed")

    reader.device.read = disconnected
    with pytest.raises(GamepadDisconnected):
        reader.poll()
    event = lambda type, code, value: SimpleNamespace(type=type, code=code, value=value)
    reader = fake_pad_reader([[event(0, 3, 0), event(1, 310, 1), event(0, 0, 0)]])
    reader.device.active_keys = lambda: []
    reader.device.absinfo = lambda code: SimpleNamespace(value=0)
    assert not reader.poll().enable  # incomplete pre-sync button event must be ignored
    assert not reader._sync_lost


def test_gamepad_and_random_commands_are_mutually_exclusive():
    with pytest.raises(SystemExit):
        deploy.parser().parse_args(["--gamepad", "--random-commands"])


def test_viewer_cleanup_joins_render_thread_even_when_interrupted(monkeypatch):
    calls = []
    handle = SimpleNamespace(close=lambda: calls.append("close"))
    fake_viewer = SimpleNamespace(launch_passive=lambda *args, **kwargs: handle)
    monkeypatch.setitem(sys.modules, "mujoco.viewer", fake_viewer)
    monkeypatch.setattr(deploy.mujoco, "viewer", fake_viewer, raising=False)
    class RenderThread:
        name = "Thread-1 (_launch_internal)"

        def join(self, timeout):
            calls.append("join")

        def is_alive(self):
            return False

    thread = RenderThread()
    threads = iter([[], [thread]])
    monkeypatch.setattr(deploy.threading, "enumerate", lambda: next(threads))
    with pytest.raises(KeyboardInterrupt):
        with deploy.managed_passive_viewer(None, None, None):
            raise KeyboardInterrupt
    assert calls == ["close", "join"]


def quality_fixture():
    return dict(time=2.0, force_z=np.full((6, 4), 100.), clearance=np.zeros((6, 4)),
                slip_xy=np.zeros((6, 4, 2)), wheel_speed=np.zeros((6, 4)), wheel_acc=np.zeros((6, 4)),
                wheel_target_rate=np.zeros((6, 4)), linear_error=np.zeros(6), yaw_error=np.zeros(6),
                tcp_error=np.zeros(6), orientation_error=np.zeros(6), gripper_error=np.zeros(6))


def test_surface_force_contacts_do_not_use_flat_origin_clearance():
    sys.path.insert(0,str(ROOT/'scripts'))
    from wf_quality import QualityReport
    sample=quality_fixture();sample['clearance'][:]=.03
    sample['wheel_speed'][:,0]=1.
    flat=QualityReport(force_window_s=.02);flat.add(**sample)
    surface=QualityReport(force_window_s=.02,surface_contacts=True);surface.add(**sample)
    assert flat.summarize()['metrics']['min_wheel_contact_fraction']==0.
    assert surface.summarize()['metrics']['min_wheel_contact_fraction']==1.
    assert surface.summarize()['metrics']['max_env_airborne_spin_time_rms_rad_s']==0.


def test_physical_acceptance_rejects_one_airborne_spinning_wheel():
    sys.path.insert(0, str(ROOT / "scripts"))
    from wf_quality import QualityReport

    sample = quality_fixture()
    good = QualityReport(force_window_s=.02); good.add(**sample)
    assert good.summarize()["passed"]
    sample["force_z"][:, 2] = 0
    sample["clearance"][:, 2] = .013
    sample["wheel_speed"][:, 2] = -12
    bad = QualityReport(force_window_s=.02); bad.add(**sample)
    result = bad.summarize()
    assert not result["passed"]
    for gate in ("contacts", "four_wheels", "no_air_spin", "standstill"):
        assert not result["gates"][gate]


def test_physical_acceptance_also_requires_tracking_and_survival():
    sys.path.insert(0, str(ROOT / "scripts"))
    from wf_quality import QualityReport

    sample = quality_fixture()
    sample["linear_error"][1] = .2
    report = QualityReport(force_window_s=.02); report.add(**sample)
    assert not report.summarize()["gates"]["velocity"]
    report.terminations = 1
    assert not report.summarize()["gates"]["no_termination"]
    with pytest.raises(ValueError, match="Non-finite"):
        report.add(**(sample | {"tcp_error": np.full(6, np.nan)}))


def test_cycle_force_retains_instantaneous_diagnostics_and_rejects_geometric_lift():
    sys.path.insert(0, str(ROOT / "scripts"))
    from wf_quality import QualityReport, QUALITY_PROTOCOL
    sample = quality_fixture()
    # One zero-force 5ms substep followed by three loaded substeps can
    # produce a loaded control cycle while the instantaneous force is zero.
    sample["force_z"][:] = 75.
    sample["instantaneous_force_z"] = np.zeros((6, 4))
    sample["clearance"][:] = .0001
    report = QualityReport(force_window_s=.02); report.add(**sample)
    result = report.summarize()
    assert result["passed"] and result["evaluation_protocol"] == QUALITY_PROTOCOL
    assert result["instantaneous_contact_diagnostics"]["min_wheel_contact_fraction"] == 0.
    sample["clearance"][:, 2] = .013
    lifted = QualityReport(force_window_s=.02); lifted.add(**sample)
    assert not lifted.summarize()["gates"]["contacts"]
    sample["clearance"][:] = 0.
    sample["force_z"][:, 2] = 0.
    unloaded = QualityReport(force_window_s=.02); unloaded.add(**sample)
    assert not unloaded.summarize()["gates"]["contacts"]


def test_approval_rejects_mixed_or_instantaneous_force_protocol(tmp_path, monkeypatch):
    import json
    sys.path.insert(0, str(ROOT / "scripts"))
    import train_wf_sequence as sequence
    from wf_quality import QualityReport
    monkeypatch.setattr(sequence, "BASE", tmp_path / "sequence")
    workflow = sequence.Sequence(SimpleNamespace(target_speed=1.))
    quality = QualityReport(); quality.add(**quality_fixture())
    path = tmp_path / "instantaneous.json"; path.write_text(json.dumps(quality.summarize()))
    reports = {key: str(path) for key in ["isaac", "mujoco", "isaac_negative_yaw", "mujoco_negative_yaw"]}
    with pytest.raises(RuntimeError, match="same 20ms"):
        workflow.approve_stage({}, tmp_path / "model.pt", reports)
    assert not (sequence.BASE / "approved_flat.json").exists()


def test_gamepad_uses_checkpoint_velocity_limits(simulation):
    _, data, io = simulation
    commands = deploy.Commands(io, data, [0, 0, 0], None, .04, 42, velocity_limits=(1.0, .6))
    GamepadCommands(commands).update(PadState(enable=True, left_y=-1, left_x=-1), .02)
    np.testing.assert_allclose(commands.snapshot()[:3], [1, 0, .6])


def test_approved_checkpoint_selection_fails_closed(tmp_path, monkeypatch):
    import json

    monkeypatch.setattr(deploy, "ROOT", tmp_path)
    directory = tmp_path / "logs/wf_training_sequence"
    directory.mkdir(parents=True)
    checkpoint = tmp_path / "model_500.pt"
    checkpoint.write_bytes(b"fixture")
    manifest = directory / "approved_flat.json"
    manifest.write_text(json.dumps(dict(mode="flat", checkpoint=str(checkpoint))))
    assert deploy.find_checkpoint("flat") == checkpoint
    manifest.write_text(json.dumps(dict(mode="flat", checkpoint=str(checkpoint), status="revoked")))
    with pytest.raises(ValueError, match="Invalid approved"):
        deploy.find_checkpoint("flat")
    manifest.write_text(json.dumps(dict(mode="flat", checkpoint=str(checkpoint))))
    checkpoint.unlink()
    with pytest.raises(ValueError, match="Invalid approved"):
        deploy.find_checkpoint("flat")


def test_failed_stage_never_publishes_or_starts_next_stage(tmp_path, monkeypatch):
    sys.path.insert(0, str(ROOT / "scripts"))
    import train_wf_sequence as sequence

    monkeypatch.setattr(sequence, "ROOT", tmp_path)
    monkeypatch.setattr(sequence, "BASE", tmp_path / "sequence")
    args = SimpleNamespace(target_speed=1., chunk_iterations=500, num_envs=16)
    workflow = sequence.Sequence(args)

    def execute(command, log_path, isaac):
        experiment = command[command.index("--experiment_name") + 1]
        tag = command[command.index("--run_name") + 1]
        run = tmp_path / "logs/rsl_rl" / experiment / f"2026-10-29_{tag}"
        run.mkdir(parents=True)
        (run / "model_499.pt").write_bytes(b"fixture")
        log_path.write_text("fixture training completed\n")
        return 0

    monkeypatch.setattr(workflow, "execute", execute)
    monkeypatch.setattr(workflow, "evaluate", lambda *args: (False, {"isaac": "rejected", "mujoco": "rejected"}))
    with pytest.raises(RuntimeError, match="did not meet physical acceptance"):
        workflow.stage("flat", "stable", .2, None, 500, 500)
    assert workflow.state["stages"][0]["status"] == "rejected"
    assert len(workflow.state["stages"]) == 1
    assert not (sequence.BASE / "approved_flat.json").exists()


def test_training_profiles_and_play_preserve_speed_and_tcp_frame(tmp_path):
    from copy import deepcopy
    sys.path.insert(0, str(ROOT / "scripts/rsl_rl"))
    import yaml
    from wf_training import configure_stage, configure_play_ranges, validate_checkpoint_frame, configure_transfer_profile

    cfg = SimpleNamespace(rewards=SimpleNamespace(
        track_lin_vel_xy_exp=SimpleNamespace(params={}), track_ang_vel_z_exp=SimpleNamespace(params={}),
        tcp_position=SimpleNamespace(params={}), leg_posture=SimpleNamespace(weight=-.2),
        tcp_orientation=SimpleNamespace(weight=-.5), gripper_opening=SimpleNamespace(params={}),
        wheel_slip=SimpleNamespace(weight=-3.),
    ), commands=SimpleNamespace(
        base_velocity=SimpleNamespace(ranges=SimpleNamespace(), rel_standing_envs=0),
        ee_pose=SimpleNamespace(world_height=False),
    ))
    wbc_cfg = deepcopy(cfg)
    assert configure_stage(cfg, "WF-ARM-TBOT-Flat", "stable", .2) == pytest.approx(.2)
    assert cfg.rewards.leg_posture.weight == -.8
    configure_stage(wbc_cfg, "WF-ARM-TBOT-WBC", "wbc", .2, yaw_limit=.2)
    assert wbc_cfg.rewards.leg_posture.weight == -.2
    configure_stage(wbc_cfg, "WF-ARM-TBOT-WBC", "wbc", .4, yaw_limit=.2)
    configure_transfer_profile(wbc_cfg, "WF-ARM-TBOT-WBC", "wbc")
    assert wbc_cfg.rewards.leg_posture.weight == -.8
    assert wbc_cfg.rewards.wheel_slip.weight == -5.
    assert cfg.rewards.wheel_slip.weight == -3.
    with pytest.raises(ValueError, match="requires the WBC"):
        configure_transfer_profile(cfg, "WF-ARM-TBOT-Flat", "stable")
    assert cfg.commands.base_velocity.ranges.lin_vel_x == (-.2, .2)
    assert cfg.rewards.track_lin_vel_xy_exp.params["std"] == pytest.approx(.15)
    assert cfg.rewards.track_ang_vel_z_exp.weight == 3.
    assert cfg.rewards.tcp_position.params["std"] == .1
    assert cfg.rewards.tcp_orientation.weight == -2.
    assert cfg.rewards.gripper_opening.params["std"] == .01
    assert configure_stage(cfg, "WF-ARM-TBOT-Flat", "speed", 1.) == pytest.approx(.6)
    assert cfg.commands.base_velocity.ranges.lin_vel_x == (-1, 1)
    assert configure_stage(cfg, "WF-ARM-TBOT-Flat", "speed", 1., yaw_limit=.2) == pytest.approx(.2)
    assert cfg.commands.base_velocity.ranges.ang_vel_z == (-.2, .2)
    with pytest.raises(ValueError, match="yaw limit"):
        configure_stage(cfg, "WF-ARM-TBOT-Flat", "speed", 1., yaw_limit=.7)
    with pytest.raises(ValueError):
        configure_stage(cfg, "WF-ARM-TBOT-Flat", "wbc", .2)
    with pytest.raises(ValueError):
        configure_stage(cfg, "WF-ARM-TBOT-Flat", "stable", .6)
    params = tmp_path / "params"
    params.mkdir()
    saved = dict(commands=dict(ee_pose=dict(world_height=False), base_velocity=dict(
        ranges=dict(lin_vel_x=(-.4, .4), lin_vel_y=(0., 0.), ang_vel_z=(-.3, .3)))))
    path = params / "env.yaml"
    path.write_text(yaml.dump(saved))
    configure_play_ranges(cfg, tmp_path / "model_500.pt")
    validate_checkpoint_frame(cfg, tmp_path / "model_500.pt")
    assert cfg.commands.base_velocity.ranges.lin_vel_x == (-.4, .4)
    cfg.commands.ee_pose.world_height = True
    with pytest.raises(ValueError, match="different TCP height frames"):
        configure_play_ranges(cfg, tmp_path / "model_500.pt")
    with pytest.raises(ValueError, match="initialization checkpoint"):
        validate_checkpoint_frame(cfg, tmp_path / "model_500.pt")


def test_persistent_training_rolls_back_and_requires_both_physical_reports(tmp_path, monkeypatch):
    import json
    sys.path.insert(0, str(ROOT / "scripts"))
    import train_wf_sequence as sequence
    from wf_quality import QualityReport

    monkeypatch.setattr(sequence, "ROOT", tmp_path)
    monkeypatch.setattr(sequence, "BASE", tmp_path / "sequence")
    args = SimpleNamespace(target_speed=1., chunk_iterations=500, num_envs=16, keep_training=True)
    workflow = sequence.Sequence(args)
    trained = []

    def execute(command, log_path, isaac):
        previous = command[command.index("--wf_init_checkpoint") + 1] if "--wf_init_checkpoint" in command else None
        trained.append((previous, command[command.index("--seed") + 1]))
        start = int(Path(previous).stem.split("_")[-1]) if previous else 0
        run = tmp_path / "logs/rsl_rl" / command[command.index("--experiment_name") + 1] / ("timestamp_" + command[command.index("--run_name") + 1])
        run.mkdir(parents=True)
        (run / f"model_{start + 499}.pt").write_bytes(b"fixture")
        log_path.write_text("training completed\n")
        return 0

    evaluated = []

    def evaluate(checkpoint, mode, speed, yaw, label):
        assert not (sequence.BASE / "approved_flat.json").exists()
        evaluated.append(checkpoint)
        good = QualityReport(force_window_s=.02); good.add(**quality_fixture())
        result = good.summarize()
        if len(evaluated) < 3:
            result["passed"] = False
            result["gates"]["contacts"] = False
            result["metrics"]["min_wheel_contact_fraction"] = .9 if len(evaluated) == 1 else .8
        reports = {}
        for backend in ("isaac", "mujoco", "isaac_negative_yaw", "mujoco_negative_yaw"):
            path = workflow.directory / f"{label}_{backend}.json"
            path.write_text(json.dumps(result))
            reports[backend] = str(path)
        return result["passed"], reports

    monkeypatch.setattr(workflow, "execute", execute)
    monkeypatch.setattr(workflow, "evaluate", evaluate)
    approved = workflow.stage("flat", "stable", .2, None, 500, 1000)
    assert trained[2] == (str(evaluated[0]), "43")
    assert approved == evaluated[2]
    assert workflow.state["stages"][0]["iterations"] == 1500
    assert len(workflow.state["stages"][0]["recoveries"]) == 1
    assert json.loads((sequence.BASE / "approved_flat.json").read_text())["checkpoint"] == str(approved)


def test_cuda_failure_watchdog_ends_stuck_cleanup(tmp_path, monkeypatch):
    import subprocess
    import signal
    sys.path.insert(0, str(ROOT / "scripts"))
    import train_wf_sequence as sequence

    monkeypatch.setattr(sequence, "BASE", tmp_path / "sequence")
    workflow = sequence.Sequence(SimpleNamespace(target_speed=1., mujoco_python=sys.executable))
    killed = []

    class StuckProcess:
        pid = 12345

        def __init__(self, command, **options):
            options["stdout"].write("PhysX Internal CUDA error. Simulation cannot continue! Error code 700!\n")
            options["stdout"].flush()

        def wait(self, timeout=None):
            if timeout is not None:
                raise subprocess.TimeoutExpired("simulation", timeout)
            return -9

    monkeypatch.setattr(sequence.subprocess, "Popen", StuckProcess)
    monkeypatch.setattr(sequence.os, "killpg", lambda pid, signum: killed.append((pid, signum)))
    assert workflow.execute(["not-run"], workflow.directory / "fatal.log") == 70
    assert killed == [(12345, signal.SIGKILL)]
    assert workflow.state["last_process_error"] == "PhysX Internal CUDA error"
    assert workflow.state["child_pid"] is None
    assert sequence.process_failure("No Viewport Window to add visualization") is None


def test_persistent_stage_restarts_known_cuda_failure_with_new_log_and_seed(tmp_path, monkeypatch):
    import json
    sys.path.insert(0, str(ROOT / "scripts"))
    import train_wf_sequence as sequence
    from wf_quality import QualityReport

    monkeypatch.setattr(sequence, "ROOT", tmp_path)
    monkeypatch.setattr(sequence, "BASE", tmp_path / "sequence")
    workflow = sequence.Sequence(SimpleNamespace(target_speed=1., chunk_iterations=500, num_envs=16, keep_training=True))
    attempts = []

    def execute(command, log_path, isaac):
        attempts.append((command, log_path))
        if len(attempts) == 1:
            log_path.write_text("PhysX Internal CUDA error\n")
            workflow.state["last_process_error"] = "PhysX Internal CUDA error"
            return 70
        experiment = command[command.index("--experiment_name") + 1]
        tag = command[command.index("--run_name") + 1]
        run = tmp_path / "logs/rsl_rl" / experiment / ("timestamp_" + tag)
        run.mkdir(parents=True)
        (run / "model_499.pt").write_bytes(b"fixture")
        log_path.write_text("completed\n")
        return 0

    quality = QualityReport(force_window_s=.02); quality.add(**quality_fixture())
    reports = {}
    for backend in ("isaac", "mujoco", "isaac_negative_yaw", "mujoco_negative_yaw"):
        path = workflow.directory / f"{backend}.json"
        path.write_text(json.dumps(quality.summarize()))
        reports[backend] = str(path)
    monkeypatch.setattr(workflow, "execute", execute)
    monkeypatch.setattr(workflow, "evaluate", lambda *args: (True, reports))
    workflow.stage("flat", "stable", .2, None, 500, 500)
    assert len(attempts) == 2
    assert attempts[0][1].read_text().startswith("PhysX Internal CUDA error")
    assert attempts[0][1] != attempts[1][1]
    assert attempts[1][0][attempts[1][0].index("--seed") + 1] == "43"
    assert len(workflow.state["stages"][0]["process_restarts"]) == 1


@pytest.mark.parametrize("passed", [True, False])
def test_pretrained_initial_checkpoint_advances_only_after_physical_acceptance(tmp_path, monkeypatch, passed):
    import json
    sys.path.insert(0, str(ROOT / "scripts"))
    import train_wf_sequence as sequence
    from wf_quality import QualityReport

    monkeypatch.setattr(sequence, "ROOT", tmp_path)
    monkeypatch.setattr(sequence, "BASE", tmp_path / "sequence")
    workflow = sequence.Sequence(SimpleNamespace(target_speed=1., chunk_iterations=500, num_envs=16,
                                                keep_training=True, verify_initial=True))
    checkpoint = tmp_path / "model_2000.pt"
    checkpoint.write_bytes(b"previously trained policy")
    quality = QualityReport(force_window_s=.02); quality.add(**quality_fixture())
    result = quality.summarize()
    result["passed"] = passed
    if not passed:
        result["gates"]["contacts"] = False
        result["metrics"]["min_wheel_contact_fraction"] = .9
    reports = {}
    for backend in ("isaac", "mujoco", "isaac_negative_yaw", "mujoco_negative_yaw"):
        path = workflow.directory / f"initial_{backend}.json"
        path.write_text(json.dumps(result)); reports[backend] = str(path)
    monkeypatch.setattr(workflow, "evaluate", lambda *args: (passed, reports))

    def execute(*args, **kwargs):
        raise RuntimeError("Training requested after rejected initial checkpoint")

    monkeypatch.setattr(workflow, "execute", execute)
    if passed:
        assert workflow.stage("flat", "stable", .2, checkpoint, 500, 2000) == checkpoint
        assert (sequence.BASE / "approved_flat.json").exists()
        assert workflow.state["stages"][0]["iterations"] == 0
    else:
        with pytest.raises(RuntimeError, match="Training requested after rejected"):
            workflow.stage("flat", "stable", .2, checkpoint, 500, 2000)
        assert not (sequence.BASE / "approved_flat.json").exists()


def test_support_reserve_profile_records_force_and_rejects_invalid_values():
    sys.path.insert(0, str(ROOT / "scripts/rsl_rl"))
    from wf_training import configure_support_reserve
    cfg = SimpleNamespace(rewards=SimpleNamespace(wheel_load_margin=SimpleNamespace(params={})))
    configure_support_reserve(cfg, 50)
    assert cfg.rewards.wheel_load_margin.params == {"minimum_force": 50.}
    for force in (-1., 0., 5., 101.):
        with pytest.raises(ValueError):
            configure_support_reserve(cfg, force)


def test_negative_yaw_rollout_keeps_linear_tcp_and_gripper_commands():
    sys.path.insert(0, str(ROOT / "scripts"))
    from evaluate_wf import rollout_commands
    args = SimpleNamespace(speed=.4, yaw=.2, mode="flat", seeds=3, mirror_yaw=False)
    positive = rollout_commands(args, 5.)
    args.mirror_yaw = True
    negative = rollout_commands(args, 5.)
    np.testing.assert_array_equal(positive[0][:, :2], negative[0][:, :2])
    np.testing.assert_array_equal(positive[0][:, 2], -negative[0][:, 2])
    assert negative[0][3, 2] == -.2 and negative[0][4, 2] == -.1
    for a, b in zip(positive[1:], negative[1:]):
        np.testing.assert_array_equal(a, b)


def test_wheel_exploration_floor_preserves_other_channels_and_likelihood_gradients():
    sys.path.insert(0, str(ROOT / "scripts/rsl_rl"))
    from wf_policy import wheel_exploration_std
    std = torch.full((2, 23), .075, requires_grad=True)
    actual = wheel_exploration_std(std)
    torch.testing.assert_close(actual[:, 12:16], torch.full((2, 4), .3))
    torch.testing.assert_close(actual[:, :12], std[:, :12])
    torch.testing.assert_close(actual[:, 16:], std[:, 16:])
    actual.sum().backward()
    assert not std.grad[:, 12:16].any()
    assert (std.grad[:, :12] == 1).all() and (std.grad[:, 16:] == 1).all()
    torch.testing.assert_close(wheel_exploration_std(torch.full((2, 23), .5)), torch.full((2, 23), .5))


def test_training_yaw_assistance_preserves_standing_and_translation_and_fades():
    sys.path.insert(0, str(ROOT / "scripts/rsl_rl"))
    sys.path.insert(0, str(ROOT / "scripts"))
    from wf_policy import assisted_wheel_mean
    from train_wf_sequence import yaw_assistance_schedule
    mean = torch.zeros(3, 23, requires_grad=True)
    observation = torch.zeros(3, 273)
    observation[:, 227] = torch.tensor([0., .2, -.2])
    assert assisted_wheel_mean(mean, observation, 0.) is mean
    actual = assisted_wheel_mean(mean, observation, .4)
    basis = mean.new_tensor([-1., 1., -1., 1.])
    torch.testing.assert_close(actual[0], mean[0])
    standing_mean = torch.full((1, 23), .9995)
    torch.testing.assert_close(assisted_wheel_mean(standing_mean, observation[:1], .4), standing_mean)
    torch.testing.assert_close(actual[:, :12], mean[:, :12])
    torch.testing.assert_close(actual[:, 16:], mean[:, 16:])
    torch.testing.assert_close(actual[1, 12:16], .304 * basis)
    torch.testing.assert_close(actual[2, 12:16], -.304 * basis)
    # The helper modifies only yaw; common forward-wheel effort is preserved.
    torch.testing.assert_close(actual[:, 12:16].mean(-1), torch.zeros(3))
    yaw_projection = (actual[1, 12:16] * basis).sum()
    yaw_projection.backward()
    torch.testing.assert_close(mean.grad[1, 12:16], .6 * basis)
    assert [yaw_assistance_schedule(i, .2, True) for i in [0, 500, 1000, 1500, 2000, 8000]] == [.4, .3, .2, .1, 0., 0.]
    assert yaw_assistance_schedule(0, .4, True) == 0.
    assert yaw_assistance_schedule(0, .2, False) == 0.


def test_positive_yaw_acceptance_does_not_hide_negative_yaw_failure(tmp_path, monkeypatch):
    import json
    sys.path.insert(0, str(ROOT / "scripts"))
    import train_wf_sequence as sequence
    from wf_quality import QualityReport
    monkeypatch.setattr(sequence, "BASE", tmp_path / "sequence")
    workflow = sequence.Sequence(SimpleNamespace(target_speed=1., keep_training=True))
    calls = []

    def execute(command, log_path, isaac):
        backend = command[command.index("--backend") + 1]
        mirrored = "--mirror-yaw" in command
        calls.append((backend, mirrored))
        quality = QualityReport(force_window_s=.02); quality.add(**quality_fixture())
        result = quality.summarize()
        rejected = backend == "mujoco" and mirrored
        if rejected:
            result["passed"] = False
            result["gates"]["contacts"] = False
            result["metrics"]["min_wheel_contact_fraction"] = .9
        Path(command[command.index("--report") + 1]).write_text(json.dumps(result))
        log_path.write_text("completed\n")
        return 2 if rejected else 0

    monkeypatch.setattr(workflow, "execute", execute)
    accepted, reports = workflow.evaluate(tmp_path / "model_2000.pt", "flat", .2, .2, "test")
    assert not accepted
    assert set(calls) == {("isaac", False), ("mujoco", False), ("isaac", True), ("mujoco", True)}
    assert set(reports) == {"isaac", "mujoco", "isaac_negative_yaw", "mujoco_negative_yaw"}
    with pytest.raises(RuntimeError, match="both yaw directions"):
        workflow.approve_stage({}, tmp_path / "model.pt", {"isaac": "positive", "mujoco": "positive"})
    assert not (sequence.BASE / "approved_flat.json").exists()


def test_wbc_recovery_inherits_validated_flat_without_retraining(tmp_path, monkeypatch):
    import json
    sys.path.insert(0, str(ROOT / 'scripts'))
    import train_wf_sequence as sequence
    from wf_quality import QualityReport
    base = tmp_path / 'sequence'; base.mkdir()
    monkeypatch.setattr(sequence, 'BASE', base)
    flat = tmp_path / 'model_flat.pt'; flat.write_bytes(b'fixture')
    wbc = tmp_path / 'model_499.pt'; wbc.write_bytes(b'independently trained WBC fixture')
    previous = tmp_path / 'previous'; previous.mkdir()
    history = [dict(id='flat_speed_1.0', mode='flat', status='approved'),
               dict(id='wbc_wbc_0.2', mode='wbc', status='training')]
    (previous / 'status.json').write_text(json.dumps(dict(stages=history)))
    quality = QualityReport(force_window_s=.02); quality.add(**quality_fixture())
    report = tmp_path / 'accepted.json'; report.write_text(json.dumps(quality.summarize()))
    reports = {key: str(report) for key in ['isaac', 'mujoco', 'isaac_negative_yaw', 'mujoco_negative_yaw']}
    approval = dict(status='approved', mode='flat', speed_limit_m_s=1., checkpoint=str(flat),
                    reports=reports, workflow=str(previous))
    manifest = base / 'approved_flat.json'; manifest.write_text(json.dumps(approval))
    workflow = sequence.Sequence(SimpleNamespace(target_speed=1., start_wbc=True, initial_wbc_checkpoint=wbc,
                                                 wbc_max_iterations=10000, curriculum_max_iterations=4000))
    calls = []

    def stage(mode, name, speed, checkpoint, minimum, maximum):
        calls.append((mode, name, speed, checkpoint))
        return tmp_path / f'validated_wbc_{speed}.pt'

    monkeypatch.setattr(workflow, 'stage', stage)
    workflow.run()
    assert len(calls) == 5 and all(c[0] == 'wbc' for c in calls)
    assert calls[0] == ('wbc', 'wbc', .2, wbc)
    assert workflow.state['stages'] == history[:1]
    assert workflow.state['flat_curriculum_complete']
    # A revoked or below-target Flat approval cannot unlock WBC continuation.
    for overrides in [dict(status='revoked'), dict(speed_limit_m_s=.8)]:
        manifest.write_text(json.dumps(approval | overrides))
        with pytest.raises(RuntimeError, match='approved Flat checkpoint at the target speed'):
            workflow.run()


def test_refined_physics_preserves_policy_history_and_gamepad_timing(simulation):
    model, _, _ = simulation
    assert model.opt.timestep == pytest.approx(.00125)
    for dt, expected in [(.00125, 16), (.005, 4), (.000625, 32)]:
        model.opt.timestep = dt
        steps = deploy.policy_decimation(model)
        assert steps == expected and steps * dt == pytest.approx(.02)
    model.opt.timestep = .003
    with pytest.raises(ValueError, match='20ms'):
        deploy.policy_decimation(model)

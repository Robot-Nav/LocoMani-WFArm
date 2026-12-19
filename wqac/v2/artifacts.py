"""V2 checkpoints, robot calibration and deterministic actor export."""

import hashlib
import json
from dataclasses import asdict

from . import FORMAT


def robot_signature():
    from wqac.sim.robot.robot_spec import load_w2_arm_spec

    asset = load_w2_arm_spec()
    paths = [asset.URDF_PATH] + [
        asset.ASSET_DIR / 'config' / name for name in ('robot.json', 'robot_calibration.json', 'operating_limits.json')
    ]
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def load(path):
    import torch

    saved = torch.load(path, map_location='cpu', weights_only=True)
    if saved.get('format') != FORMAT or saved['assets'] != robot_signature():
        raise ValueError('Expected a WQAC V2 checkpoint for the current W2-arm model and calibration')
    return saved


def point_to(path, checkpoint):
    link = path.with_suffix('.link')
    link.unlink(missing_ok=True)
    link.symlink_to(checkpoint.name)
    link.replace(path)


def save(run, iteration, policy, optimizer, config, env, updates):
    import torch

    path = run / f'checkpoint_{iteration:06}.pt'
    pending = path.with_suffix('.tmp')
    torch.save(
        dict(
            format=FORMAT,
            robot='w2-arm',
            assets=robot_signature(),
            iteration=iteration,
            stage=policy.stage if iteration else 'initial',
            frame_size=env.history.shape[-1],
            optimizer_steps=updates,
            training=config,
            settings=asdict(env.cfg),
            observation_size=policy.obs_size,
            critic_size=policy.critic_size,
            action_size=policy.action_size,
            policy=policy.state_dict(),
            optimizer=optimizer.state_dict(),
        ),
        pending,
    )
    pending.replace(path)
    point_to(run / 'latest.pt', path)
    return path


def export(run, checkpoint, env):
    import torch

    from .observations import FIELDS, FrameEncoder
    from .policy import WQACPolicy

    saved = load(checkpoint)
    if saved['stage'] != 'student':
        raise ValueError('Only a student checkpoint can be exported')
    policy = WQACPolicy(saved['observation_size'], saved['critic_size'], saved['frame_size'])
    policy.load_state_dict(saved['policy'])
    actor = torch.jit.script(policy.actor.eval())
    actor.save(str(run / 'actor.pt'))
    encoder = torch.jit.script(FrameEncoder(env.cfg.seconds))
    encoder.save(str(run / 'frame_encoder.pt'))
    history = env.history[:8].cpu()
    frame = env.sensor_frame(env.state)[:8].cpu()
    torch.testing.assert_close(encoder(history, frame), env.encoder(env.history[:8], frame.to(env.device)).cpu())
    model = torch.jit.load(str(run / 'actor.pt'))
    obs = env.observation()[0][:8].cpu()
    torch.testing.assert_close(model(obs), policy.act(obs))
    write_json(
        run / 'actor.json',
        dict(
            format=FORMAT,
            iteration=saved['iteration'],
            stage=saved['stage'],
            target_mode=saved['training']['target_mode'],
            assets=saved['assets'],
            settings=saved['settings'],
            frame=FIELDS,
            history_order='oldest_to_newest',
            observation_size=policy.obs_size,
            action_size=policy.action_size,
            drives=env.drives.metadata(),
            frame_scale=encoder.scale.tolist(),
            initialization='random_mlp',
        ),
    )

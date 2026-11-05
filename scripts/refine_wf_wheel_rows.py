"""Fit only four wheel output rows; preserve all leg, observer and arm tensors."""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'mujoco/deploy/deploy_mujoco/wf_arm_tbot'))
import wf_arm_tbot as deploy


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def features(actor, observations):
    values = []
    last = actor.actor.base.core[-2]
    handle = last.register_forward_pre_hook(lambda module, inputs: values.append(inputs[0].detach()))
    predictions = []
    with torch.no_grad():
        for chunk in observations.split(2048):
            predictions.append(actor(chunk))
    handle.remove()
    hidden = torch.cat(values).double()
    return torch.cat((hidden, torch.ones(len(hidden), 1, dtype=torch.float64)), -1), torch.cat(predictions)


def metrics(prediction, old, stopped):
    return dict(stopped_wheel_target_rms_rad_s=float((prediction[stopped] * 12).square().mean().sqrt()),
                moving_wheel_target_rms_change_rad_s=float(((prediction[~stopped] - old[~stopped]) * 12).square().mean().sqrt()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--replay', type=Path, action='append', required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise ValueError('Use a new immutable output directory')
    torch.set_num_threads(4)
    source = args.checkpoint.resolve()
    actor = deploy.CheckpointActor(source)
    layer = actor.actor.base.core[-2]
    if not isinstance(layer, torch.nn.Linear) or layer.out_features != 23:
        raise ValueError('Expected the shared 23-output body core')
    observations, train_flags, weights, provenance = [], [], [], []
    for file in args.replay:
        metadata = json.loads(file.with_suffix('.metadata.json').read_text())
        if (metadata.get('checkpoint_sha256') != sha(source) or metadata.get('seed') == 42
                or metadata.get('external_observation_dim') != 273):
            raise ValueError(f'Calibration must use this actor and independent training seeds: {file}')
        with np.load(file) as data:
            obs = torch.as_tensor(data['observations'].copy(), dtype=torch.float32)
            ids = torch.as_tensor(data['environment_ids'].copy(), dtype=torch.int64)
        if obs.ndim != 2 or obs.shape[1] != 273 or not torch.isfinite(obs).all():
            raise ValueError('Only finite deployable actor observations are allowed')
        # The last six cases are held out as complete trajectories, not random frames.
        train = ids < int(ids.max()) - 5
        stopped = obs[:, 225:228].abs().amax(-1) < 1e-6
        weight = torch.empty(len(obs), dtype=torch.float64)
        for mask in (train & stopped, train & ~stopped, ~train & stopped, ~train & ~stopped):
            if not mask.any():
                raise ValueError('Every dataset needs stopped/moving held-out and training cases')
            weight[mask] = 1. / int(mask.sum())
        observations.append(obs)
        train_flags.append(train)
        weights.append(weight)
        provenance.append(dict(path=str(file.resolve()), sha256=sha(file), backend=metadata['backend'],
                               seed=metadata['seed'], held_out_environment_ids=sorted(ids[~train].unique().tolist())))
    obs, train, weight = torch.cat(observations), torch.cat(train_flags), torch.cat(weights)
    stopped = obs[:, 225:228].abs().amax(-1) < 1e-6
    design, before = features(actor, obs)
    prior = torch.cat((layer.weight[12:16].detach().double().T, layer.bias[12:16].detach().double()[None]), 0)
    logits = design @ prior
    held = ~train
    baseline = metrics(before[held, 12:16], before[held, 12:16], stopped[held])
    history, choices = [], []
    for stop_weight in (.25, 1., 4.):
        w = weight[train].clone()
        w[stopped[train]] *= stop_weight
        w /= w.sum()
        x, old = design[train], logits[train]
        target = old.clone()
        target[stopped[train]] = 0.
        gram = x.T @ (w[:, None] * x)
        rhs = x.T @ (w[:, None] * (target - old))
        for regularization in (.001, .01, .1, 1.):
            fitted = prior + torch.linalg.solve(gram + regularization * torch.eye(gram.shape[0], dtype=gram.dtype), rhs)
            pred = torch.tanh(design[held] @ fitted).float()
            m = metrics(pred, before[held, 12:16], stopped[held])
            m.update(stop_weight=stop_weight, regularization=regularization)
            history.append(m)
            if (m['moving_wheel_target_rms_change_rad_s'] <= .12
                    and m['stopped_wheel_target_rms_rad_s'] < baseline['stopped_wheel_target_rms_rad_s'] * .7):
                choices.append((m['stopped_wheel_target_rms_rad_s'] + m['moving_wheel_target_rms_change_rad_s'] * 2., fitted, m))
    result = dict(status='offline_diagnostic_only_not_approved', checkpoint=str(source), checkpoint_sha256=sha(source),
                  provenance=provenance, baseline=baseline, search=history, training_rows=int(train.sum()),
                  heldout_rows=int(held.sum()), simulator_labels_used=False, runtime_override=False,
                  actor_input_dim=273, automatic_deployment=False)
    args.output.mkdir(parents=True)
    if not choices:
        result.update(status='offline_correction_rejected', reason='No fit met held-out motion retention and stationary improvement bounds')
        (args.output / 'diagnostic.json').write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps(result), flush=True)
        return
    _, fitted, chosen = min(choices, key=lambda item: item[0])
    with torch.no_grad():
        layer.weight[12:16].copy_(fitted[:-1].T.float())
        layer.bias[12:16].copy_(fitted[-1].float())
    with torch.no_grad():
        after = torch.cat([actor(chunk) for chunk in obs.split(2048)])
    untouched = torch.cat((after[:, :12] - before[:, :12], after[:, 16:] - before[:, 16:]), -1)
    if untouched.abs().max() != 0:
        raise RuntimeError('Leg or arm predictions changed during wheel-only fit')
    checkpoint = torch.load(source, map_location='cpu', weights_only=True)
    original = {k: v.clone() for k, v in checkpoint['model_state_dict'].items()}
    for key in ('weight', 'bias'):
        checkpoint['model_state_dict'][f'actor.base.core.6.{key}'][12:16] = getattr(layer, key).detach()[12:16]
    changed = [k for k in original if not torch.equal(original[k], checkpoint['model_state_dict'][k])]
    if set(changed) != {'actor.base.core.6.weight', 'actor.base.core.6.bias'}:
        raise RuntimeError(f'Unexpected checkpoint changes: {changed}')
    checkpoint.update(iter=0, infos=None)
    shutil.copytree(source.parent / 'params', args.output / 'params')
    (args.output / 'params/env.pkl').unlink(missing_ok=True)
    torch.save(checkpoint, args.output / 'model_0.pt')
    result.update(status='wheel_only_initialization_requires_physics_not_approved', chosen=chosen,
                  exact_leg_and_arm_max_abs_change=0., changed_checkpoint_tensors=changed,
                  optimizer_must_reset=True, target_checkpoint=str((args.output / 'model_0.pt').resolve()))
    (args.output / 'diagnostic.json').write_text(json.dumps(result, indent=2) + '\n')
    restored = deploy.CheckpointActor(args.output / 'model_0.pt')
    with torch.no_grad():
        if not torch.equal(restored(obs[:2048]), after[:2048]):
            raise RuntimeError('Saved checkpoint differs from the fitted actor')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()

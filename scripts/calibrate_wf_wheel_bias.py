"""Bounded physical calibration of four learned wheel output biases.

This produces diagnostic candidates only. No actuator override or command
switch is installed, and the normal whole-robot checks remain mandatory.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]


def residual(trace):
    data = np.load(trace)
    selected = np.isin(np.arange(data['wheel_speed'].shape[1]) % 6, [0, 5])
    values = []
    for start, end in [(2, 4), (4, 8), (8, 12), (12, 16), (16, 20), (20, 24)]:
        keep = (data['time'] >= start) & (data['time'] < end)
        wheels = data['wheel_speed'][keep][:, selected].mean(0) / .05
        velocity = data['base_velocity_xy_yaw'][keep][:, selected].mean(0) / .005
        values.append(np.concatenate([wheels, velocity], axis=-1).ravel())
    return np.concatenate(values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--epsilon', type=float, default=.005)
    parser.add_argument('--base-home-only',action='store_true',help='Component calibration with the arm normally commanded home, never a whole-robot approval')
    parser.add_argument('--seed',type=int,default=73153,help='Independent training seed; acceptance remains on separate seeds')
    parser.add_argument('--seeds',type=int,default=2)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError('Use a new immutable calibration directory')
    if not 0 < args.epsilon <= .02:
        raise ValueError('Finite differences must be small')
    if args.seed==42 or args.seeds<1:raise ValueError('Calibration needs an independent training seed and at least one initial state')
    torch.set_num_threads(1)
    args.output.mkdir(parents=True)
    original = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    keys = [key for key, value in original['model_state_dict'].items()
            if key.startswith('actor.base.core.') and key.endswith('.bias') and value.shape == (23,)]
    if len(keys) != 1:
        raise ValueError('Expected one learned 23-output body layer')
    key = keys[0]

    def probe(name, delta):
        folder = args.output / name
        folder.mkdir()
        shutil.copytree(args.checkpoint.parent / 'params', folder / 'params')
        checkpoint = copy.deepcopy(original)
        checkpoint['model_state_dict'][key][12:16] += torch.as_tensor(delta, dtype=torch.float32)
        checkpoint['iter'], checkpoint['infos'] = 0, None
        torch.save(checkpoint, folder / 'model_0.pt')
        provenance = dict(source_checkpoint=str(args.checkpoint.resolve()), output_bias_delta=list(delta),
                          diagnostic_only=True, runtime_action_override=False,
                          arm_and_leg_output_parameters_unchanged=True, automatic_deployment=False)
        (folder / 'calibration.json').write_text(json.dumps(provenance, indent=2) + '\n')
        marker=args.checkpoint.parent/'workspace_supervised.json'
        if marker.exists():
            metadata=json.loads(marker.read_text());metadata.pop('mean_action_preservation_max_abs',None)
            metadata.update(status='wheel_bias_calibration_initialization_only_not_approved',
                optimizer_must_reset=True,automatic_deployment=False,wheel_bias_calibration=provenance)
            (folder/'workspace_supervised.json').write_text(json.dumps(metadata,indent=2)+'\n')
        command = [sys.executable, str(ROOT / 'scripts/evaluate_wf_workspace.py'),
                   '--backend', 'mujoco', '--checkpoint', str(folder / 'model_0.pt'),
                   '--mode', 'wbc', '--speed', '1.0', '--yaw', '.2', '--seeds', str(args.seeds),
                   '--seed', str(args.seed), '--free-contacts', '--lateral-speed', '.1',
                   '--duration', '24', '--device', 'cpu', '--report', str(folder / 'probe.json'),
                   '--trace', str(folder / 'probe_trace.npz')]
        if args.base_home_only:command.append('--base-home-only')
        with (folder / 'probe.log').open('w') as log:
            result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode not in [0, 2]:
            raise RuntimeError(f'Incomplete physical probe: {folder}')
        report = json.loads((folder / 'probe.json').read_text())
        report.update(diagnostic_only=True, diagnostic_reason='Two-state output-bias calibration only')
        (folder / 'probe.json').write_text(json.dumps(report, indent=2) + '\n')
        vector = residual(folder / 'probe_trace.npz')
        print(json.dumps(dict(probe=name, normalized_residual_rms=float(np.sqrt(np.mean(vector**2))),
                              metrics=report['metrics'])), flush=True)
        return vector

    baseline = probe('baseline', np.zeros(4))
    deltas = np.eye(4) * args.epsilon
    with ThreadPoolExecutor(max_workers=2) as executor:
        perturbed = list(executor.map(lambda item: probe(f'axis_{item[0]}', item[1]), enumerate(deltas)))
    jacobian = np.stack([(value - baseline) / args.epsilon for value in perturbed], axis=1)
    # Small damping and a trust region avoid extrapolating beyond the probes.
    damping = .01 * np.linalg.norm(jacobian, axis=0).mean() ** 2
    delta = np.linalg.solve(jacobian.T @ jacobian + damping * np.eye(4), -jacobian.T @ baseline)
    trust_region=min(.015,3*args.epsilon)
    delta = np.clip(delta, -trust_region, trust_region)
    candidate = probe('least_squares', delta)
    report = dict(status='diagnostic_finished', source_checkpoint=str(args.checkpoint.resolve()),
                  baseline_normalized_residual_rms=float(np.sqrt(np.mean(baseline**2))),
                  candidate_normalized_residual_rms=float(np.sqrt(np.mean(candidate**2))),
                  output_bias_delta=delta.tolist(), epsilon=args.epsilon,
                  training_seed=args.seed,seeds=args.seeds,base_home_only=args.base_home_only,
                  output_bias_trust_region=trust_region,
                  diagnostic_only=True, automatic_deployment=False,
                  complete_physical_acceptance_required=True)
    (args.output / 'status.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()

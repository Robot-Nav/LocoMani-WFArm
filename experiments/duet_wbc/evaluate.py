"""Prepared for a later explicit validation request; not executed during setup."""
import argparse
from datetime import datetime
import json
from pathlib import Path

from .config import ROOT, VERSION, TaskConfig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--episodes', type=int, default=18)
    parser.add_argument('--seed', type=int, default=51003)
    parser.add_argument('--operation', choices=['mixed', 'stationary', 'mobile'], default='mixed')
    parser.add_argument('--mode', choices=['policy', 'no_body_guidance', 'no_reposition'], default='policy')
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error('episodes must be positive')
    import numpy as np
    import torch
    from .environment import BatchEnvironment
    from .policy import CooperativeController
    from .ppo import tensor
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    if saved.get('version') != VERSION or saved['task']['stage'] != 'cooperative':
        raise ValueError('Expected this framework\'s cooperative-stage checkpoint')
    overrides = dict(seed=args.seed)
    if args.operation != 'mixed':
        overrides['mobile_probability'] = 1. if args.operation == 'mobile' else 0.
    task = TaskConfig(**dict(saved['task'], **overrides))
    directory = ROOT/'outputs/duet_wbc'/datetime.now().strftime(f'%Y-%m-%d_%H-%M-%S_{args.mode}_{args.operation}')
    directory.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    controller = CooperativeController(tuple(saved['ppo']['hidden']))
    controller.load_state_dict(saved['model'], strict=True); controller.eval()
    batch = BatchEnvironment(1, task, directory/'scene')
    env = batch.envs[0]
    results = []
    with torch.inference_mode():
        for episode in range(args.episodes):
            env.rng = np.random.default_rng(args.seed+episode)
            obs = env.reset()
            rows = []
            while True:
                c = tensor(obs['critic'][None], 'cpu')
                coord = controller.coordinator.sample(tensor(obs['coordinator'][None], 'cpu'), c,
                                                     update_statistics=False, deterministic=True)
                action = coord['action'][0].numpy().copy()
                if args.mode == 'no_body_guidance':
                    action[7:] = 0.
                elif args.mode == 'no_reposition':
                    action[10:] = 0.
                body_observation, _ = env.prepare_body(action)
                body = controller.body.sample(tensor(body_observation[None], 'cpu'), c,
                                              update_statistics=False, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(body['action'][0].numpy())
                info['time_s'] = env.time
                rows.append(info)
                if terminated or truncated:
                    break
            active = [r for r in rows if r['active_mask']]
            category = {}
            for kind in ('near', 'high', 'low', 'side'):
                selected = [r for r in active if r['goal_kind'] == kind]
                if selected:
                    category[kind] = dict(
                        samples=len(selected), tcp_rms_m=float(np.sqrt(np.mean([r['tcp_error_m']**2 for r in selected]))),
                        orientation_rms_rad=float(np.sqrt(np.mean([r['orientation_error_rad']**2 for r in selected]))),
                        mean_abs_roll_pitch_rad=np.mean([[abs(r['roll_rad']), abs(r['pitch_rad'])] for r in selected], axis=0).tolist(),
                        height_deviation_rms_m=float(np.sqrt(np.mean([(r['height_m']-task.nominal_height)**2 for r in selected]))),
                        mean_support_fraction=float(np.mean([r['support_fraction'] for r in selected])),
                        velocity_error_rms_m_s=float(np.sqrt(np.mean([r['linear_error_m_s']**2 for r in selected]))),
                        max_drift_m=max(r['drift_m'] for r in selected))
            result = dict(episode=episode, failed=rows[-1]['termination'],
                          operation_mode=rows[-1]['operation_mode'],
                          arrived=bool(active), by_target_category=category)
            results.append(result)
            (directory/f'trace_{episode:03d}.json').write_text(json.dumps(rows, indent=2)+'\n')
    report = dict(version=VERSION, checkpoint=str(args.checkpoint), ablation=args.mode, operation=args.operation,
                  result_status='measurement_only_no_acceptance_claim', episodes=results,
                  note='Compare paired seeds across all three modes; demonstrate a task benefit, not merely visible tilting.')
    (directory/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    print(directory/'report.json')


if __name__ == '__main__':
    main()

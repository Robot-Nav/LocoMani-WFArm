"""Explicit-budget entry point. It has not been executed or validated.

Future use:
  python -m experiments.duet_wbc.train --stage locomotion --iterations N
  python -m experiments.duet_wbc.train --stage cooperative --iterations N \
      --stage1-checkpoint logs/duet_wbc/NEW_STAGE1/checkpoint_final.pt
"""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import random
import shutil

from .config import ROOT, VERSION, TaskConfig, PPOConfig


def protected_fingerprints():
    """Read only; never rewrite protected files or repair them automatically."""
    manifest = Path(__file__).with_name('protected_files.sha256.json')
    names = json.loads(manifest.read_text())
    return {name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in names}


def output_directory(requested, stage):
    root = (ROOT/'logs/duet_wbc').resolve()
    path = (requested or root/datetime.now().strftime(f'%Y-%m-%d_%H-%M-%S_{stage}')).resolve()
    if not path.is_relative_to(root):
        raise ValueError('New training output must stay inside logs/duet_wbc/')
    path.mkdir(parents=True, exist_ok=False)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['locomotion', 'cooperative'], required=True)
    parser.add_argument('--iterations', type=int, required=True, help='An explicit finite budget is required')
    parser.add_argument('--num-envs', type=int, default=8, help='Sequential CPU MuJoCo reference environments')
    parser.add_argument('--device', default='cpu', help='PyTorch device; simulation stays on CPU')
    parser.add_argument('--seed', type=int, default=41003)
    parser.add_argument('--stage1-checkpoint', type=Path)
    parser.add_argument('--run-directory', type=Path)
    args = parser.parse_args()
    if args.iterations < 1 or args.num_envs < 1:
        parser.error('iterations and num-envs must be positive')
    if (args.stage == 'cooperative') != bool(args.stage1_checkpoint):
        parser.error('Only cooperative training requires --stage1-checkpoint from THIS framework')
    # Heavy imports and simulator construction happen only in an explicit call.
    import torch
    import numpy as np
    from .environment import BatchEnvironment
    from .policy import CooperativeController
    from .ppo import CooperativePPO
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    task = TaskConfig(stage=args.stage, seed=args.seed)
    config = PPOConfig()
    guard = protected_fingerprints()
    directory = output_directory(args.run_directory, args.stage)
    try:
        source = directory/'source'; source.mkdir()
        for path in Path(__file__).parent.glob('*.py'):
            shutil.copyfile(path, source/path.name)
        metadata = dict(version=VERSION, task=task.to_dict(), ppo=config.to_dict(),
                        backend='new_mujoco_cpu_reference', iterations=args.iterations,
                        num_envs=args.num_envs, stage1_source=str(args.stage1_checkpoint or ''),
                        mature_defaults_changed=False, validation_status='not_qualified')
        (directory/'config.json').write_text(json.dumps(metadata, indent=2)+'\n')
        controller = CooperativeController(config.hidden).to(args.device)
        if args.stage1_checkpoint:
            saved = torch.load(args.stage1_checkpoint, map_location=args.device, weights_only=True)
            if saved.get('version') != VERSION or saved['task']['stage'] != 'locomotion':
                raise ValueError('Requires a new-framework locomotion-stage checkpoint; legacy weights are incompatible')
            if saved['ppo']['hidden'] != config.to_dict()['hidden']:
                raise ValueError('Stage-one architecture differs')
            controller.body.load_state_dict({key.removeprefix('body.'): value for key, value in saved['model'].items()
                                             if key.startswith('body.')}, strict=True)
            metadata['stage1_sha256'] = hashlib.sha256(args.stage1_checkpoint.read_bytes()).hexdigest()
            (directory/'config.json').write_text(json.dumps(metadata, indent=2)+'\n')
        environment = BatchEnvironment(args.num_envs, task, directory/'scene')
        algorithm = CooperativePPO(controller, config, args.device, args.stage)
        with (directory/'progress.jsonl').open('w') as progress:
            for iteration in range(1, args.iterations+1):
                batch, infos = algorithm.collect(environment)
                losses = algorithm.update(batch)
                active = [i for i in infos if i['active_mask']]
                row = dict(iteration=iteration, losses=losses,
                           failure_transitions=sum(i['termination'] for i in infos),
                           manipulation_samples=len(active),
                           tcp_mean_m=float(np.mean([i.get('tcp_error_m', 0.) for i in active])) if active else None)
                progress.write(json.dumps(row)+'\n'); progress.flush()
                print(json.dumps(row), flush=True)
                if iteration % config.save_every == 0 or iteration == args.iterations:
                    payload = dict(version=VERSION, model=controller.state_dict(), task=task.to_dict(),
                                   ppo=config.to_dict(), iteration=iteration,
                                   optimizer={name: value.state_dict() for name, value in algorithm.optimizers.items()})
                    name = 'checkpoint_final.pt' if iteration == args.iterations else f'checkpoint_{iteration}.pt'
                    torch.save(payload, directory/name)
        (directory/'status.json').write_text(json.dumps(dict(status='budget_complete',
            validation_status='not_qualified', final_checkpoint=str(directory/'checkpoint_final.pt')), indent=2)+'\n')
    finally:
        if protected_fingerprints() != guard:
            raise RuntimeError('Protected files changed during this run; no automatic repair or deployment performed')


if __name__ == '__main__':
    main()


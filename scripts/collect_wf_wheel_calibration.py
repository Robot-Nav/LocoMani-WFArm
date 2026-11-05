"""Collect training-only wheel calibration states from an immutable shared actor."""

import sys
import argparse
import hashlib
import os
from pathlib import Path
from types import SimpleNamespace

from train_wf_sequence import ROOT, Sequence, stamp, write_json


class Collection(Sequence):
    def update(self, **fields):
        self.state.update(fields, updated_at=stamp())
        write_json(self.directory / 'status.json', self.state)

    def run(self, checkpoint, seed, lateral_only=False):
        for backend in ('mujoco', 'isaac'):
            for direction in ((0,) if lateral_only else (1, -1)):
                label = f'{backend}_lateral' if lateral_only else f'{backend}_{"positive" if direction == 1 else "negative"}'
                folder = self.directory / label
                folder.mkdir()
                command = [str(ROOT / 'scripts/evaluate_wf_workspace.py'), '--backend', backend,
                           '--checkpoint', str(checkpoint), '--mode', 'wbc', '--speed', '1.0',
                           '--yaw', str(.2 * (direction or 1)), '--seeds', '6',
                           '--seed', str(seed), '--free-contacts', '--collect-velocity-replay',
                           str(folder / 'observations.npz'), '--trace', str(folder / 'trace.npz'),
                           '--report', str(folder / 'report.json'), '--device',
                           'cuda:0' if backend == 'isaac' else 'cpu']
                if lateral_only:command+=['--lateral-speed','.1']
                self.update(activity='collecting_training_states', group=label)
                for retry in range(3):
                    code = self.execute(command, folder / f'collection_try{retry}.log', isaac=backend == 'isaac')
                    if code != 70:
                        break
                if code not in (0, 2) or not (folder / 'observations.npz').is_file():
                    raise RuntimeError(f'Collection failed for {label}: {code}')
                self.state['completed_groups'].append(label)
                self.update()
        self.update(status='training_collection_finished_not_acceptance', activity='finished', finished_at=stamp())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--seed', type=int, default=49158)
    p.add_argument('--lateral-only',action='store_true')
    args = p.parse_args()
    if args.seed == 42:
        raise ValueError('Keep formal evaluation seed separate from calibration data')
    args.output.mkdir(parents=True, exist_ok=False)
    c = Collection.__new__(Collection)
    c.child = None
    c.directory = args.output.resolve()
    c.args = SimpleNamespace(train_python=os.environ.get("WF_TRAIN_PYTHON", sys.executable),
                             mujoco_python=os.environ.get("WF_MUJOCO_PYTHON", sys.executable))
    checkpoint = args.checkpoint.resolve()
    c.state = dict(status='running', workflow_pid=os.getpid(), started_at=stamp(),
                   checkpoint=str(checkpoint), checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                   seed=args.seed, completed_groups=[], training_data_only=True, automatic_deployment=False,
                   simulator_labels_are_not_actor_inputs=True)
    c.update()
    try:
        c.run(checkpoint, args.seed, args.lateral_only)
    except BaseException as e:
        c.update(status='failed_collection', error=str(e))
        raise


if __name__ == '__main__':
    main()

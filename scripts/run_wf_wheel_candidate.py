"""Run one wheel-only offline candidate and six independent physics audits."""

import sys
import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

from train_wf_sequence import ROOT, Sequence, stamp, write_json


class Check(Sequence):
    def update(self,**fields):
        self.state.update(fields,updated_at=stamp())
        write_json(self.directory/'status.json',self.state)

    def run(self,source,replays,steps,stationary_target='zero',pose_only=False):
        target=self.directory/'candidate'
        command=[str(ROOT/'scripts/refine_wf_wheel_network.py'),'--checkpoint',str(source),
                 '--output',str(target),'--steps',str(steps)]
        command+=['--stationary-target',stationary_target]
        if pose_only:command.append('--pose-only-correction')
        for replay in replays:command+=['--replay',str(replay)]
        self.update(activity='offline_wheel_network_training')
        code=self.execute(command,self.directory/'offline_training.log')
        if code or not (target/'diagnostic.json').is_file():raise RuntimeError('Offline wheel training failed')
        fitted=json.loads((target/'diagnostic.json').read_text())
        if not fitted.get('all_original_non_precision_tensors_preserved',fitted.get('exact_inherited_tensor_preservation')) or fitted['exact_leg_and_arm_max_abs_change']!=0:
            raise RuntimeError('Wheel-only candidate changed inherited motor functions')
        checkpoint=target/'model_0.pt'
        self.update(checkpoint=str(checkpoint),offline_metrics=fitted['chosen'])
        for backend,variant in [('mujoco','lateral'),('isaac','lateral'),('mujoco','positive'),
                                ('mujoco','negative'),('isaac','positive'),('isaac','negative')]:
            name=f'{backend}_{variant}';path=self.directory/f'{name}.json'
            command=[str(ROOT/'scripts/evaluate_wf_workspace.py'),'--checkpoint',str(checkpoint),
                     '--backend',backend,'--mode','wbc','--speed','1.0','--yaw','.2','--seeds','6',
                     '--seed','42','--free-contacts','--report',str(path),
                     '--device','cuda:0' if backend=='isaac' else 'cpu']
            if variant=='lateral':command+=['--lateral-speed','.1']
            if variant=='negative':command+=['--mirror-yaw']
            self.update(activity='independent_physics_audits',evaluation_group=name)
            for retry in range(3):
                code=self.execute(command,self.directory/f'{name}_try{retry}.log',isaac=backend=='isaac')
                if code!=70:break
            if code not in (0,2) or not path.is_file():raise RuntimeError(f'Failed physics audit {name}: {code}')
            report=json.loads(path.read_text())
            if report.get('fatal_error') or report.get('diagnostic_only'):raise RuntimeError(f'Incomplete audit {name}')
            self.state['reports'][name]=str(path)
            self.update(last_metrics=report['metrics'])
        passed=all(json.loads(Path(f).read_text())['passed'] for f in self.state['reports'].values())
        self.update(status='offline_candidate_requires_joint_training' if passed else 'candidate_needs_refinement',
                    activity='comparison_finished',nominal_physics_passed=passed,finished_at=stamp())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--replay',type=Path,action='append',required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--steps',type=int,default=6000)
    p.add_argument('--stationary-target',choices=['zero','measured_velocity_cancellation'],default='zero')
    p.add_argument('--pose-only-correction',action='store_true')
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    c=Check.__new__(Check);c.child=None;c.directory=args.output.resolve()
    c.args=SimpleNamespace(train_python=os.environ.get("WF_TRAIN_PYTHON", sys.executable),
                           mujoco_python=os.environ.get("WF_MUJOCO_PYTHON", sys.executable))
    c.state=dict(status='running',workflow_pid=os.getpid(),started_at=stamp(),reports={},
                 automatic_deployment=False,whole_robot_approved=False,
                 simulator_truth_as_actor_input=False,actor_input_dim=273,
                 joint_training_updates=0,offline_gradient_steps_requested=args.steps)
    c.update()
    try:c.run(args.checkpoint.resolve(),[f.resolve() for f in args.replay],args.steps,args.stationary_target,args.pose_only_correction)
    except BaseException as e:
        c.update(status='failed_candidate',error=str(e));raise


if __name__=='__main__':main()

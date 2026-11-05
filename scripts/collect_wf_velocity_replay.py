"""Bounded two-simulator state-observer data collection; never deploys a policy."""
import argparse,json,os,signal,sys
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
from train_wf_sequence import Sequence,write_json,stamp

ROOT=Path(__file__).resolve().parents[1]


class Collection(Sequence):
    def __init__(self,args):
        self.args=args;self.child=None
        self.directory=ROOT/'logs/wf_velocity_estimator'/datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y-%m-%d_%H-%M-%S')
        self.directory.mkdir(parents=True)
        self.state={'status':'running','workflow_pid':os.getpid(),'started_at':stamp(),
            'checkpoint':str(args.checkpoint.resolve()),'datasets':{},'automatic_deployment':False,
            'actor_inputs_include_simulator_truth':False}
        self.update()
    def update(self,**fields):
        self.state.update(fields,updated_at=stamp());write_json(self.directory/'status.json',self.state)
        write_json(self.directory.parent/'latest_status.json',self.state|{'directory':str(self.directory)})
    def run(self):
        jobs=[(backend,variant,22117,'training') for backend in ['isaac','mujoco'] for variant in ['positive','negative','lateral']]
        jobs.append(('mujoco','lateral',42,'validation_only'))
        if (self.args.checkpoint.parent/'model_4250.pt').exists():
            jobs.append(('mujoco','lateral',42,'validation_only_stall'))
        for backend,variant,seed,split in jobs:
            name=f'{backend}_{variant}_{seed}'+('_stall' if split.endswith('_stall') else '')
            dataset=self.directory/f'{name}.npz';report=self.directory/f'{name}.json'
            source=self.args.checkpoint.parent/'model_4250.pt' if split.endswith('_stall') else self.args.checkpoint
            command=[str(ROOT/'scripts/evaluate_wf_workspace.py'),'--backend',backend,'--checkpoint',str(source.resolve()),
                '--mode','wbc','--speed','1.0','--yaw','.2','--seeds','6','--seed',str(seed),'--free-contacts',
                '--collect-velocity-replay',str(dataset),'--report',str(report),'--device','cuda:0' if backend=='isaac' else 'cpu']
            if variant=='negative':command.append('--mirror-yaw')
            if variant=='lateral':command+=['--lateral-speed','.1']
            self.update(activity='collecting_state_estimation_labels',collection=name)
            for attempt in range(4):
                code=self.execute(command,self.directory/f'{name}_try{attempt}.log',isaac=backend=='isaac')
                if code!=70:break
            if code not in [0,2] or not dataset.exists():raise RuntimeError(f'Incomplete velocity dataset: {name}, code={code}')
            metadata=json.loads(dataset.with_suffix('.metadata.json').read_text())
            self.state['datasets'][name]={'path':str(dataset),'split':split,'rows':metadata['rows']};self.update()
        self.update(status='data_ready',activity='waiting_for_observer_pretraining',finished_at=stamp())


def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--train-python',default=os.environ.get("WF_TRAIN_PYTHON", sys.executable))
    p.add_argument('--mujoco-python',default=os.environ.get("WF_MUJOCO_PYTHON", sys.executable));args=p.parse_args();workflow=Collection(args)
    def stop(signum,frame):
        if workflow.child is not None and workflow.child.poll() is None:
            try:os.killpg(workflow.child.pid,signal.SIGKILL)
            except ProcessLookupError:pass
        workflow.update(status='interrupted');raise SystemExit(128+signum)
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    try:workflow.run()
    except Exception as error:workflow.update(status='failed',error=str(error));raise


if __name__=='__main__':main()

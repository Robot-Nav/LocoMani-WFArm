"""Offline MuJoCo expert rollouts for actor distillation, never acceptance.

Freeze the previously accepted base controller and solve arm pose/gravity labels
in the model. Every output explicitly identifies itself as a teacher diagnostic.
Use training seeds separate from the independent acceptance suite.
"""
import argparse,json,sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'mujoco/deploy/deploy_mujoco/wf_arm_tbot'))
import evaluate_wf as ev
import wf_workspace as ws
import wf_arm_tbot as deploy


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--base-checkpoint',type=Path)
    parser.add_argument('--report',type=Path,required=True)
    parser.add_argument('--seeds',type=int,default=9);parser.add_argument('--seed',type=int,default=714)
    parser.add_argument('--speed',type=float,default=.2);parser.add_argument('--negative',action='store_true')
    args0=parser.parse_args()
    source=args0.base_checkpoint or Path(json.loads((ROOT/'logs/wf_training_sequence/approved_wbc.json').read_text())['checkpoint'])
    RealActor,RealIO=deploy.CheckpointActor,deploy.RobotIO
    base=RealActor(source)
    state=SimpleNamespace(case=-1,observations=[],actions=[],heights=[],verticals=[],joints=[],ik_failures=0)
    columns=[]
    for start,width,indices in [(18,20,range(12,18)),(78,24,range(16,22)),(150,23,range(16,22)),(228,7,range(7)),(252,7,range(7))]:
        columns += [start+frame*width+i for frame in range(3) for i in indices]
    original_references=ws.references
    def refs(args,t):
        q,pose=original_references(args,t);state.q=q
        return q,pose
    ws.references=refs
    class IO(RealIO):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs);state.case+=1;state.io=self
        def reset(self,data):
            from workspace_control import WorkspaceControl
            super().reset(data);state.data=data
            state.control=WorkspaceControl(self,data,np.random.default_rng(73))
            limits=self.model.jnt_range[self.joint_ids[16:22]]
            state.control.lower=limits[:,0];state.control.upper=limits[:,1]
    class Teacher(torch.nn.Module):
        def __init__(self,*args,**kwargs):super().__init__()
        def forward(self,obs):
            import mujoco
            canonical=obs.clone();canonical[:,columns]=base.mean[:,columns]
            action=base(canonical)
            q=state.q[state.case].copy();state.control.seed=q.copy()
            if state.control.project(state.data,obs[0,242:249].numpy()):q=state.control.seed.copy()
            else:state.ik_failures+=1
            work=state.control.work;work.qpos[:]=state.data.qpos
            work.qpos[state.io.qadr[16:22]]=q;work.qvel[:]=0
            mujoco.mj_forward(state.io.model,work)
            target=q+work.qfrc_bias[state.io.vadr[16:22]]/80
            action[:,16:22]=torch.tensor((target-state.io.arm_offset)/state.io.arm_scale,dtype=action.dtype)
            action[:,22]=(obs[:,251]+(work.qfrc_bias[state.io.vadr[22]]-work.qfrc_bias[state.io.vadr[23]])/200)/.05-1
            state.observations.append(obs[0].numpy().copy());state.actions.append(action[0].numpy().copy())
            state.joints.append(q.copy());state.heights.append(float(state.data.xpos[state.io.reference_id,2]))
            state.verticals.append(state.data.xmat[state.io.reference_id].reshape(3,3)[2].copy())
            return action
    deploy.CheckpointActor=Teacher;deploy.RobotIO=IO
    args=SimpleNamespace(checkpoint=args0.checkpoint,backend='mujoco',mode='wbc',speed=args0.speed,yaw=.2,
        mirror_yaw=args0.negative,duration=20.,seeds=args0.seeds,seed=args0.seed,device='cpu',
        report=args0.report,trace=None,folded_workspace=True)
    result=ev.evaluate_mujoco(args)
    result.update(evaluation_protocol='diagnostic_teacher_rollout_only',diagnostic_only=True,
        action_source='Offline expert: canonical-context legacy base plus IK and exact gravity arm labels. NOT candidate inference.',
        base_checkpoint=str(source),ik_failures=state.ik_failures)
    ev.save_result(args,result)
    np.savez_compressed(args.report.with_suffix('.npz'),observations=np.array(state.observations),
        actions=np.array(state.actions),reference_height=np.array(state.heights),reference_vertical=np.array(state.verticals),
        joint_reference=np.array(state.joints))


if __name__=='__main__':main()

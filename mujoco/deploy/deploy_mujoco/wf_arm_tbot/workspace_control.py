"""Reachable teleoperation targets and folded-home demonstrations for workspace policies."""
import json,math
from pathlib import Path
import numpy as np
import torch
import mujoco
from build_model import arm_kinematics,geometry,robot


def quat_product(a,b):
    return np.r_[a[0]*b[0]-np.dot(a[1:],b[1:]),a[0]*b[1:]+b[0]*a[1:]+np.cross(a[1:],b[1:])]


class WorkspaceControl:
    def __init__(self,io,data,rng):
        self.io=io;self.rng=rng
        cfg=io.training_cfg['commands']['ee_pose'];bank=json.loads(Path(cfg['workspace_file']).read_text())
        self.home_follow_base=cfg.get('home_follow_base',False)
        self.duration=float(cfg.get('path_duration_s',5.));self.home_hold=float(cfg.get('home_hold_s',1.))
        self.resampling=cfg.get('resampling_time_range',(12.,14.))
        self.kin=arm_kinematics.ArmKinematics(robot.URDF_PATH,robot.ARM_BASE_BODY,robot.END_EFFECTOR_BODY,robot.ARM_JOINTS,robot.TCP_OFFSET)
        self.goals=np.asarray(bank['joint_goals'])*cfg['workspace_fraction']
        self.poses=self.kin.forward(torch.tensor(self.goals,dtype=torch.float64)).numpy()
        self.home=self.poses[0];self.lower=self.goals.min(0);self.upper=self.goals.max(0)
        self.lower=np.maximum(self.lower,io.arm_limits[:,0]);self.upper=np.minimum(self.upper,io.arm_limits[:,1])
        samples=(self.goals[:,None,:]*np.linspace(0,1,11)[None,:,None]).reshape(-1,6)
        points=self.kin.forward(torch.tensor(samples,dtype=torch.float64)).numpy()[:,:3]
        self.lower_position=points.min(0);self.upper_position=points.max(0)
        self.work=mujoco.MjData(io.model);self.seed=np.zeros(6)
        self.anchor=float(data.xpos[io.reference_id,2]);self.start=None;self.next_sample=0.
        self.old=np.zeros(6);self.next=np.zeros(6)
        self.transition=None;self.last_rejection_reason=''
        jac=self.kin.jacobian(torch.tensor(self.goals,dtype=torch.float64));jac[:,3:]*=.2
        conditioning=torch.linalg.svdvals(jac)[:,-1].numpy()
        margin=np.minimum(self.goals-self.lower,self.upper-self.goals)
        inverse=torch.linalg.pinv(jac).numpy()
        required=(np.abs(inverse)*np.array([.01,.01,.01,.01,.01,.01])[None,None,:]).max(-1)
        capacity=(margin/np.maximum(required,1e-8)).min(-1)
        candidates=(capacity>1.5)&(np.linalg.norm(self.poses[:,:2],axis=-1)<.65)&(self.poses[:,2]>.25)
        score=np.where(candidates,conditioning/(1.+.2*np.linalg.norm(self.goals,axis=-1)),-1.)
        self.ready_index=int(score.argmax()) if candidates.any() else int((capacity*conditioning).argmax())

    def begin_ready(self,data):
        current=data.qpos[self.io.qadr[16:22]].copy()
        # A command path through home, followed by an existing collision-checked
        # workspace path. Only FK task goals are emitted; the neural policy
        # remains the sole source of actuator actions.
        self.work.qpos[:]=data.qpos;self.work.qvel[:]=0
        target=self.goals[self.ready_index].copy()
        for start,end in [(current,np.zeros(6)),(np.zeros(6),target)]:
            for fraction in np.linspace(0,1,41):
                self.work.qpos[self.io.qadr[16:22]]=start*(1-fraction)+end*fraction;mujoco.mj_forward(self.io.model,self.work)
                if any(c.dist<-.0001 and any(self.io.model.body(self.io.model.geom_bodyid[g]).name.startswith('piper_')
                        for g in [c.geom1,c.geom2]) for c in self.work.contact):
                    self.last_rejection_reason='Cannot unfold safely from this pose; move back first'
                    return False
        self.transition=(float(data.time),current,self.goals[self.ready_index].copy())
        self.anchor=float(data.xpos[self.io.reference_id,2]);return True

    def transition_pose(self,data):
        start,old,target=self.transition;age=float(data.time)-start
        smooth=lambda t:np.clip(t,0,1)**2*(3-2*np.clip(t,0,1))
        if np.abs(old).max()<.05:q=target*smooth(age/self.duration);end=self.duration
        else:q=old*(1-smooth(age/self.duration))+target*smooth((age-self.duration)/self.duration);end=2*self.duration
        pose=self.kin.forward(torch.tensor(q,dtype=torch.float64)).numpy()
        if self.io.mode=='wbc':
            active=pose[2]+self.anchor
            folded=float(data.xpos[self.io.reference_id,2]+(data.xmat[self.io.reference_id].reshape(3,3)@pose[:3])[2])
            weight=smooth(np.abs(q).max()/.15);pose[2]=folded*(1-weight)+active*weight
        self.seed=q.copy()
        if age>=end:self.transition=None
        return pose

    def home_pose(self,data):
        self.seed[:]=0.
        pose=self.home.copy()
        if self.io.mode=='wbc':
            pose[2]=(data.xmat[self.io.reference_id].reshape(3,3)@pose[:3]+data.xpos[self.io.reference_id])[2]
        return pose

    def bounds(self,data):
        lower,upper=self.lower_position.copy(),self.upper_position.copy()
        if self.io.mode=='wbc':
            height=float(data.xpos[self.io.reference_id,2]);lower[2]+=height;upper[2]+=height
        return lower,upper

    def sample(self,time_s,data):
        new=time_s>=self.next_sample
        if new:
            self.initial=self.start is None;self.start=time_s;self.next_sample=time_s+self.rng.uniform(*self.resampling)
            self.old=self.next.copy()
            index=0 if self.rng.random()<.2 else int(self.rng.integers(1,len(self.goals)))
            self.next=self.goals[index].copy()
        age=time_s-self.start
        smooth=lambda x:np.clip(x,0,1)**2*(3-2*np.clip(x,0,1))
        if self.initial:q=self.next*smooth((age-self.home_hold)/self.duration)
        else:q=self.old*(1-smooth(age/self.duration))+self.next*smooth((age-self.duration)/self.duration)
        pose=self.kin.forward(torch.tensor(q,dtype=torch.float64)).numpy()
        if time_s<=1.:self.anchor=float(data.xpos[self.io.reference_id,2])
        if self.io.mode=='wbc':
            active_z=pose[2]+self.anchor
            if self.home_follow_base:
                folded_z=float(data.xpos[self.io.reference_id,2]+(data.xmat[self.io.reference_id].reshape(3,3)@pose[:3])[2])
                weight=np.clip(np.abs(q).max()/.15,0,1);weight=weight*weight*(3-2*weight)
                pose[2]=folded_z*(1-weight)+active_z*weight
            else:pose[2]=active_z
        self.seed=q.copy()
        return pose,new

    def project(self,data,pose):
        """Validate incremental Cartesian requests with bounded damped IK.

        The learned policy supplies actuator actions. Legacy profiles use IK
        only for validation; planned profiles additionally observe the solved
        joint goal and learn its motor compensation.
        """
        if not np.isfinite(pose).all() or np.linalg.norm(pose[3:])<1e-9:
            self.last_rejection_reason='Invalid Cartesian target';return False
        pose=np.asarray(pose,dtype=float).copy();pose[3:]/=np.linalg.norm(pose[3:])
        ref=self.io.reference_id;rotation=data.xmat[ref].reshape(3,3)
        world=geometry.tcp_pose_to_world(torch.tensor(pose),torch.tensor(data.xpos[ref].copy()),
            torch.tensor(data.xquat[ref].copy()),world_height=self.io.mode=='wbc',env_origin_z=torch.tensor(0.)).numpy()
        local=rotation.T@(world[:3]-data.xpos[ref])
        score=np.linalg.norm(self.poses[:,:3]-local,axis=1)+.1*(1-np.abs(self.poses[:,3:]@pose[3:]))
        seeds=[self.seed,self.goals[int(score.argmin())],data.qpos[self.io.qadr[16:22]].copy()]
        model=self.io.model;site=model.site('tcp').id
        self.work.qpos[:]=data.qpos;self.work.qvel[:]=0
        collided=False
        for seed in seeds:
            q=np.clip(seed,self.lower,self.upper).copy()
            for _ in range(32):
                self.work.qpos[self.io.qadr[16:22]]=q;mujoco.mj_forward(model,self.work)
                current=np.zeros(4);mujoco.mju_mat2Quat(current,self.work.site_xmat[site])
                error_q=quat_product(world[3:],current*np.array([1,-1,-1,-1]))
                if error_q[0]<0:error_q=-error_q
                length=np.linalg.norm(error_q[1:]);angle=2*math.atan2(length,max(0.,error_q[0]))
                angular=error_q[1:]*(angle/max(length,1e-12))
                linear=world[:3]-self.work.site_xpos[site]
                if np.linalg.norm(linear)<.003 and np.linalg.norm(angular)<.03:
                    collision=any(c.dist<-.0001 and any(model.body(model.geom_bodyid[g]).name.startswith('piper_')
                        for g in [c.geom1,c.geom2]) for c in self.work.contact)
                    if not collision:
                        self.seed=q.copy();self.last_rejection_reason='';return True
                    collided=True
                    break
                jp=np.zeros((3,model.nv));jr=jp.copy();mujoco.mj_jacSite(model,self.work,jp,jr,site)
                jac=np.r_[jp[:,self.io.vadr[16:22]],.2*jr[:,self.io.vadr[16:22]]]
                error=np.r_[linear,.2*angular]
                step=np.linalg.solve(jac.T@jac+np.eye(6)*.0004,jac.T@error)
                q=np.clip(q+np.clip(step,-.12,.12),self.lower,self.upper)
            if getattr(self.io,'robust_arm_ik',False):
                target=torch.tensor(np.r_[local,pose[3:]][None])
                refined,position,orientation=self.kin.refine_bounded(target,torch.tensor(q[None]),
                    iterations=12,limits=np.c_[self.lower,self.upper],
                    preserve_direction=getattr(self.io,'arm_goal_solver','')=='bounded_dls_v3_directional')
                if position.item()<.003 and orientation.item()<.03:
                    q=refined[0].numpy();self.work.qpos[self.io.qadr[16:22]]=q;mujoco.mj_forward(model,self.work)
                    collision=any(c.dist<-.0001 and any(model.body(model.geom_bodyid[g]).name.startswith('piper_')
                        for g in [c.geom1,c.geom2]) for c in self.work.contact)
                    if not collision:
                        self.seed=q.copy();self.last_rejection_reason='';return True
                    collided=True
        self.last_rejection_reason='Target collides with robot' if collided else 'Unreachable target or trained workspace/joint boundary'
        return False

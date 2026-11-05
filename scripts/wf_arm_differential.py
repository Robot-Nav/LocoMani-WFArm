"""Offline local Cartesian-velocity labels for the neural arm servo.

No instance of this class is used by the deployed actor. Frames and DLS follow
Isaac Lab's differential IK convention; the URDF supplies this robot's Jacobian.
"""
import xml.etree.ElementTree as ET
import numpy as np
import torch
from wf_arm_supervision import ArmGravity


def rotation_error(math,target,actual):
    delta=math.multiply(target,torch.cat((actual[...,:1],-actual[...,1:]),dim=-1))
    delta=torch.where(delta[...,:1]<0,-delta,delta)
    length=delta[...,1:].norm(dim=-1,keepdim=True)
    return delta[...,1:]*(2*torch.atan2(length,delta[...,:1])/length.clamp_min(1e-9))


class DifferentialArmLabels:
    def __init__(self,build,cfg,device):
        self.build=build;self.math=build.arm_kinematics;r=build.robot;self.device=device
        self.kin=self.math.ArmKinematics(r.URDF_PATH,r.ARM_BASE_BODY,r.END_EFFECTOR_BODY,r.ARM_JOINTS,r.TCP_OFFSET)
        limits=torch.tensor(self.kin.limits,device=device,dtype=torch.float32)
        self.offset=limits.mean(-1);self.scale=(limits[:,1]-limits[:,0])/2
        op=cfg['actions']['arm']['operating_limits'];self.bounds=torch.tensor([op[n] for n in r.ARM_JOINTS],device=device,dtype=torch.float32)
        self.gravity=ArmGravity(build)
        tree=ET.parse(r.URDF_PATH).getroot();parents={j.find('child').get('link'):j for j in tree.findall('joint')}
        link=r.ARM_BASE_BODY;rotations=[]
        while link!=r.BASE_BODY:
            joint=parents[link];origin=joint.find('origin')
            if joint.get('type')!='fixed':raise ValueError('Arm mount must be fixed')
            angles=np.fromstring(origin.get('rpy','0 0 0'),sep=' ') if origin is not None else np.zeros(3)
            rotations.append(build.rpy_matrix(angles));link=joint.find('parent').get('link')
        mount=np.eye(3)
        for matrix in reversed(rotations):mount=mount@matrix
        self.mount=torch.tensor(mount,device=device,dtype=torch.float32)

    def vertical(self,obs,frame):
        return -obs[:,9+3*frame:12+3*frame]@self.mount

    @torch.no_grad()
    def augment(self,observation,height,vertical):
        obs=observation.clone();count=len(obs)
        change=torch.rand(count,device=self.device)<.35
        jitter=torch.randn(count,6,device=self.device)*.08
        for frame in range(3):
            start=18+frame*20+12;q=obs[:,start:start+6]
            modified=(q+jitter).maximum(self.bounds[:,0]).minimum(self.bounds[:,1])
            obs[:,start:start+6]=torch.where(change[:,None],modified,q)
            pose=self.kin.forward(obs[:,start:start+6])
            pose[:,2]=height+(pose[:,:3]*self.vertical(obs,frame)).sum(-1)
            previous=obs[:,252+frame*7:259+frame*7]
            obs[:,252+frame*7:259+frame*7]=torch.where(change[:,None],pose,previous)
        near=torch.rand(count,device=self.device)<.5
        moving=torch.rand(count,device=self.device)<.5
        delta=torch.randn(count,6,device=self.device)*obs.new_tensor([.025,.025,.025,.12,.12,.12])
        angle=delta[:,3:].norm(dim=-1,keepdim=True)
        quaternion=torch.cat((torch.cos(angle/2),delta[:,3:]*torch.sin(angle/2)/angle.clamp_min(1e-9)),dim=-1)
        for frame in range(3):
            pose=obs[:,252+frame*7:259+frame*7].clone()
            pose=torch.where(moving[:,None],pose,obs[:,266:273])
            pose[:,:3]+=delta[:,:3];pose[:,3:]=self.math.multiply(quaternion,pose[:,3:])
            obs[:,228+frame*7:235+frame*7]=torch.where(near[:,None],pose,obs[:,228+frame*7:235+frame*7])
        return obs

    @torch.no_grad()
    def label(self,obs,height,vertical):
        q=obs[:,70:76];actual=self.kin.forward(q)
        previous_q=obs[:,50:56];previous_actual=self.kin.forward(previous_q)
        previous_vertical=self.vertical(obs,1)
        previous_height=obs[:,261]-(previous_actual[:,:3]*previous_vertical).sum(-1)
        target=obs[:,242:249].clone();previous=obs[:,235:242].clone()
        target[:,2]=(target[:,2]-height-(target[:,:2]*vertical[:,:2]).sum(-1))/vertical[:,2].clamp_min(.5)
        previous[:,2]=(previous[:,2]-previous_height-(previous[:,:2]*previous_vertical[:,:2]).sum(-1))/previous_vertical[:,2].clamp_min(.5)
        linear=4*(target[:,:3]-actual[:,:3])+(target[:,:3]-previous[:,:3])/.02
        angular=4*rotation_error(self.math,target[:,3:],actual[:,3:])+rotation_error(self.math,target[:,3:],previous[:,3:])/.02
        linear*=.6/linear.norm(dim=-1,keepdim=True).clamp_min(.6)
        angular*=2./angular.norm(dim=-1,keepdim=True).clamp_min(2.)
        jac=self.kin.jacobian(q);jac[:,3:]*=.2
        twist=torch.cat((linear,.2*angular),dim=-1)
        jt=jac.transpose(-1,-2);identity=torch.eye(6,device=self.device)
        velocity=torch.linalg.solve(jt@jac+.0004*identity,jt@twist[:,:,None]).squeeze(-1)
        velocity*=.8/velocity.abs().amax(-1,keepdim=True).clamp_min(.8)
        desired=(q+.02*velocity).maximum(self.bounds[:,0]).minimum(self.bounds[:,1]);velocity=((desired-q)/.02).clamp(-.8,.8)
        desired=q+.02*velocity
        torque,grip=self.gravity.torque(q,vertical,obs[:,251],include_opening=True)
        servo=desired+(torque+5*velocity)/80.
        servo=q+(servo-q).clamp(-.2,.2)
        servo=servo.maximum(self.bounds[:,0]).minimum(self.bounds[:,1])
        action=((servo-self.offset)/self.scale).clamp(-1.,1.)
        opening=(obs[:,251]+2*grip/200.).clamp(0,.1)/.05-1
        return torch.cat((action,opening[:,None]),dim=-1),velocity

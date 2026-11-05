"""Training-only reachable-pose and inverse-dynamics labels; no deployment control."""
import xml.etree.ElementTree as ET
import numpy as np
import torch


def joint_goal_history(observations,joints,scale,offset,episode_steps):
    """Replace only arm-action slots, keeping complete episode history boundaries."""
    encoded=((joints-offset)/scale).clamp(-1,1).reshape(-1,episode_steps,6)
    time=torch.arange(episode_steps,device=encoded.device)
    for frame,age in enumerate([2,1,0]):
        observations[:,166+23*frame:172+23*frame]=encoded[:,(time-age).clamp_min(0)].reshape(-1,6)
    return observations


class ArmGravity:
    """Differentiate URDF link gravitational potential about the six arm joints."""
    def __init__(self,build):
        self.math=build.arm_kinematics;robot=build.robot
        tree=ET.parse(robot.URDF_PATH).getroot();links={l.get('name'):l for l in tree.findall('link')}
        joints=list(tree.findall('joint'));known={robot.ARM_BASE_BODY};self.records=[]
        while True:
            added=False
            for joint in list(joints):
                parent=joint.find('parent').get('link');child=joint.find('child').get('link')
                if parent not in known:continue
                transform=build.origin(joint);xyz=np.fromstring(transform.get('pos','0 0 0'),sep=' ')
                quat=np.fromstring(transform.get('quat','1 0 0 0'),sep=' ')
                axis=joint.find('axis');axis=np.fromstring(axis.get('xyz'),sep=' ') if axis is not None else np.zeros(3)
                name=joint.get('name');index=robot.ARM_JOINTS.index(name) if name in robot.ARM_JOINTS else None
                sign=(1. if name==robot.GRIPPER_JOINTS[0] else -1.) if name in robot.GRIPPER_JOINTS else 0.
                inertial=links[child].find('inertial')
                mass=float(inertial.find('mass').get('value')) if inertial is not None else 0.
                inertial_origin=inertial.find('origin') if inertial is not None else None
                com=np.fromstring(inertial_origin.get('xyz','0 0 0'),sep=' ') if inertial_origin is not None else np.zeros(3)
                self.records.append((parent,child,xyz,quat,axis,index,sign,mass,com));known.add(child)
                joints.remove(joint);added=True
            if not added:break
        self.root=robot.ARM_BASE_BODY

    def torque(self,angles,vertical,opening,include_opening=False):
        with torch.enable_grad():
            q=angles.detach().requires_grad_(True)
            opening=opening.detach().requires_grad_(True)
            p=torch.zeros_like(q[:,:3]);rotation=torch.zeros_like(q[:,:4]);rotation[:,0]=1
            frames={self.root:(p,rotation)};potential=q.sum(-1)*0
            for parent,child,xyz,quat,axis,index,sign,mass,com in self.records:
                parent_p,parent_q=frames[parent]
                p=parent_p+self.math.quaternion_rotate(parent_q,q.new_tensor(xyz))
                rotation=self.math.multiply(parent_q,q.new_tensor(quat).expand_as(parent_q))
                if index is not None:
                    half=q[:,index:index+1]/2
                    delta=torch.cat((half.cos(),half.sin()*q.new_tensor(axis)),dim=-1)
                    rotation=self.math.multiply(rotation,delta)
                if sign:
                    p=p+self.math.quaternion_rotate(rotation,q.new_tensor(axis)*opening[:,None]*(.5*sign))
                frames[child]=(p,rotation)
                center=p+self.math.quaternion_rotate(rotation,q.new_tensor(com))
                potential=potential+mass*9.81*(center*vertical).sum(-1)
            if include_opening:
                arm,grip=torch.autograd.grad(potential.sum(),(q,opening))
                return arm.detach(),grip.detach()
            return torch.autograd.grad(potential.sum(),q)[0].detach()


class WorkspaceDataset:
    def __init__(self,build,bank,replay,base,device,operating_limits=None,joint_goals=False):
        self.build=build;self.device=device;self.base=base
        self.joint_goals=joint_goals
        self.raw=torch.tensor(replay['observations'],device=device,dtype=torch.float32)
        self.height=torch.tensor(replay['reference_height'],device=device,dtype=torch.float32)
        self.anchor=self.height.clone()
        self.vertical=torch.tensor(replay['reference_vertical'],device=device,dtype=torch.float32)
        self.goals=torch.tensor(bank['joint_goals'],device=device,dtype=torch.float32)
        self.path_duration=float(bank.get('path_duration_s',5.))
        r=build.robot
        self.kin=build.arm_kinematics.ArmKinematics(r.URDF_PATH,r.ARM_BASE_BODY,r.END_EFFECTOR_BODY,r.ARM_JOINTS,r.TCP_OFFSET)
        limits=torch.tensor(self.kin.limits,device=device,dtype=torch.float32)
        self.lower,self.upper=limits[:,0],limits[:,1]
        self.offset=limits.mean(-1);self.scale=(self.upper-self.lower)/2
        if operating_limits:
            bounds=torch.tensor([operating_limits[n] for n in r.ARM_JOINTS],device=device,dtype=torch.float32)
            self.lower=torch.maximum(self.lower,bounds[:,0]);self.upper=torch.minimum(self.upper,bounds[:,1])
        self.ik_limits=torch.stack((self.lower,self.upper),dim=-1)
        self.gravity=ArmGravity(build)
        self.columns=[]
        for start,width,indices in [(18,20,range(12,18)),(78,24,range(16,22)),(150,23,range(16,22)),(228,7,range(7)),(252,7,range(7))]:
            self.columns.extend(start+f*width+i for f in range(3) for i in indices)
        # Break correlations between a particular turn/leg posture and arm
        # targets. WBC height must be inferred from TCP state and kinematics.
        tree=ET.parse(r.URDF_PATH).getroot();parents={j.find('child').get('link'):j for j in tree.findall('joint')}
        link=r.ARM_BASE_BODY;rotations=[]
        while link!=r.BASE_BODY:
            joint=parents[link]
            if joint.get('type')!='fixed':raise ValueError('Expected a fixed arm mounting transform')
            origin=joint.find('origin');angles=np.fromstring(origin.get('rpy','0 0 0'),sep=' ') if origin is not None else np.zeros(3)
            rotations.append(build.rpy_matrix(angles));link=joint.find('parent').get('link')
        mount=np.eye(3)
        for rotation in reversed(rotations):mount=mount@rotation
        mount=torch.tensor(mount,device=device,dtype=torch.float32)
        projected=-(self.raw[:,15:18,None]*mount[None]).sum(dim=1)
        consistency=(projected-self.vertical).abs().max()
        if float(consistency)>1e-5:raise ValueError('Replay reference orientation and projected gravity disagree')
        count=len(self.raw);copies=8
        self.raw=self.raw.repeat(copies,1);self.height=self.height.repeat(copies);self.anchor=self.anchor.repeat(copies);self.vertical=self.vertical.repeat(copies,1)
        keep=torch.arange(len(self.raw),device=device)<count
        noise=torch.randn(len(self.raw),2,device=device)*.07;noise[keep]=0
        xy=(self.raw[:,15:17]+noise).clamp(-.25,.25)
        gravity=torch.cat((xy,-torch.sqrt((1-xy.square().sum(-1,keepdim=True)).clamp_min(.1))),dim=-1)
        self.vertical=-(gravity[:,:,None]*mount[None]).sum(dim=1)
        height_noise=torch.randn(len(self.raw),device=device)*.06;height_noise[keep]=0;self.height+=height_noise
        leg_noise=torch.randn(len(self.raw),12,device=device)*.04;leg_noise[keep]=0
        for frame in range(3):
            self.raw[:,9+frame*3:12+frame*3]=gravity
            self.raw[:,18+frame*20:30+frame*20]+=leg_noise

    @torch.no_grad()
    def batch(self,count,max_fraction):
        device=self.device
        ids=torch.randint(0,len(self.raw),(count,),device=device)
        obs=self.raw[ids].clone();height=self.height[ids]+torch.randn(count,device=device)*.015;vertical=self.vertical[ids]
        anchor=self.anchor[ids]
        end=self.goals[torch.randint(1,len(self.goals),(count,),device=device)]
        available=torch.tensor([f for f in [.25,.5,.75,1.] if f<=max_fraction+1e-6],device=device)
        end=end*available[torch.randint(0,len(available),(count,),device=device),None]
        end[torch.rand(count,device=device)<.3]=0
        phase=torch.rand(count,device=device);kind=torch.rand(count,device=device)
        def at(age):
            t=(phase-age/self.path_duration).clamp(0,1);s=t*t*(3-2*t)
            s=torch.where(kind<.35,s,torch.where(kind<.7,1-s,torch.ones_like(s)))
            return end*s[:,None]
        goal=at(0.)
        velocity=end*(6*phase*(1-phase)/self.path_duration)[:,None]
        velocity=torch.where((kind<.35)[:,None],velocity,torch.where((kind<.7)[:,None],-velocity,torch.zeros_like(velocity)))
        current=self.goals[torch.randint(0,len(self.goals),(count,),device=device)]*max_fraction*torch.rand(count,1,device=device)
        selector=torch.rand(count,device=device)
        current=torch.where((selector<.4)[:,None],goal+torch.randn_like(goal)*.07,current)
        current=torch.where((selector>.8)[:,None],torch.zeros_like(current),current)
        current=torch.maximum(torch.minimum(current,self.upper),self.lower)
        # Current velocity is independent of target velocity: it must not become
        # a proxy for the pose command's finite-difference velocity.
        current_velocity=(torch.randn_like(current)*.4).clamp(-1.,1.)
        opening=torch.rand(count,device=device)*.08
        current_opening=torch.rand(count,device=device)*.08
        for frame,age in enumerate([.04,.02,0.]):
            q=torch.maximum(torch.minimum(current-current_velocity*age,self.upper),self.lower)
            obs[:,18+frame*20+12:18+frame*20+18]=q
            obs[:,18+frame*20+18]=current_opening/2-.02
            obs[:,18+frame*20+19]=-current_opening/2+.02
            obs[:,78+frame*24+16:78+frame*24+22]=current_velocity*.05
            previous=((current-self.offset)/self.scale+torch.randn_like(current)*.08).clamp(-1,1)
            random_previous=torch.rand_like(current)*2-1
            previous=torch.where((torch.rand(count,1,device=device)<.5),random_previous,previous)
            obs[:,150+frame*23+16:150+frame*23+22]=previous
            pose=self.kin.forward(q);pose[:,2]=height+(pose[:,:3]*vertical).sum(-1)
            obs[:,252+frame*7:252+(frame+1)*7]=pose
            reference=at(age);target=self.kin.forward(reference)
            weight=(reference.abs().amax(-1)/.15).clamp(0,1);weight=weight.square()*(3-2*weight)
            folded_z=height+(target[:,:3]*vertical).sum(-1)
            target[:,2]=folded_z*(1-weight)+(anchor+target[:,2])*weight
            obs[:,228+frame*7:228+(frame+1)*7]=target
            obs[:,249+frame]=opening
        # Add fast/slow tracking examples while retaining real body/leg states.
        augment=torch.rand(count,device=device)<.5
        vx=(torch.rand(count,device=device)*2-1)
        yaw=(torch.rand(count,device=device)*2-1)*.2
        vx[torch.rand(count,device=device)<.35]=0;yaw[torch.rand(count,device=device)<.35]=0
        actual_vx=vx+torch.randn_like(vx)*.04;actual_yaw=yaw+torch.randn_like(yaw)*.03
        signs=obs.new_tensor([-1.,1.,-1.,1.]);y=obs.new_tensor([.22,-.22,.22,-.22])
        wheel=signs*(actual_vx[:,None]-actual_yaw[:,None]*y)/.093
        for frame in range(3):
            obs[augment,219+frame*3]=vx[augment];obs[augment,221+frame*3]=yaw[augment]
            obs[augment,2+frame*3]=actual_yaw[augment]*.25
            obs[augment,78+frame*24+12:78+frame*24+16]=wheel[augment]*.05
            obs[augment,150+frame*23+12:150+frame*23+16]=(wheel[augment]/12).clamp(-1,1)
        canonical=obs.clone();canonical[:,self.columns]=self.base.mean[:,self.columns]
        label=self.base(canonical)
        # WBC commands preserve world height while body height and tilt change.
        # Solve those *actual* Cartesian commands, rather than incorrectly
        # labelling every body posture with the original joint reference.
        target=obs[:,242:249].clone()
        target[:,2]=(target[:,2]-height-(target[:,:2]*vertical[:,:2]).sum(-1))/vertical[:,2].clamp_min(.5)
        # Cartesian commands do not expose the joint-space path that generated
        # them. Resolve IK from the observed joints, so nearby equivalent wrist
        # branches are labelled continuously rather than averaged by the actor.
        initial=torch.where((goal.abs().amax(-1)<1e-6)[:,None],goal,current)
        solved,position_error,orientation_error=self.kin.inverse(target,initial,iterations=32,limits=self.ik_limits)
        fallback=(position_error>.005)|(orientation_error>.03)
        if fallback.any():
            alternative,pe,oe=self.kin.inverse(target[fallback],goal[fallback],iterations=32,limits=self.ik_limits)
            solved[fallback]=alternative;position_error[fallback]=pe;orientation_error[fallback]=oe
        clipped=torch.maximum(torch.minimum(solved,self.upper),self.lower)
        outside=(clipped-solved).abs().amax(-1)>1e-6
        solved=clipped
        # At physical limits a sampled world height may be unreachable. Keep
        # those labels physically consistent by replacing the entire history
        # with the attainable pose, rather than teaching an impossible error.
        invalid=(position_error>.005)|(orientation_error>.03)|outside
        if invalid.any():
            attained=self.kin.forward(solved)
            attained[:,2]=height+(attained[:,:3]*vertical).sum(-1)
            for frame in range(3):obs[invalid,228+frame*7:235+frame*7]=attained[invalid]
        gravity,grip_gravity=self.gravity.torque(solved,vertical,opening,include_opening=True)
        previous=obs[:,235:242].clone()
        previous[:,2]=(previous[:,2]-height-(previous[:,:2]*vertical[:,:2]).sum(-1))/vertical[:,2].clamp_min(.5)
        previous_q,_,_=self.kin.inverse(previous,solved,limits=self.ik_limits)
        target_velocity=((solved-previous_q)/.02).clamp(-.8,.8)
        target_velocity[invalid]=0.
        # MuJoCo and Isaac use Kp=80, Kd=5: slow moving references require both
        # gravity and damping feedforward in the position-servo target.
        commanded=solved+(gravity+5.*target_velocity)/80.
        commanded=torch.maximum(torch.minimum(commanded,self.upper),self.lower)
        label[:,16:22]=((commanded-self.offset)/self.scale).clamp(-1,1)
        label[:,22]=(opening+2*grip_gravity/200.).clamp(0,.1)/.05-1
        self.last_joint_reference=solved
        if self.joint_goals:
            older=(2*previous_q-solved).maximum(self.lower).minimum(self.upper)
            for frame,reference in enumerate([older,previous_q,solved]):
                obs[:,166+23*frame:172+23*frame]=((reference-self.offset)/self.scale).clamp(-1,1)
        return obs,label

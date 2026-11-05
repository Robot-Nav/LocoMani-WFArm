"""Small parallel MuJoCo environment for direct whole-robot PPO adaptation.

The actor uses the existing 273 sensor/command inputs and supplies all 23 motor
actions. The existing 122 critic channels contain training-only simulator state.
Independent Isaac/MuJoCo acceptance remains mandatory after adaptation.
"""
from concurrent.futures import ThreadPoolExecutor
import json
import re
import copy
from pathlib import Path
import sys

import numpy as np
import torch
from tensordict import TensorDict
import mujoco

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'mujoco/deploy/deploy_mujoco/wf_arm_tbot'))
import wf_arm_tbot as deploy
import build_model
from wf_teacher_observation import teacher_observation,mujoco_wheel_forces,mujoco_base_velocity_b
from wf_sensor_noise import SensorNoise


def velocity_sampling_configuration(configuration):
    command=configuration['commands']['base_velocity']
    endpoint=float(command.get('endpoint_fraction',.35))
    standing=float(command.get('rel_standing_envs',.25))
    if not 0<=endpoint<=1 or not 0<=standing<1:
        raise ValueError('Invalid saved velocity sampling probabilities')
    duration=tuple(float(v) for v in command.get('resampling_time_range',(8.,12.)))
    if len(duration)!=2 or not np.isfinite(duration).all() or not 0<duration[0]<=duration[1]:
        raise ValueError('Invalid saved velocity command duration')
    return dict(version='saved_base_velocity_configuration_v1',endpoint_fraction=endpoint,
        standing_fraction=standing,
        resampling_time_range_s=duration,
        moving_proportions=command.get('moving_proportions',(.25,.15,.2,.4)),
        mixed_plane_proportions=command.get('mixed_plane_proportions',(1/3,1/3,1/3)))


class MujocoWholeRobotEnv:
    num_actions=23
    device='cpu'

    def __init__(self,checkpoint,num_envs=8,seed=89117,workers=4,sensor_noise_scale=.2,boundary_fraction=None,configuration=None):
        if num_envs<1 or not 0<=sensor_noise_scale<=1:raise ValueError('Invalid vector environment configuration')
        self.cfg=deploy.training_config(checkpoint)
        if configuration is not None:self.cfg=copy.deepcopy(configuration)
        if not self.cfg.get('wf_arm_joint_goal_observation'):raise ValueError('Direct adaptation requires planned arm goals')
        self.num_envs=num_envs;self.seed=seed;self.rng=np.random.default_rng(seed)
        self.sensor_noise_scale=sensor_noise_scale;self.leg_reset_range=.12
        if configuration is not None:
            bounds=configuration['events']['reset_joints']['params']['position_range']
            if abs(bounds[0]+bounds[1])>1e-9:raise ValueError('Mixed reset configuration requires symmetric leg offsets')
            self.leg_reset_range=float(bounds[1])
        self.max_episode_length=1500;self.episode_length_buf=torch.zeros(num_envs,dtype=torch.long)
        self.model=mujoco.MjModel.from_xml_path(str(deploy.build_model()))
        self.decimation=deploy.policy_decimation(self.model);self.dt=self.model.opt.timestep*self.decimation
        if abs(self.dt-.02)>1e-9:raise ValueError('Expected 50Hz control')
        self.data=[mujoco.MjData(self.model) for _ in range(num_envs)]
        self.io=[deploy.RobotIO(self.model,'wbc',self.cfg) for _ in self.data]
        self.pool=ThreadPoolExecutor(max_workers=min(num_envs,workers))
        self.noise=[SensorNoise(1,sensor_noise_scale,seed+1000+i) if sensor_noise_scale else None for i in range(num_envs)]
        r=deploy.robot
        self.kin=build_model.arm_kinematics.ArmKinematics(r.URDF_PATH,r.ARM_BASE_BODY,r.END_EFFECTOR_BODY,r.ARM_JOINTS,r.TCP_OFFSET)
        command=self.cfg['commands']['ee_pose'];bank=json.loads(Path(command['workspace_file']).read_text())
        if boundary_fraction is not None:command['boundary_fraction']=boundary_fraction
        self.boundary_fraction=float(command.get('boundary_fraction',0.))
        if not 0<=self.boundary_fraction<=1:raise ValueError('Boundary sampling fraction must be in [0,1]')
        self.bank=np.asarray(bank['joint_goals'])*command['workspace_fraction']
        self.boundary_pool=(build_model.geometry.workspace_boundary_pool(self.kin.forward(torch.tensor(self.bank))[:,:3]).numpy()
            if self.boundary_fraction else np.empty(0,dtype=np.int64))
        self.goal_visit_counts=np.zeros(len(self.bank),dtype=np.int64)
        self.duration=float(command.get('path_duration_s',6.));self.cycle=4*self.duration
        self.goals=np.zeros((num_envs,6));self.velocity=np.zeros((num_envs,3));self.opening=np.full(num_envs,.04)
        self.height=np.zeros(num_envs);self.next_velocity=np.zeros(num_envs)
        self.previous_actions=np.zeros((num_envs,23));self.previous_delta=np.zeros((num_envs,23))
        ranges=self.cfg['commands']['base_velocity']['ranges']
        self.velocity_sampling_config=velocity_sampling_configuration(self.cfg)
        self.lower=np.array([ranges[k][0] for k in ['lin_vel_x','lin_vel_y','ang_vel_z']])
        self.upper=np.array([ranges[k][1] for k in ['lin_vel_x','lin_vel_y','ang_vel_z']])
        self.wheels=[self.model.body(n).id for n in r.WHEEL_BODIES]
        self.arm_bodies={i for i in range(self.model.nbody) if self.model.body(i).name.startswith('piper_')}
        bad_patterns=self.cfg['rewards']['undesired_contact']['params']['sensor_cfg']['body_names']
        self.undesired_bodies={i for i in range(self.model.nbody)
            if any(re.fullmatch(pattern,self.model.body(i).name) for pattern in bad_patterns)}
        self.total_mass=float(self.model.body_mass.sum())
        for i in range(num_envs):self._reset(i)
        self._update_observations()

    def _sample_velocity(self,indices):
        n=len(indices);raw=self.rng.uniform(self.lower,self.upper,(n,3))
        selected=self.rng.random(n)
        sampling=self.velocity_sampling_config
        velocity,_=build_model.geometry.stratify_velocity_commands(torch.tensor(raw),torch.tensor(selected),
            torch.tensor(self.rng.random((n,3))<sampling['endpoint_fraction']),torch.tensor(self.lower),torch.tensor(self.upper),
            sampling['standing_fraction'],sampling['moving_proportions'],sampling['mixed_plane_proportions'])
        self.velocity[indices]=velocity.numpy()

    def _reset(self,index):
        io,data=self.io[index],self.data[index];io.reset(data)
        data.qpos[io.qadr[:12]]+=self.rng.uniform(-self.leg_reset_range,self.leg_reset_range,12)
        yaw=self.rng.uniform(-np.pi,np.pi);data.qpos[3:7]=[np.cos(yaw/2),0,0,np.sin(yaw/2)]
        mujoco.mj_forward(self.model,data)
        if np.abs(data.qpos[io.qadr[16:22]]).max()>1e-12:raise RuntimeError('Arm reset must remain at the exact origin')
        chosen=0 if self.rng.random()<self.cfg['commands']['ee_pose'].get('home_fraction',.2) else self.rng.integers(1,len(self.bank))
        if chosen and self.boundary_fraction and self.rng.random()<self.boundary_fraction:
            chosen=int(self.rng.choice(self.boundary_pool))
        self.goals[index]=self.bank[chosen];self.goal_visit_counts[chosen]+=1
        self._sample_velocity([index]);self.opening[index]=self.rng.uniform(.015,.085)
        self.height[index]=data.xpos[io.reference_id,2];self.next_velocity[index]=self.rng.uniform(*self.velocity_sampling_config['resampling_time_range_s'])
        self.previous_actions[index]=0.;self.previous_delta[index]=0.;self.episode_length_buf[index]=0
        if self.noise[index] is not None:
            for history in self.noise[index].history:history[:]=0.

    def _update_observations(self):
        ages=np.asarray([d.time for d in self.data]);phase=ages%self.cycle
        smooth=lambda x:np.clip(x,0,1)**2*(3-2*np.clip(x,0,1))
        joint_reference=self.goals*(smooth((phase-1.)/self.duration)*(1-smooth((phase-2*self.duration)/self.duration)))[:,None]
        pose=self.kin.forward(torch.tensor(joint_reference)).numpy()
        local=pose.copy();commands=[]
        for i,(io,data) in enumerate(zip(self.io,self.data)):
            if ages[i]<=1.:self.height[i]=data.xpos[io.reference_id,2]
            rotation=data.xmat[io.reference_id].reshape(3,3)
            weight=np.clip(np.abs(joint_reference[i]).max()/.15,0,1);weight=weight**2*(3-2*weight)
            folded_z=data.xpos[io.reference_id,2]+rotation[2]@pose[i,:3]
            pose[i,2]=folded_z*(1-weight)+(pose[i,2]+self.height[i])*weight
            local[i,2]=(pose[i,2]-data.xpos[io.reference_id,2]-rotation[2,:2]@pose[i,:2])/max(rotation[2,2],.5)
            commands.append(np.r_[self.velocity[i],pose[i],self.opening[i]])
        reference,pe,oe=self.kin.inverse(torch.tensor(local),torch.tensor(joint_reference),iterations=4,limits=self.io[0].arm_limits)
        if self.cfg.get('wf_arm_goal_solver') in ('bounded_dls_v2','bounded_dls_v3_directional'):
            reference,pe,oe=self.kin.refine_failed(torch.tensor(local),reference,pe,oe,limits=self.io[0].arm_limits,
                preserve_direction=self.cfg['wf_arm_goal_solver']=='bounded_dls_v3_directional')
        self.reference=reference.numpy();self.commands=np.asarray(commands);self.pose_targets=pose
        policies=[];critics=[]
        for i,(io,data) in enumerate(zip(self.io,self.data)):
            raw=io.observe(data,self.commands[i],planned_reference=self.reference[i])
            rotation=data.xmat[io.base_id].reshape(3,3)
            velocity=mujoco_base_velocity_b(self.model,data,io.base_id)
            force=mujoco_wheel_forces(self.model,data,self.wheels)
            critics.append(teacher_observation(raw,velocity,data.actuator_force[io.actuator_ids],force)[273:])
            policies.append(raw+(self.noise[i].sample()[0] if self.noise[i] is not None else 0.))
        self.observations=TensorDict({'policy':torch.tensor(np.asarray(policies),dtype=torch.float32),
            'critic':torch.tensor(np.asarray(critics),dtype=torch.float32)},batch_size=[self.num_envs])

    def get_observations(self):
        return self.observations

    def _advance(self,index):
        data=self.data[index]
        mujoco.mj_step(self.model,data,nstep=self.decimation)
        mujoco.mj_forward(self.model,data)

    def _physical_state(self):
        rows=[]
        for io,data in zip(self.io,self.data):
            rotation=data.xmat[io.base_id].reshape(3,3)
            velocity=mujoco_base_velocity_b(self.model,data,io.base_id)
            force=mujoco_wheel_forces(self.model,data,self.wheels)
            slip=[];camber=[];clearance=[]
            arm_contact=0.
            contact_forces=np.zeros((self.model.nbody,3))
            for ci,contact in enumerate(data.contact):
                wrench=np.zeros(6);mujoco.mj_contactForce(self.model,data,ci,wrench)
                world=contact.frame.reshape(3,3).T@wrench[:3]
                contact_forces[int(self.model.geom_bodyid[contact.geom1])]-=world
                contact_forces[int(self.model.geom_bodyid[contact.geom2])]+=world
                if any(int(self.model.geom_bodyid[g]) in self.arm_bodies for g in [contact.geom1,contact.geom2]):
                    arm_contact=max(arm_contact,abs(float(wrench[0])))
            for i,body in enumerate(self.wheels):
                matrix=data.xmat[body].reshape(3,3);axle=matrix[:,1]
                camber.append(axle[2])
                center_offset=matrix@np.array([0.,(-.016,.016,-.016,.016)[i],0.])
                clearance.append((data.xpos[body]+center_offset)[2]-.093*np.sqrt(max(1-axle[2]**2,0.))-.02*abs(axle[2]))
                down=np.array([0.,0.,-1.]);radial=down-(down@axle)*axle
                radial/=max(np.linalg.norm(radial),1e-9)
                offset=matrix@np.array([0.,(-.016,.016,-.016,.016)[i],0.])+.093*radial
                jp=np.zeros((3,self.model.nv));jr=jp.copy()
                mujoco.mj_jacBody(self.model,data,jp,jr,body)
                slip.append((jp@data.qvel+np.cross(jr@data.qvel,offset))[:2])
            rows.append(dict(velocity=velocity,omega=data.qvel[3:6].copy(),height=data.xpos[io.base_id,2],
                up=rotation[2,2],joint_position=data.qpos[io.qadr].copy(),joint_velocity=data.qvel[io.vadr].copy(),
                joint_acceleration=data.qacc[io.vadr].copy(),torque=data.actuator_force[io.actuator_ids].copy(),
                force=force,slip=slip,camber=camber,clearance=clearance,pose=io.tcp_pose(data),age=data.time,arm_contact=arm_contact,
                undesired_contact=sum(np.linalg.norm(contact_forces[b])>10. for b in self.undesired_bodies)))
        return {key:torch.tensor(np.asarray([row[key] for row in rows]),dtype=torch.float32) for key in rows[0]}

    def _reward(self,state,actions):
        command=torch.tensor(self.velocity,dtype=torch.float32);target=torch.tensor(self.pose_targets,dtype=torch.float32)
        velocity,omega=state['velocity'],state['omega'];q=state['joint_position'];qd=state['joint_velocity']
        delta=actions-torch.tensor(self.previous_actions,dtype=torch.float32)
        weights=self.cfg['rewards']
        def w(name,default):return float((weights.get(name) or {}).get('weight',0.))
        def p(name,key,default):return (weights.get(name) or {}).get('params',{}).get(key,default)
        settled=(state['age']>=.3).float();force=state['force'][:,:,2].clamp_min(0)
        supported=build_model.geometry.wheel_support_mask(state['clearance'],force)
        stopped=(command[:,:2].norm(dim=-1)<p('wheel_standstill','linear_threshold',1e-6))&(command[:,2].abs()<p('wheel_standstill','yaw_threshold',1e-6))
        tcp=(state['pose'][:,:3]-target[:,:3]).norm(dim=-1)
        orientation=2*torch.acos((state['pose'][:,3:]*target[:,3:]).sum(-1).abs().clamp(max=1.))
        linear_error=((velocity[:,:2]-command[:,:2])/torch.tensor([p('track_lin_vel_xy_exp','std_x',.25),p('track_lin_vel_xy_exp','std_y',.1)])).square().sum(-1)
        reward=w('track_lin_vel_xy_exp',3.)*torch.exp(-linear_error)
        reward+=w('track_ang_vel_z_exp',3.)*torch.exp(-((omega[:,2]-command[:,2])/p('track_ang_vel_z_exp','std',.15)).square())
        reward+=w('tcp_position',3.)*torch.exp(-(tcp/p('tcp_position','std',.12)).square())
        reward+=w('tcp_orientation',-2.)*orientation
        opening=q[:,22]-q[:,23];grip_target=torch.tensor(self.opening,dtype=torch.float32)
        reward+=w('gripper_opening',.5)*torch.exp(-((opening-grip_target)/p('gripper_opening','std',.02)).square())
        reward+=w('base_height',-20.)*(state['height']-p('base_height','target_height',.5)).square()
        reward+=w('upright',-3.)*(1-state['up'].square())
        reward+=w('vertical_motion',-2.)*velocity[:,2].square()
        reward+=w('roll_pitch_velocity',-.2)*omega[:,:2].square().sum(-1)
        defaults=torch.tensor(self.io[0].defaults,dtype=torch.float32)
        reward+=w('leg_posture',-.05)*(q[:,:12]-defaults[:12]).abs().sum(-1)
        reward+=w('wheel_camber',-.5)*state['camber'].square().sum(-1)*settled
        reward+=w('wheel_slip',-15.)*(state['slip'].square().sum(-1)*supported).sum(-1)*settled
        reward+=w('wheel_air_spin',-.2)*(qd[:,12:16].square()*~supported).sum(-1)*settled
        support=build_model.geometry.support_force_deficit(force,p('total_support','required_force',.6*self.total_mass*9.81))
        reward+=w('total_support',-6.)*support*settled
        body_cost=build_model.geometry.zero_command_motion_cost(command,velocity[:,:2],omega[:,2],
            max_cost=p('stationary_base_motion','max_cost',.0025),precision_scale=p('stationary_base_motion','precision_scale',.005),coarse_scale=p('stationary_base_motion','coarse_scale',.05))
        wheel_cost=build_model.geometry.bounded_precision_cost(qd[:,12:16].square().mean(-1),p('wheel_standstill','max_cost',.5),p('wheel_standstill','precision_scale',.05),p('wheel_standstill','coarse_scale',.5))
        reward+=w('stationary_base_motion',-100.)*body_cost*settled+w('wheel_standstill',-.2)*wheel_cost*stopped*settled
        reward+=w('wheel_action_rate',-.04)*delta[:,12:16].square().sum(-1)
        reward+=w('leg_action_rate',-.05)*delta[:,:12].square().sum(-1)*settled
        reward+=w('leg_action_curvature',-.05)*(delta[:,:12]-torch.tensor(self.previous_delta[:,:12],dtype=torch.float32)).square().sum(-1)*settled
        reward+=w('action_rate',-.005)*delta.square().sum(-1)
        reward+=w('joint_torques',-1e-5)*state['torque'].square().sum(-1)
        acceleration=state['joint_acceleration']
        for name,indices,default in [('leg_acceleration',slice(0,12),300.),('wheel_acceleration',slice(12,16),500.),('gripper_acceleration',slice(22,24),50.)]:
            limit=p(name,'limit',default)
            reward+=w(name,0.)*acceleration[:,indices].clamp(-limit,limit).square().sum(-1)*settled
        limit=p('joint_acceleration','limit',1000.)
        reward+=w('joint_acceleration',0.)*acceleration[:,list(range(12))+list(range(16,22))].clamp(-limit,limit).square().sum(-1)*settled
        limits=torch.tensor(self.model.jnt_range[self.io[0].joint_ids],dtype=torch.float32)
        limited=torch.tensor(self.model.jnt_limited[self.io[0].joint_ids],dtype=torch.bool)
        reward+=w('joint_limits',0.)*(((limits[:,0]-q).clamp_min(0)+(q-limits[:,1]).clamp_min(0))*limited).sum(-1)
        reference=torch.tensor(self.reference,dtype=torch.float32)
        reward+=w('arm_joint_goal',-.2)*(q[:,16:22]-reference).square().mean(-1)
        reward+=w('lateral_velocity_error',-.5)*((velocity[:,1]-command[:,1])/p('lateral_velocity_error','scale',.1)).square().clamp(max=4.)
        progress=build_model.geometry.velocity_command_progress(command,velocity)
        reward+=w('command_progress',1.)*progress
        reward+=w('undesired_contact',-1.)*state['undesired_contact']
        self.last_metrics={'tcp_error_m':float(tcp.mean()),'linear_error_m_s':float((velocity[:,:2]-command[:,:2]).norm(dim=-1).mean()),
            'stationary_wheel_rms_rad_s':float(qd[stopped,12:16].square().mean().sqrt()) if stopped.any() else 0.}
        return torch.nan_to_num(reward,nan=-100.,posinf=-100.,neginf=-100.)*self.dt,delta

    def step(self,actions):
        actions=actions.detach().cpu().float().clamp(-1,1)
        if actions.shape!=(self.num_envs,23) or not torch.isfinite(actions).all():raise ValueError('Invalid policy motor actions')
        for i,(io,data) in enumerate(zip(self.io,self.data)):io.apply_action(data,actions[i].numpy())
        list(self.pool.map(self._advance,range(self.num_envs)))
        state=self._physical_state();rewards,delta=self._reward(state,actions)
        self.episode_length_buf+=1
        timeouts=self.episode_length_buf>=self.max_episode_length
        failed=(state['height']<.2)|(state['up']<np.cos(.9))|~torch.isfinite(state['joint_position']).all(-1)
        dones=failed|timeouts;rewards-=failed.float()*2.
        self.previous_delta=delta.numpy().copy();self.previous_actions=actions.numpy().copy()
        for i in range(self.num_envs):
            if dones[i]:self._reset(i)
            elif self.data[i].time>=self.next_velocity[i]:
                self._sample_velocity([i]);self.next_velocity[i]=self.data[i].time+self.rng.uniform(*self.velocity_sampling_config['resampling_time_range_s'])
        self._update_observations()
        return self.observations,rewards,dones,{'time_outs':timeouts,'log':dict(self.last_metrics)}

    def close(self):
        self.pool.shutdown()

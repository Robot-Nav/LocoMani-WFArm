"""Independent zero-command and move-to-stop audit, without actuator overrides."""
import numpy as np

PROTOCOL='wf_stationary_audit_v1'
STRICT_WORKSPACE_PROTOCOL='wf_quality_v6_folded_workspace_standstill'
CASE_NAMES=['folded_hold','arm_motion_hold','forward_stop','reverse_stop','left_turn_stop','right_turn_stop']


def strict_short(result,quality):
    samples=quality.samples;times=np.array([float(s['time']) for s in samples]);keep=times>=2.
    wheels=np.stack([s['wheel_speed'] for s in samples])[keep]
    velocity=np.stack([s['base_velocity_xy_yaw'] for s in samples])[keep]
    select=np.isin(np.arange(wheels.shape[1])%6,[0,5])
    wheel=float(np.sqrt(np.mean(wheels[:,select]**2,axis=0)).max())
    linear=float(np.sqrt(np.mean(np.sum(velocity[:,select,:2]**2,axis=-1),axis=0)).max())
    yaw=float(np.sqrt(np.mean(velocity[:,select,2]**2,axis=0)).max())
    result['metrics'].update(max_stationary_wheel_rms_rad_s=wheel,max_stationary_linear_rms_m_s=linear,max_stationary_yaw_rms_rad_s=yaw)
    result['gates'].update(stationary_wheels=wheel<=.05,stationary_velocity=linear<=.005 and yaw<=.005)
    result['gates']['no_air_spin_each_env']=result['metrics']['max_env_airborne_spin_time_rms_rad_s']<=.5
    result['passed']=all(result['gates'].values());result['evaluation_protocol']=STRICT_WORKSPACE_PROTOCOL
    return result


def commands(args,time_s):
    velocity=np.zeros((6*args.seeds,3))
    if time_s<5.:
        velocity[2::6,0]=args.speed;velocity[3::6,0]=-args.speed
        velocity[4::6,2]=args.yaw;velocity[5::6,2]=-args.yaw
    opening=np.full(6*args.seeds,.04)
    return velocity,np.zeros((len(velocity),3)),opening


def references(args,time_s):
    from wf_workspace import references as workspace_references
    q,_=workspace_references(args,time_s%getattr(args,'_workspace_cycle_s',20.))
    q[np.arange(len(q))%6!=1]=0.
    args._workspace_joint_reference=q.copy()
    return args._workspace_kinematics.forward(__import__('torch').tensor(q)).numpy()


def finish(args,result,quality):
    data={key:np.stack([s[key] for s in quality.samples]) for key in quality.samples[0]}
    times=data['time'].reshape(-1);n=data['wheel_speed'].shape[1]
    if times[-1]<59.9:raise ValueError('Stationary audit requires 60 seconds')
    cases=[]
    for env in range(n):
        case=env%6;keep=times>=(2. if case<2 else 8.)
        position=data['base_position_xy'][keep,env]
        displacement=np.linalg.norm(position-position[0],axis=-1)
        yaw=np.unwrap(data['base_yaw'][keep,env])
        velocity=data['base_velocity_xy_yaw'][keep,env]
        cases.append({'case':CASE_NAMES[case],'initial_state':env//6,
            'wheel_rms_rad_s':float(np.sqrt(np.mean(data['wheel_speed'][keep,env]**2,axis=0)).max()),
            'linear_rms_m_s':float(np.sqrt(np.mean(np.sum(velocity[:,:2]**2,axis=-1)))),
            'yaw_rms_rad_s':float(np.sqrt(np.mean(velocity[:,2]**2))),
            'max_xy_excursion_m':float(displacement.max()),'net_xy_drift_m':float(displacement[-1]),
            'yaw_excursion_rad':float(np.abs(yaw-yaw[0]).max())})
    gates={'stationary_wheels':all(c['wheel_rms_rad_s']<=.05 for c in cases),
        'stationary_velocity':all(c['linear_rms_m_s']<=.005 and c['yaw_rms_rad_s']<=.005 for c in cases),
        'stationary_position':all(c['max_xy_excursion_m']<=(.05 if c['case']=='arm_motion_hold' else .02) and c['net_xy_drift_m']<=.02 for c in cases),
        'stationary_heading':all(c['yaw_excursion_rad']<=.03 for c in cases)}
    result['stationary_cases']=cases;result['stationary_gates']=gates
    result['gates'].update(gates);result['passed']=all(result['gates'].values())
    result['evaluation_protocol']=PROTOCOL;result['stationary_teacher_override']=bool(getattr(args,'stationary_teacher',False))
    if result['stationary_teacher_override']:
        result['diagnostic_only']=True;result['evaluation_protocol']='stationary_teacher_diagnostic_only'
    return result

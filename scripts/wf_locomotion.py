"""Flat rollout acceptance for learned rolling/stepping, without contact schedules."""
import numpy as np

PROTOCOL='wf_quality_v7_free_contacts_flat'


def acceptance_loss(report,lateral_speed):
    if report.get('fatal_error') or report.get('truncated_rollout') or not report.get('metrics'):return float('inf')
    metrics=report['metrics'];loss=float(sum(not v for v in report['gates'].values()))
    limits={'max_stationary_wheel_rms_rad_s':.05,'max_stationary_linear_rms_m_s':.005,
        'max_stationary_yaw_rms_rad_s':.005,'max_case_tcp_error_rms_m':.03,
        'max_case_linear_error_rms_m_s':.1,'contact_slip_rms_m_s':.04,
        'max_leg_target_rate_rms_rad_s':6.}
    if 'max_lateral_error_rms_m_s' in metrics:limits['max_lateral_error_rms_m_s']=.4*lateral_speed
    return loss+sum(max(0.,metrics[k]/v-1.) for k,v in limits.items() if k in metrics)


def commands(args,time_s):
    vy=args.lateral_speed
    velocity=np.array([[0.,0.,0.],[0.,vy,0.],[0.,-vy,0.],
        [.5*args.speed,.5*vy,0.],[-.5*args.speed,-.5*vy,0.],[0.,0.,0.]])
    return np.tile(velocity,(args.seeds,1)),np.zeros((6*args.seeds,3)),np.full(6*args.seeds,.04)


def finish(args,result,quality):
    """Judge task tracking, support and slip; per-wheel duty factors are diagnostic."""
    from wf_standstill import strict_short
    if not getattr(args,'stationary_audit',False):result=strict_short(result,quality)
    result['legacy_flat_contact_gates']={name:result['gates'].pop(name) for name in
        ('contacts','four_wheels','no_persistent_lift') if name in result['gates']}
    data={key:np.stack([s[key] for s in quality.samples]) for key in quality.samples[0]}
    keep=data['time'].reshape(-1)>=2.
    force=data['force_z'][keep].clip(min=0).sum(-1)
    supported=force>=.25*44.5985*9.81
    fraction=supported.mean(0)
    longest=np.zeros(supported.shape[1],dtype=int);run=longest.copy()
    for state in supported:
        run=np.where(state,0,run+1);longest=np.maximum(longest,run)
    result['metrics'].update(min_total_support_fraction=float(fraction.min()),
        max_no_support_s=float(longest.max()*.02),min_body_up_z=float(data['base_up_z'][keep].min()))
    result['gates'].update(total_support=bool(fraction.min()>=.98 and longest.max()*.02<=.12),
        body_balance=bool(data['base_up_z'][keep].min()>=np.cos(.5)),
        slip=result['metrics']['contact_slip_rms_m_s']<=.04)
    leg_velocity=float(np.sqrt(np.mean(data['leg_velocity'][keep]**2,axis=0)).max())
    leg_acceleration=float(np.sqrt(np.mean(data['leg_acceleration'][keep]**2,axis=0)).max())
    elapsed=np.diff(data['time'].reshape(-1))[:,None,None]
    target_rate=(np.diff(data['leg_target'],axis=0)/elapsed)[keep[1:]]
    leg_target_rate=float(np.sqrt(np.mean(target_rate**2,axis=0)).max())
    result['metrics'].update(max_leg_velocity_rms_rad_s=leg_velocity,max_leg_acceleration_rms_rad_s2=leg_acceleration,
        max_leg_target_rate_rms_rad_s=leg_target_rate)
    result['gates'].update(leg_smoothness=leg_velocity<=6. and leg_acceleration<=200. and leg_target_rate<=6.,
        no_air_spin_each_env=result['metrics']['max_env_airborne_spin_time_rms_rad_s']<=.5)
    if args.lateral_speed:
        velocity=data['base_velocity_xy_yaw'][keep]
        command=commands(args,0.)[0]
        pure=np.isin(np.arange(velocity.shape[1])%6,[1,2])
        error=velocity[:,pure,1]-command[pure,1]
        rms=float(np.sqrt(np.mean(error**2,axis=0)).max())
        achieved=velocity[:,pure,1].mean(0)*np.sign(command[pure,1])
        result['metrics'].update(max_lateral_error_rms_m_s=rms,min_achieved_lateral_speed_m_s=float(achieved.min()))
        result['gates']['lateral_tracking']=bool(rms<=.4*args.lateral_speed and achieved.min()>=.7*args.lateral_speed)
        names=['stand','left','right','forward_left','reverse_right','manipulate']
        if 'by_case' in result:
            result['by_case']={new:result['by_case'][old] for old,new in zip(result['cases'],names)}
        result['cases']=names
    result['per_wheel_contact_fraction']=(data['force_z'][keep]>5.).mean(0).tolist()
    result['evaluation_protocol']='wf_stationary_audit_v2_free_contacts' if getattr(args,'stationary_audit',False) else PROTOCOL
    result['passed']=all(result['gates'].values())
    result['notes']='Flat-ground unified policy evaluation. No required contact order, per-wheel duty factor, or four-contact fraction. Terrain generalization is not certified by this protocol.'
    return result

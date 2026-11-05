"""Bounded simulation perturbations, with explicit two-second recovery windows."""
import copy
import numpy as np

PROTOCOL='wf_quality_v10_perturbations'
PUSH_TIMES=(8.,14.)
RECOVERY_S=2.


def push_velocity(time_s,envs):
    value=np.zeros((envs,3))
    signs=np.where(np.arange(envs)//6%2==0,1.,-1.)
    for index,when in enumerate(PUSH_TIMES):
        if abs(time_s-when)<.001:value[:,1 if index==0 else 0]=.1*signs
    return value


def steady_quality(quality):
    result=copy.copy(quality)
    result.samples=[sample for sample in quality.samples if not any(
        start<=float(sample['time'])<start+RECOVERY_S for start in PUSH_TIMES)]
    return result


def finish(args,result,quality):
    times=np.array([float(s['time']) for s in quality.samples])
    data={k:np.stack([s[k] for s in quality.samples]) for k in quality.samples[0]}
    windows=[]
    for start in PUSH_TIMES:
        keep=(times>=start+RECOVERY_S)&(times<start+RECOVERY_S+2.)
        if not keep.any():raise ValueError('Robustness audit must include both push recovery windows')
        windows.append({'push_at_s':start,
            'max_linear_error_rms_m_s':float(np.sqrt(np.mean(data['linear_error'][keep]**2,axis=0)).max()),
            'max_yaw_error_rms_rad_s':float(np.sqrt(np.mean(data['yaw_error'][keep]**2,axis=0)).max())})
    gates={'push_recovery':all(w['max_linear_error_rms_m_s']<=.1 and w['max_yaw_error_rms_rad_s']<=.15 for w in windows),
        'balance_during_push':bool(data['base_up_z'][times>=2.].min()>=np.cos(.5)),
        'no_arm_collision_during_push':bool(data['arm_contact_force'][times>=.3].max()<=5.)}
    result.update(evaluation_protocol=PROTOCOL,recovery_windows=windows,
        perturbations={'wheel_friction':[.7,1.2],'base_added_mass_kg':[-.5,1.],
            'actuator_gain_scale':[.9,1.1],'push_body_delta_velocity_m_s':.1,
            'push_times_s':list(PUSH_TIMES),'excluded_transient_duration_s':RECOVERY_S,
            'nominal_acceptance_also_required':True})
    result['gates'].update(gates);result['passed']=all(result['gates'].values())
    return result

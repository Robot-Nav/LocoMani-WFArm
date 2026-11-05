"""Versioned engineering acceptance; raw measurements never change.

Literature reports aggregate errors under different task conditions, not these
exact limits. practical_v1 is an explicit project choice authorized by the user.
It cannot convert a teacher/home-only diagnostic into whole-robot approval.
"""
import math

PROFILES=('strict_v1','practical_v1')
PRACTICAL_LIMITS=dict(tcp_case_rms_m=.05,linear_velocity_case_rms_m_s=.15,
    contact_slip_rms_m_s=.05,stationary_net_drift_m=.05,
    stationary_excursion_m=.08,arm_motion_stationary_excursion_m=.10,
    cartesian_final_position_rms_m=.03,cartesian_final_orientation_rms_rad=.10)
SOURCES=[
    'https://arxiv.org/html/2412.03012v2',
    'https://arxiv.org/html/2607.11041v1',
    'https://arxiv.org/html/2409.16048v1',
]


def within(value,limit):
    return isinstance(value,(int,float)) and math.isfinite(value) and 0<=value<=limit


def apply_acceptance_profile(result,profile='strict_v1'):
    """Change only declared tolerances; retain strict verdict and diagnostics."""
    if profile not in PROFILES:raise ValueError('Unknown WF acceptance profile')
    previous=result.get('acceptance_profile','strict_v1')
    if previous!='strict_v1':raise ValueError('Re-score the original strict evidence, never an already re-scored report')
    result['acceptance_profile']=profile
    if profile=='strict_v1':return result
    gates=result['gates'];metrics=result.get('metrics',{})
    result['strict_gates']=dict(gates);result['strict_passed']=bool(result.get('passed',False))
    result['acceptance_limits']=dict(PRACTICAL_LIMITS)
    result['acceptance_basis']=dict(literature_sources=SOURCES,
        literature_statistics='published aggregate errors; not identical to per-case RMS limits',
        stationary_limits='project engineering choice, not a published industry standard',
        physics_and_collision_constraints_relaxed=False)
    if str(result.get('evaluation_protocol','')).startswith('wf_cartesian_'):
        cases=result.get('cases',[])
        gates['position_precision']=bool(cases) and all(within(c.get('final_position_error_m'),.03) for c in cases)
        gates['orientation_precision']=bool(cases) and all(within(c.get('final_orientation_error_rad'),.10) for c in cases)
    else:
        for gate,metric,limit in [('tcp','max_case_tcp_error_rms_m',.05),
                ('velocity','max_case_linear_error_rms_m_s',.15),
                ('slip','contact_slip_rms_m_s',.05)]:
            if gate in gates:gates[gate]=within(metrics.get(metric),limit)
        if 'stationary_position' in gates:
            cases=result.get('stationary_cases',[])
            result['strict_stationary_gates']=dict(result.get('stationary_gates',{}))
            gates['stationary_position']=bool(cases) and all(
                within(c.get('net_xy_drift_m'),.05)
                and within(c.get('max_xy_excursion_m'),.10 if c.get('case')=='arm_motion_hold' else .08)
                for c in cases)
            if 'stationary_gates' in result:result['stationary_gates']['stationary_position']=gates['stationary_position']
    result['passed']=bool(gates) and all(value is True for value in gates.values())
    return result

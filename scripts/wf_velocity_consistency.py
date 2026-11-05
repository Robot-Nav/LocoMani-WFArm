"""Independent position/velocity agreement diagnostics; no acceptance changes."""
import argparse
import json
from pathlib import Path

import numpy as np


def joint_velocity_consistency(trace,environments=(0,5),after_s=10.):
    times=np.asarray(trace['time']).reshape(-1)
    dt=np.diff(times)
    if len(times)<3 or not np.isfinite(times).all() or (dt<=0).any():
        raise ValueError('Expected at least three monotonically increasing physical samples')
    keep=times[:-1]>=after_s
    if not keep.any():raise ValueError('Trace does not cover the requested settled interval')
    result=dict(protocol='wf_joint_encoder_velocity_agreement_v1',
        environments=list(environments),after_s=after_s,changes_acceptance_thresholds=False,
        finite_difference_interval_s=float(dt.mean()),velocity_alignment='trapezoidal_interval_mean',
        limitations='Control-rate diagnostic; cannot resolve motion above its Nyquist frequency')
    for name in ['wheel','leg']:
        q=np.asarray(trace[name+'_joint_position'],dtype=np.float64)
        velocity=np.asarray(trace['wheel_speed' if name=='wheel' else 'leg_velocity'],dtype=np.float64)
        if q.shape!=velocity.shape or q.shape[0]!=len(times) or not np.isfinite(q).all() or not np.isfinite(velocity).all():
            raise ValueError('Expected finite, matching angular position and velocity arrays')
        if not environments or min(environments)<0 or max(environments)>=q.shape[1]:
            raise ValueError('Diagnostic environment index outside trace')
        q=np.unwrap(q,axis=0)
        finite=np.diff(q,axis=0)/dt[:,None,None]
        reported=.5*(velocity[1:]+velocity[:-1])
        finite,reported=finite[keep][:,environments],reported[keep][:,environments]
        rms=lambda x:np.sqrt(np.mean(x*x,axis=0))
        result[name]=dict(reported_rms_max_by_joint_rad_s=rms(reported).max(0).tolist(),
            position_difference_rms_max_by_joint_rad_s=rms(finite).max(0).tolist(),
            max_rms_disagreement_rad_s=float(rms(finite-reported).max()),
            mean_disagreement_by_environment_rad_s=(reported-finite).mean(0).tolist())
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--trace',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--after',type=float,default=10.);p.add_argument('--environments',type=int,nargs='+',default=[0,5])
    args=p.parse_args()
    with np.load(args.trace,allow_pickle=False) as trace:
        result=joint_velocity_consistency(trace,tuple(args.environments),args.after)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()

"""Bounded Isaac static-load reference search, for training labels only.

All candidate targets are evaluated in one isolated collection process. The
deployed neural controller, normal validation and actuator limits are untouched.
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--reference', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--anchor-search', type=Path, help='Second bounded sweep: wheel load compensation around the best pose references')
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    reference = json.loads(args.reference.read_text())
    stance = next(row for row in reference['results'] if row['root_height_m'] == .5)
    nominal = np.r_[stance['static_load_check']['required_leg_target_normalized'], np.zeros(4)]
    variations = list(itertools.product([.35,.65,1.], [-.04,0.,.04], [-.04,0.,.04]))
    variations += [(1.,0.,0.)]*3
    targets = []
    for hip_scale, thigh_delta, calf_delta in variations:
        target = nominal.copy()
        target[[0,3,6,9]] *= hip_scale
        target[[1,4,7,10]] += np.array([-1,1,-1,1])*thigh_delta
        target[[2,5,8,11]] += np.array([1,-1,1,-1])*calf_delta
        targets.append(target)
    targets = np.asarray(targets, dtype=np.float32)
    if args.anchor_search:
        anchor = args.anchor_search
        review = anchor/'search.json'
        if not review.exists():review=anchor/'search_cpu_review.json'
        best = json.loads(review.read_text())['candidates'][:3]
        old_targets = json.loads((anchor/'candidate_targets.json').read_text())['targets']
        anchors = [(row['candidate'],np.array(old_targets[row['candidate']])) for row in best]
        anchors.append(('nominal',nominal))
        variations, targets = [], []
        for index,target in anchors:
            for omega in [-.3,-.2,-.1,0.,.1,.2,.3]:
                candidate=target.copy()
                candidate[12:16]=np.array([-1,1,-1,1])*omega/12
                targets.append(candidate)
                variations.append(dict(anchor=index,wheel_forward_reference_rad_s=omega))
        targets.extend([nominal.copy()]*2)
        variations.extend([dict(anchor='nominal',wheel_forward_reference_rad_s=0.)]*2)
        targets=np.asarray(targets,dtype=np.float32)
    if np.abs(targets).max()>1:
        raise ValueError('Search reference outside unchanged actuator action limits')
    (args.output/'candidate_targets.json').write_text(json.dumps(dict(
        training_only=True, variations=variations, targets=targets.tolist()),indent=2)+'\n')
    import evaluate_wf
    import wf_static_training
    original = wf_static_training.support_training_actions

    def candidate_actions(options, observations, actions, velocity, environment_ids=None,**kwargs):
        if len(actions)!=len(targets):
            raise ValueError('Search requires one physical environment per candidate')
        result = original(options, observations, actions, velocity, environment_ids,**kwargs)
        result[:,:16] = targets
        options._static_support_records[-1]['targets'] = targets.copy()
        return result

    def standing_commands(options, t):
        return np.zeros((30,3)), np.zeros((30,3)), np.full(30,.04)

    wf_static_training.support_training_actions = candidate_actions
    evaluate_wf.rollout_commands = standing_commands
    sys.argv = [str(ROOT/'scripts/evaluate_wf.py'),'--backend','isaac',
        '--checkpoint',str(args.checkpoint.resolve()),'--mode','wbc','--speed','1.0','--yaw','.2',
        '--seeds','5','--seed','73139','--duration','24','--folded-workspace','--free-contacts',
        '--base-home-only','--collect-static-support',str(args.output/'training.npz'),
        '--static-support-reference',str(args.reference.resolve()),'--device','cuda:0',
        '--report',str(args.output/'physical_report.json'),'--trace',str(args.output/'trace.npz')]
    original_save = evaluate_wf.save_result

    def save_and_review(options, report):
        saved = original_save(options, report)
        if report.get('fatal_error'):
            return saved
        # Kit may terminate Python during close(); persist analysis beforehand.
        with np.load(args.output/'trace.npz') as trace:
            keep = trace['time'].reshape(-1)>=10.
            velocity = trace['base_velocity_xy_yaw'][keep]
            wheel = trace['wheel_speed'][keep]
            position = trace['base_position_xy'][keep]
            rows=[]
            for i,variation in enumerate(variations):
                linear = float(np.mean(np.sum(velocity[:,i,:2]**2,-1))**.5)
                spin = float(np.sqrt(np.mean(wheel[:,i]**2,0)).max())
                yaw = float(np.mean(velocity[:,i,2]**2)**.5)
                drift = float(np.linalg.norm(position[-1,i]-position[0,i]))
                rows.append(dict(candidate=i,variation=variation,linear_rms_m_s=linear,
                    wheel_rms_rad_s=spin,yaw_rms_rad_s=yaw,net_xy_drift_m=drift,
                    passed_short_static=linear<=.005 and spin<=.05 and yaw<=.005,
                    selection_score=linear/.005+spin/.05+yaw/.005+drift/.02))
        rows.sort(key=lambda row:row['selection_score'])
        result=dict(status='bounded_training_reference_search_complete_not_policy_acceptance',
            whole_policy_approved=False, physics_configuration_changed=False,
            static_support_targets_used_for_training_collection_only=True,
            candidate_count=len(rows), candidates=rows)
        (args.output/'search.json').write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps(dict(best=rows[:5])),flush=True)
        return saved

    evaluate_wf.save_result = save_and_review
    evaluate_wf.main()


if __name__ == '__main__':
    main()

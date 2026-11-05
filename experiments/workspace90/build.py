"""Sample the full operating limits and cover the empirical reachable TCP space.

Coverage is measured over occupied Cartesian cells of an independently sampled
collision-free reference, with a separate global orientation-bin diagnostic.
It is NOT joint-angle scaling or a proof of continuous six-dimensional volume.
Only targets with a checked zero-to-goal path enter the legacy-compatible bank.
"""
import argparse
import json
import math
from pathlib import Path
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'mujoco/deploy/deploy_mujoco/wf_arm_tbot')]


def position_key(pose, resolution):
    return tuple(np.floor(np.asarray(pose)[:3]/resolution).astype(int))


def orientation_key(pose):
    w, x, y, z = np.asarray(pose)[3:]
    angles = [math.atan2(2*(w*x+y*z), 1-2*(x*x+y*y)),
              math.asin(float(np.clip(2*(w*y-z*x), -1., 1.))),
              math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))]
    return (int(np.floor((angles[0]+np.pi)/(np.pi/6))) % 12,
            min(5, int(np.floor((angles[1]+np.pi/2)/(np.pi/6)))),
            int(np.floor((angles[2]+np.pi)/(np.pi/6))) % 12)


def main():
    import mujoco
    import wf_arm_tbot as deploy
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reference-samples', type=int, default=24000)
    parser.add_argument('--max-samples', type=int, default=60000)
    parser.add_argument('--coverage', type=float, default=.90)
    parser.add_argument('--voxel-m', type=float, default=.08)
    parser.add_argument('--seed', type=int, default=92117)
    args = parser.parse_args()
    if not 0 < args.coverage <= 1 or args.max_samples < args.reference_samples:
        parser.error('Invalid reference sample count or coverage')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    limits = json.loads((deploy.robot.ASSET_DIR/'config/piper_x_operating_limits.json').read_text())
    bounds = np.deg2rad(limits['joint_limits_deg'])
    rng = np.random.default_rng(args.seed)
    model = mujoco.MjModel.from_xml_path(str(deploy.build_model(args.output.with_suffix('.scene.xml'))))
    data = mujoco.MjData(model)
    io = deploy.RobotIO(model)
    io.reset(data)
    data.qpos[2] = .50
    arm = io.qadr[16:22]
    ground = model.geom('ground').id
    wheels = {model.body(name).id for name in deploy.robot.WHEEL_BODIES}
    tip = model.site('tcp').id

    def valid(q):
        data.qpos[arm] = q
        mujoco.mj_forward(model, data)
        for contact in data.contact:
            if contact.dist >= -.0001:
                continue
            a, b = int(contact.geom1), int(contact.geom2)
            if (a == ground and int(model.geom_bodyid[b]) in wheels
                    or b == ground and int(model.geom_bodyid[a]) in wheels):
                continue
            return False
        return True

    def pose():
        rotation = data.xmat[io.reference_id].reshape(3, 3)
        position = rotation.T@(data.site_xpos[tip]-data.xpos[io.reference_id])
        quaternion = np.zeros(4)
        mujoco.mju_mat2Quat(quaternion, (rotation.T@data.site_xmat[tip].reshape(3, 3)).reshape(-1))
        if quaternion[0] < 0:
            quaternion *= -1
        return np.r_[position, quaternion]

    zero = np.zeros(6)
    if not valid(zero):
        raise RuntimeError('The required six-zero arm starting posture collides in the nominal model')
    home = pose()
    candidates = rng.uniform(bounds[:, 0], bounds[:, 1], (args.max_samples, 6))
    records = []
    reference_positions, reference_orientations = set(), set()
    began = time.time()
    for index, q in enumerate(candidates):
        if not valid(q):
            continue
        target = pose()
        pk, ok = position_key(target, args.voxel_m), orientation_key(target)
        records.append((q, target, pk, ok))
        if index < args.reference_samples:
            reference_positions.add(pk)
            reference_orientations.add(ok)
    if not reference_positions or not reference_orientations:
        raise RuntimeError('No collision-free reference workspace was sampled')
    # Prefer all spatial cells, including rear/side/extreme reach, rather than
    # joint-space sampling density near the centre of the Cartesian workspace.
    buckets = {}
    for record in records:
        if record[2] in reference_positions:
            buckets.setdefault(record[2], []).append(record)
    ordered = sorted(buckets, key=lambda key: np.linalg.norm((np.asarray(key)+.5)*args.voxel_m-home[:3]), reverse=True)
    goals, poses = [zero], [home]
    covered_positions, covered_orientations = {position_key(home, args.voxel_m)}, {orientation_key(home)}
    path_tests, rejected = 0, 0
    tested = set()

    def accept(record):
        nonlocal path_tests, rejected
        q, target, pk, ok = record
        key = tuple(q)
        if key in tested:
            return False
        tested.add(key)
        path_tests += 1
        count = max(21, int(np.ceil(np.abs(q).max()/np.deg2rad(1.)))+1)
        if not all(valid(q*f) for f in np.linspace(0., 1., count)):
            rejected += 1
            return False
        goals.append(q.copy())
        poses.append(target.copy())
        covered_positions.add(pk)
        covered_orientations.add(ok)
        return True

    for pk in ordered:
        if pk not in covered_positions:
            for record in buckets[pk]:
                if accept(record):
                    break
        if path_tests % 100 == 0:
            print(json.dumps(dict(path_tests=path_tests, accepted=len(goals),
                position_coverage=len(covered_positions & reference_positions)/len(reference_positions))), flush=True)
        if (len(covered_positions & reference_positions)/len(reference_positions) >= args.coverage
                and len(covered_orientations & reference_orientations)/len(reference_orientations) >= args.coverage):
            break
    # Add feasible attitudes missing from the spatially balanced target bank.
    for record in records:
        if len(covered_orientations & reference_orientations)/len(reference_orientations) >= args.coverage:
            break
        if record[3] not in covered_orientations:
            accept(record)
    goals, poses = np.asarray(goals), np.asarray(poses)
    spatial = len(covered_positions & reference_positions)/len(reference_positions)
    angular = len(covered_orientations & reference_orientations)/len(reference_orientations)
    result = dict(version='full_arm_reachable_coverage_v3', seed=args.seed,
        home_joint_pos=zero.tolist(), home_pose=home.tolist(), joint_goals=goals.tolist(), goal_poses=poses.tolist(),
        position_lower_m=poses[:, :3].min(0).tolist(), position_upper_m=poses[:, :3].max(0).tolist(),
        path_duration_s=6., operating_limits_version=limits['version'], target_margin_deg=0.,
        joint_sampling_lower_rad=bounds[:, 0].tolist(), joint_sampling_upper_rad=bounds[:, 1].tolist(),
        accepted_paths=len(goals), rejected_candidates=rejected,
        coverage_target=args.coverage, spatial_voxel_coverage=spatial, orientation_bin_coverage=angular,
        coverage_target_met=spatial >= args.coverage and angular >= args.coverage,
        reference_joint_draws=args.reference_samples, candidate_joint_draws=args.max_samples,
        reference_occupied_position_cells=len(reference_positions), reference_orientation_bins=len(reference_orientations),
        coverage_voxel_m=args.voxel_m, joint_angle_scaling=1.,
        coverage_definition='empirical full-operating-range collision-free TCP position cells; separate global RPY bins',
        coverage_limitations='sampling estimate; not a proof of continuous volume or every position-attitude combination',
        checks='zero-start path checked at <=1 degree per joint; collision penetration <=0.1mm; expected wheel-ground contacts excluded',
        nominal_base_height_m=.50, elapsed_s=time.time()-began)
    args.output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k: v for k, v in result.items() if k not in ('joint_goals', 'goal_poses')}), flush=True)


if __name__ == '__main__':
    main()

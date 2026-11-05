"""Build collision-checked folded-home arm paths from the physical MuJoCo model."""
import sys,json,argparse
from pathlib import Path
import numpy as np
import mujoco

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'mujoco/deploy/deploy_mujoco/wf_arm_tbot'))
import wf_arm_tbot as deploy


def main():
    p=argparse.ArgumentParser();p.add_argument('--count',type=int,default=512);p.add_argument('--seed',type=int,default=431)
    p.add_argument('--operating-limits',action='store_true',help='Sample official PiPER-X operating bounds with a target margin; no front-only Cartesian box')
    p.add_argument('--output',type=Path,default=ROOT/'data/wf_arm_workspace_v1.json')
    args=p.parse_args();rng=np.random.default_rng(args.seed)
    model=mujoco.MjModel.from_xml_path(str(deploy.build_model()));data=mujoco.MjData(model);io=deploy.RobotIO(model);io.reset(data)
    lower=np.array([-.95,0.,-2.65,-.65,-1.1,-1.5]);upper=np.array([.95,2.4,0.,.65,1.1,1.5])
    operating=None
    if args.operating_limits:
        if args.output.resolve()==(ROOT/'data/wf_arm_workspace_v1.json').resolve():
            p.error('Keep the legacy checkpoint workspace intact; specify a new --output')
        operating=json.loads((deploy.robot.ASSET_DIR/'config/piper_x_operating_limits.json').read_text())
        bounds=np.deg2rad(operating['joint_limits_deg']);margin=np.deg2rad(operating['target_margin_deg'])
        lower=np.minimum(0.,bounds[:,0]+margin);upper=np.maximum(0.,bounds[:,1]-margin)
    goals=[np.zeros(6)];poses=[];rejected=0
    fractions=np.linspace(0,1,21)
    probes=[]
    if operating:
        for axis in range(6):
            for limit in [lower[axis],upper[axis]]:
                q=np.zeros(6);q[axis]=limit
                if np.any(q):probes.append(q)
    while len(goals)<args.count+1:
        candidate=probes.pop(0) if probes else rng.uniform(lower,upper)
        if operating:fractions=np.linspace(0,1,max(21,int(np.ceil(np.abs(candidate).max()/np.deg2rad(1.)))+1))
        valid=True
        for f in fractions:
            data.qpos[io.qadr[16:22]]=candidate*f;mujoco.mj_forward(model,data)
            tcp=io.tcp_pose(data)
            if (not operating and (tcp[2]<.16 or tcp[0]<.08 or np.linalg.norm(tcp[:2])>.78)) or (operating and data.site_xpos[model.site('tcp').id,2]<.05):
                valid=False;break
            if any(c.dist<-.0001 for c in data.contact):
                valid=False;break
        if valid:goals.append(candidate)
        else:rejected+=1
        if rejected>args.count*200:raise RuntimeError('Unable to sample sufficient collision-free folded paths')
    goals=np.asarray(goals)
    for q in goals:
        data.qpos[io.qadr[16:22]]=q;mujoco.mj_forward(model,data);poses.append(io.tcp_pose(data))
    poses=np.asarray(poses);output=args.output;output.parent.mkdir(exist_ok=True)
    report={'version':'folded_workspace_piper_x_v2' if operating else 'folded_workspace_v1','seed':args.seed,'home_joint_pos':[0.]*6,
        'home_pose':poses[0].tolist(),'joint_goals':goals.tolist(),'goal_poses':poses.tolist(),
        'position_lower_m':poses[:,:3].min(0).tolist(),'position_upper_m':poses[:,:3].max(0).tolist(),
        'checks':'21 points per home-to-target joint path; reject any collision penetration >0.1mm; TCP z>=0.16m, x>=0.08m, radial reach<=0.78m',
        'accepted_paths':len(goals),'rejected_candidates':rejected}
    if operating:
        report.update(operating_limits_version=operating['version'],target_margin_deg=operating['target_margin_deg'],
            path_duration_s=6.,
            joint_sampling_lower_rad=lower.tolist(),joint_sampling_upper_rad=upper.tolist(),
            checks='At most 1 degree per joint between sampled folded-home path checks; collision penetration <=0.1mm; world TCP z>=0.05m. No front-only x/z/radial box. Targets within official operating limits, 5 degrees inside non-home boundaries.')
    output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ['joint_goals','goal_poses']},indent=2))


if __name__=='__main__':main()

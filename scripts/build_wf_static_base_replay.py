"""Select measured successful home-standing states for training-only retention."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def select_static_states(data,trace,backend):
    obs=data['observations'];velocity=data['velocity_targets'];ids=data['environment_ids']
    valid=(np.abs(obs[:,219:228]).max(-1)<1e-6)&(np.abs(obs[:,70:76]).max(-1)<.02)
    valid&=np.linalg.norm(velocity[:,:2],axis=-1)<=.005
    valid&=np.abs(obs[:,8]/.25)<=.005
    valid&=np.abs(obs[:,138:142]/.05).max(-1)<=.05
    valid&=np.abs(obs[:,126:138]/.05).max(-1)<=1.
    offset=-1 if backend=='isaac' else 0
    force_ok=np.zeros(len(obs),dtype=bool)
    for env in np.unique(ids):
        rows=np.where(ids==env)[0];steps=np.arange(len(rows));samples=steps+offset
        in_trace=(samples>=0)&(samples<len(trace['time']))
        chosen=rows[in_trace];sample=samples[in_trace]
        force=trace['force_z'][sample,int(env)].clip(min=0).sum(-1)
        up=trace['base_up_z'][sample,int(env)]
        force_ok[chosen]=(steps[in_trace]>=100)&(force>=.6*44.5985*9.81)&(up>=np.cos(.1))
    return valid&force_ok


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--collection',type=Path,action='append',required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():p.error('Use a new immutable replay path')
    pools={};sources=[];source_seeds=[]
    for path in args.collection:
        metadata=json.loads(path.with_suffix('.metadata.json').read_text())
        if (metadata.get('status')!='state_estimator_training_data_only_not_acceptance'
                or metadata.get('checkpoint_sha256')!=sha(args.checkpoint) or metadata.get('seed')==42
                or not metadata.get('stored_observations_match_actor_inputs')):
            raise ValueError('Expected independent normal neural-policy training collections of the exact reference')
        backend=metadata['backend']
        if backend in pools or backend not in ['isaac','mujoco']:raise ValueError('Use one complete collection per engine')
        trace_path=path.with_suffix('.trace.npz')
        with np.load(path,allow_pickle=False) as data,np.load(trace_path,allow_pickle=False) as trace:
            mask=select_static_states(data,trace,backend)
            pools[backend]=data['observations'][mask].astype(np.float32).copy()
            if len(pools[backend])<128:raise ValueError(f'Insufficient physically successful static states: {backend}')
        sources.append(dict(path=str(path.resolve()),sha256=sha(path),trace_sha256=sha(trace_path),
            backend=backend,seed=metadata['seed'],selected_rows=int(mask.sum()),
            physics_trace_offset_steps=-1 if backend=='isaac' else 0))
        source_seeds.append(metadata['seed'])
    if set(pools)!={'isaac','mujoco'}:raise ValueError('Static retention requires measured states from both engines')
    rng=np.random.default_rng(73159);count=min(4096,*(len(v) for v in pools.values()))
    observations=np.concatenate([pools[name][rng.choice(len(pools[name]),count,replace=False)] for name in ['isaac','mujoco']])
    args.output.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(args.output,observations=observations)
    metadata=dict(status='fixed_static_base_replay_training_only',selection_protocol='wf_measured_static_base_states_v1',
        split='training',checkpoint=str(args.checkpoint.resolve()),checkpoint_sha256=sha(args.checkpoint),
        replay_sha256=sha(args.output),rows=len(observations),rows_per_engine=count,
        reference_configuration_sha256={name:sha(args.checkpoint.parent/'params'/name) for name in ['env.yaml','agent.yaml']},
        source_seeds=source_seeds,sources=sources,label_channels_are_not_policy_inputs=True,
        selection_uses_training_physics_only=True,runtime_reference=False,
        unqualified_braking_states_are_not_retained=True)
    args.output.with_suffix('.metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(json.dumps(metadata),flush=True)


if __name__=='__main__':main()

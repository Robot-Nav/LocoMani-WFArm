"""Stagger physical episodes before learning, without changing robot poses.

Only the initial timeout counters are randomized. A full physical rollout is
discarded before PPO starts, so every learning episode has actually reset and
started from the task's home pose. Policy parameters and normalization stay
unchanged throughout the warmup.
"""
import torch


@torch.inference_mode()
def desynchronize_physical_episodes(env,policy,device,progress=None):
    if getattr(policy,'is_recurrent',False):
        raise ValueError('Physical warmup requires the feedforward WF policy')
    steps=int(env.max_episode_length)
    if steps<1:raise ValueError('Expected a positive physical episode length')
    before={key:value.detach().clone() for key,value in policy.state_dict().items()}
    was_training=policy.training
    seen_reset=torch.zeros(env.num_envs,dtype=torch.bool,device=device)
    record=dict(version='wf_physical_episode_desynchronization_v1',status='running',
        physical_control_steps=0,target_physical_control_steps=steps,
        optimizer_updates=0,robot_poses_written_by_warmup=False,
        forced_gait_or_contact_order=False,actor_inputs_changed=False)
    policy.eval()
    try:
        env.episode_length_buf=torch.randint_like(env.episode_length_buf,high=steps)
        observations=env.get_observations().to(device)
        for step in range(steps):
            actions=policy.act(observations)
            observations,_,done,_=env.step(actions.to(env.device))
            observations=observations.to(device)
            seen_reset|=done.to(device=device,dtype=torch.bool)
            if (step+1)%100==0 or step+1==steps:
                record.update(physical_control_steps=step+1,
                    physically_reset_fraction=float(seen_reset.float().mean()))
                if progress is not None:progress(dict(record))
        if not seen_reset.all():
            raise RuntimeError('Every learning episode must physically reset during warmup')
        unchanged=all(torch.equal(value,policy.state_dict()[key]) for key,value in before.items())
        if not unchanged:raise RuntimeError('Physical warmup changed policy parameters or normalization')
        lengths=env.episode_length_buf
        record.update(status='physical_warmup_complete_no_learning',
            all_learning_episodes_physically_reset=True,policy_parameters_and_normalization_unchanged=True,
            post_warmup_episode_length_min=int(lengths.min()),
            post_warmup_episode_length_max=int(lengths.max()),
            post_warmup_episode_length_std=float(lengths.float().std(unbiased=False)))
        if progress is not None:progress(dict(record))
        return record
    finally:
        policy.train(was_training)

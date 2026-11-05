"""Matched Rough/Flat evaluation using the original physical measurement code."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'scripts'), str(ROOT/'scripts/rsl_rl'),
               str(ROOT/'mujoco/deploy/deploy_mujoco/wf_arm_tbot')]


def main():
    kind = 'flat'
    if '--rough-case' in sys.argv:
        index = sys.argv.index('--rough-case')
        kind = sys.argv[index+1]
        del sys.argv[index:index+2]
    if kind not in ('flat', 'rough', 'slope', 'steps'):
        raise ValueError('Unknown Rough test surface')
    backend = sys.argv[sys.argv.index('--backend')+1]
    if backend == 'isaac':
        import yaml
        import wf_training
        import wf_policy
        old_ranges = wf_training.configure_play_ranges

        def configure_ranges(cfg, checkpoint):
            old_ranges(cfg, checkpoint)
            from experiments.rough.config import add_terrain_observations
            add_terrain_observations(cfg)

        def configure_surface(cfg):
            from experiments.rough.config import apply_terrain
            apply_terrain(cfg)
            if kind == 'steps':
                generator = cfg.scene.terrain.terrain_generator
                generator.sub_terrains['gentle_rough'] = generator.sub_terrains['low_steps']

        def configure_policy(agent, checkpoint=None, **unused):
            from copy import deepcopy
            from wf_policy import register_bounded_actor
            saved = yaml.safe_load((Path(checkpoint).parent/'params/agent.yaml').read_text())
            agent.policy = deepcopy(saved['policy'])
            agent.obs_groups = deepcopy(saved['obs_groups'])
            register_bounded_actor()

        wf_training.configure_play_ranges = configure_ranges
        wf_training.configure_mild_terrain = configure_surface
        wf_policy.configure_policy = configure_policy
        if kind != 'flat':
            sys.argv += ['--mild-terrain', '--terrain-case', 'slope' if kind == 'slope' else 'rough']
    elif kind != 'flat' and '--terrain-heightfield' not in sys.argv:
        raise ValueError('MuJoCo rough tests require the exact exported Isaac height field')
    import evaluate_wf as evaluation
    save = evaluation.save_result
    if kind != 'flat':
        import numpy as np
        commands = evaluation.rollout_commands

        def bounded_traversal(args, time_s):
            velocity, position, opening = commands(args, time_s)
            # Smooth out-and-back commands stay within the shared 16 m map.
            # Both policies see the same waveform, with the full requested peak.
            return velocity*np.sin(np.pi*time_s/8.), position, opening
        evaluation.rollout_commands = bounded_traversal

    def save_rough(args, result):
        result.update(rough_task='WF-ARM-TBOT-Rough', rough_surface_kind=kind,
                      actor_uses_terrain_scan=False, critic_only_terrain_scan=True,
                      flat_default_deployment_changed=False,
                      terrain_command_protocol='original_flat_commands' if kind == 'flat' else 'smooth_bidirectional_sine_16s_v1')
        return save(args, result)
    evaluation.save_result = save_rough
    if '--folded-workspace' not in sys.argv:
        sys.argv.append('--folded-workspace')
    if '--duration' not in sys.argv:
        sys.argv += ['--duration', '24']
    raise SystemExit(evaluation.main())


if __name__ == '__main__':
    main()

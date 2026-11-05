# Environment and source entry points

[中文](ENV_DETAILS_CN.md) · [English README](../README.md)

WF tasks use Isaac Lab `ManagerBasedRLEnv` with scene, command, action, observation, reward, event, termination and curriculum managers. The task package is `source/LocoMani-WFArm/LeggedManip_Lab/tasks/manager_based/leggedmanip_lab/config/wf_arm_tbot/`.

The baseline has 23 actions, 273 actor inputs from three term-wise 91-value histories, and 122 single-frame critic inputs. Physics runs at a 5 ms step with a 20 ms control period; explicit integration profiles can override the physics step. Baseline episodes last 20 seconds.

`env_cfg.py` defines the task, `mdp.py` implements commands/actions/rewards, and `math_utils.py` provides tensor geometry. The asset locator in `robot_spec.py` expects a separately supplied robot bundle. Saved workspace profiles can change observation semantics and action mappings without changing their dimensions; restore the matching checkpoint configuration.

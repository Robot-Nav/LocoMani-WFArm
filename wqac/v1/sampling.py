"""Sample the curriculum independently of validation targets."""


class TargetSampler:
    def __init__(self, env, workspace_fraction=0.0):
        self.workspace_fraction = workspace_fraction
        from wqac.sim import torch_geometry as geometry

        self.geometry = geometry
        self.env = env
        self.home = env.solver.pose(env.solver.home[None])[0]
        # Cartesian task regions. No chassis pose or arm joint label enters
        # the controller. The held-out V1 pose suite lives outside training.
        self.centers = env.tensor(
            env.robot_spec.TRAINING_PROFILE['training_poses']
        )
        self.centers[:, 3:] /= self.centers[:, 3:].norm(dim=-1, keepdim=True)

    def __call__(self, count, difficulty):
        import torch

        env, geometry = self.env, self.geometry
        choices = torch.randint(len(self.centers), (count,), device=env.device)
        center = self.centers[choices]
        reach = 0.55 + 0.45 * difficulty
        position = self.home[:3].lerp(center[:, :3], reach)
        position += (
            env.uniform(count, (-1.0, 1.0), width=3) * env.tensor([0.033, 0.032, 0.045]) * (0.4 + 0.6 * difficulty)
        )
        orientation = geometry.interpolate(self.home[3:], center[:, 3:], env.zeros(count) + reach)
        jitter = env.uniform(count, (-0.11, 0.11), width=3) * (0.35 + 0.65 * difficulty)
        orientation = geometry.multiply(geometry.from_euler(*jitter.unbind(-1)), orientation)
        targets = torch.cat((position, orientation), dim=-1)
        if self.workspace_fraction and count:
            # Only the pose goes to the solver. Independent forward samples
            # broaden the six task clusters without giving the actor joint labels.
            solver = env.solver
            arm_home = solver.home[3:]
            arm_range = solver.upper[3:] - solver.lower[3:]
            arm = solver.lower[3:] + env.uniform(count, (0.05, 0.95), width=6) * arm_range
            q = solver.home.expand(count, -1).clone()
            q[:, 3:] = arm_home.lerp(arm, reach)
            q[:, :2] = env.uniform(count, (-0.16, 0.16), width=2) * difficulty
            q[:, 2] -= env.uniform(count, (0.0, 0.05)) * difficulty
            pose = solver.pose(q)
            use = (torch.rand(count, device=env.device) < self.workspace_fraction) & (pose[:, 2] > 0.05)
            targets = torch.where(use[:, None], pose, targets)
        return targets

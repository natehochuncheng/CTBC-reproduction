"""Provisional per-environment actuator command delay at physics-step granularity.

Paper Table III gives 0--20 ms but does not specify sampling distribution or
whether the delay applies to observations or commands. Here it is sampled
uniformly per episode and applied to both joint target types, in 5 ms steps.
"""
import torch

from isaaclab.utils.buffers import DelayBuffer


class PhysicsStepActionDelay:
    def __init__(self, env):
        self.env = env
        self.manager = env.action_manager
        if self.manager.active_terms != ["joint_pos", "joint_vel"]:
            raise ValueError("Delay adapter expects six position and two velocity actions")
        self.pos = self.manager.get_term("joint_pos")
        self.vel = self.manager.get_term("joint_vel")
        if self.pos.action_dim != 6 or self.vel.action_dim != 2:
            raise ValueError("Unexpected joint action dimensions")
        physics_dt = env.cfg.sim.dt
        max_steps = round(0.020 / physics_dt)
        if abs(max_steps * physics_dt - 0.020) > 1e-8:
            raise ValueError("20 ms must be an integer number of physics steps")
        self.max_steps = max_steps
        self.buffer = DelayBuffer(max_steps, env.num_envs, device=env.device)
        self.manager.apply_action = self.apply_action

    def reset(self, mask):
        ids = mask.nonzero(as_tuple=False).flatten()
        if ids.numel() == 0:
            return
        self.buffer.reset(ids)
        lags = torch.randint(0, self.max_steps + 1, (len(ids),), device=self.env.device, dtype=torch.int32)
        self.buffer.set_time_lag(lags, ids)

    def apply_action(self):
        targets = torch.cat((self.pos.processed_actions, self.vel.processed_actions), dim=1)
        delayed = self.buffer.compute(targets)
        self.pos._asset.set_joint_position_target(delayed[:, :6], joint_ids=self.pos._joint_ids)
        self.vel._asset.set_joint_velocity_target(delayed[:, 6:], joint_ids=self.vel._joint_ids)

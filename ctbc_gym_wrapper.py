"""Training integration for the experimental batched CTBC action mixer.

The wrapper never exposes contact forces to the actor observation. It injects
the fused action before the environment's action manager and provides state to
the training side for future conditional rewards. Explicitly set the training
iteration once per PPO iteration; this wrapper does not infer it from steps.
"""
import gymnasium as gym
import torch


class CTBCActionWrapper(gym.Wrapper):
    def __init__(self, env, mixer, wheel_body_ids):
        super().__init__(env)
        self.mixer = mixer
        self.wheel_body_ids = tuple(wheel_body_ids)
        if len(self.wheel_body_ids) != 2:
            raise ValueError("must provide left and right wheel sensor indices")
        self.iteration = 0
        self._pending_reset = torch.ones(env.unwrapped.num_envs, dtype=torch.bool, device=env.unwrapped.device)
        self.active_environment_steps = torch.zeros((), dtype=torch.long, device=env.unwrapped.device)
        self.maximum_action_delta = torch.zeros((), device=env.unwrapped.device)
        self.maximum_horizontal_force = torch.zeros((), device=env.unwrapped.device)
        self.threshold_environment_steps = torch.zeros((), dtype=torch.long, device=env.unwrapped.device)
        self.nonzero_conditional_reward_steps = torch.zeros((), dtype=torch.long, device=env.unwrapped.device)
        self.probe_near_riser_steps = torch.zeros((), dtype=torch.long, device=env.unwrapped.device)
        self.probe_active_no_termination_steps = torch.zeros((), dtype=torch.long, device=env.unwrapped.device)
        self._previous_action = torch.zeros((env.unwrapped.num_envs, 8), device=env.unwrapped.device)
        self._previous_previous_action = torch.zeros_like(self._previous_action)

    def set_training_iteration(self, iteration):
        if not isinstance(iteration, int) or iteration < 0:
            raise ValueError("iteration must be a nonnegative integer")
        self.iteration = iteration

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._pending_reset[:] = True
        self.mixer.reset(self._pending_reset)
        self._previous_action.zero_()
        self._previous_previous_action.zero_()
        return obs, info

    def step(self, policy_actions):
        if hasattr(self.unwrapped, "ctbc_action_delay"):
            self.unwrapped.ctbc_action_delay.reset(self._pending_reset)
        self._previous_action[self._pending_reset] = 0.0
        self._previous_previous_action[self._pending_reset] = 0.0
        manager = getattr(self.unwrapped, "reward_manager", None)
        if manager is not None and "paper_vx_potential" in manager.active_terms:
            from ctbc_paper_reward_terms import tracking_potential
            potential = tracking_potential(self.unwrapped).detach()
            if not hasattr(self.unwrapped, "ctbc_previous_potential"):
                self.unwrapped.ctbc_previous_potential = potential.clone()
            else:
                self.unwrapped.ctbc_previous_potential[self._pending_reset] = potential[self._pending_reset]
        force_w = self.unwrapped.scene["contact_forces"].data.net_forces_w[:, self.wheel_body_ids, :]
        fused, state = self.mixer.mix(policy_actions, force_w[..., :2], iteration=self.iteration,
                                      reset_mask=self._pending_reset)
        self.active_environment_steps += (state["active_leg"] >= 0).sum()
        self.maximum_action_delta = torch.maximum(self.maximum_action_delta, (fused - policy_actions).abs().max())
        self.maximum_horizontal_force = torch.maximum(self.maximum_horizontal_force, state["magnitude"].max())
        self.threshold_environment_steps += state["current"].any(dim=1).sum()
        if hasattr(self.unwrapped, "ctbc_probe_riser_x"):
            robot = self.unwrapped.scene["robot"]
            ids = [robot.body_names.index(name) for name in ("wheel_L_Link", "wheel_R_Link")]
            dx = (robot.data.body_link_pos_w[:, ids, 0] - self.unwrapped.ctbc_probe_riser_x).abs()
            active_wheel = torch.stack((state["active_leg"] == 0, state["active_leg"] == 1), dim=1)
            self.probe_near_riser_steps += (active_wheel & (dx < 0.18)).any(dim=1).sum()
        # State is available to future reward terms before the environment step.
        self.unwrapped.ctbc_state = state
        self.unwrapped.ctbc_previous_previous_action = self._previous_previous_action
        obs, reward, terminated, truncated, info = self.env.step(fused)
        if hasattr(self.unwrapped, "ctbc_probe_riser_x"):
            self.probe_active_no_termination_steps += ((state["active_leg"] >= 0) & ~terminated & ~truncated).sum()
        self._previous_previous_action = self._previous_action.clone()
        self._previous_action = fused.detach().clone()
        manager = getattr(self.unwrapped, "reward_manager", None)
        names = ("ctbc_target", "ctbc_air", "ctbc_contact", "ctbc_clearance")
        if manager is not None and all(name in manager.active_terms for name in names):
            indices = [manager.active_terms.index(name) for name in names]
            active = (state["active_leg"] >= 0)
            nonzero = (manager._step_reward[:, indices].abs() > 1e-7).any(dim=1)
            self.nonzero_conditional_reward_steps += (active & nonzero).sum()
        self._pending_reset = terminated | truncated
        info = dict(info)
        info["ctbc"] = {"fused_action": fused, "state": state}
        return obs, reward, terminated, truncated, info

"""Bridge Isaac Lab observations to the vendor's legacy RSL-RL runner.

Observation data are cached at reset/step so a read does not resample noise or
change the relationship between current observations and history.
"""


class LegacyObservationAdapter:
    def __init__(self, gym_env):
        self.env = gym_env
        self.unwrapped = gym_env.unwrapped
        self.num_envs = self.unwrapped.num_envs
        self.num_actions = self.unwrapped.action_manager.total_action_dim
        self.device = self.unwrapped.device
        self.max_episode_length = self.unwrapped.max_episode_length
        self.cfg = self.unwrapped.cfg
        self._observations = None

    @property
    def episode_length_buf(self):
        return self.unwrapped.episode_length_buf

    @episode_length_buf.setter
    def episode_length_buf(self, value):
        self.unwrapped.episode_length_buf = value

    def reset(self):
        obs, extra = self.env.reset()
        self._observations = obs
        return obs["policy"], {**extra, "observations": obs}

    def get_observations(self):
        if self._observations is None:
            return self.reset()
        return self._observations["policy"], {"observations": self._observations}

    def step(self, actions):
        obs, reward, terminated, truncated, extra = self.env.step(actions)
        self._observations = obs
        extra = {**extra, "observations": obs}
        if not self.cfg.is_finite_horizon:
            extra["time_outs"] = truncated
        return obs["policy"], reward, (terminated | truncated).long(), extra

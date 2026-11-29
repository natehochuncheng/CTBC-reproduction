import unittest
from types import SimpleNamespace

import gymnasium as gym
import torch

from ctbc_action_mixer import CTBCActionMixer
from ctbc_gym_wrapper import CTBCActionWrapper


class DummyEnv(gym.Env):
    def __init__(self):
        self.num_envs = 2
        self.device = "cpu"
        self.scene = {"contact_forces": SimpleNamespace(data=SimpleNamespace(net_forces_w=torch.zeros(2, 2, 3)))}
        self.count = 0

    def reset(self, **kwargs):
        self.count = 0
        return {"policy": torch.ones(2, 1)}, {}

    def step(self, actions):
        self.count += 1
        terminated = torch.tensor([self.count == 4, False])
        return {"policy": torch.ones(2, 1)}, torch.zeros(2), terminated, torch.zeros(2, dtype=torch.bool), {}


class WrapperTests(unittest.TestCase):
    def test_training_side_fusion_and_per_environment_reset(self):
        env = DummyEnv()
        mixer = CTBCActionMixer(2, "cpu", dt=0.1, hip_amplitude=0.1, action_scale=0.25,
                                hip_indices=(2, 3), knee_indices=(4, 5), leg_signs=(1, -1),
                                anneal_horizon=10)
        wrapper = CTBCActionWrapper(env, mixer, (0, 1))
        wrapper.reset()
        env.scene["contact_forces"].data.net_forces_w[:, 0, 0] = 40
        action = torch.zeros(2, 8)
        for _ in range(4):
            obs, _, _, _, info = wrapper.step(action)
        # First sample is ignored after reset; fourth establishes three frames.
        self.assertEqual(info["ctbc"]["state"]["active_leg"].tolist(), [0, 0])
        self.assertEqual(list(obs), ["policy"])
        _, _, _, _, info = wrapper.step(action)
        self.assertFalse(mixer.contact.history[0].any().item())
        self.assertTrue(mixer.contact.history[1].all(dim=-1)[0].item())
        self.assertEqual(info["ctbc"]["state"]["selected"][0].item(), -1)
        wrapper.set_training_iteration(10)
        _, _, _, _, info = wrapper.step(action)
        torch.testing.assert_close(info["ctbc"]["fused_action"], action)


if __name__ == "__main__":
    unittest.main()

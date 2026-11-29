import unittest
from types import SimpleNamespace

import torch

from ctbc_legacy_adapter import LegacyObservationAdapter


class FakeEnvironment:
    def __init__(self):
        self.unwrapped = self
        self.num_envs = 2
        self.device = "cpu"
        self.max_episode_length = 100
        self.action_manager = SimpleNamespace(total_action_dim=8)
        self.cfg = SimpleNamespace(is_finite_horizon=False)
        self.episode_length_buf = torch.zeros(2)
        self.count = 0

    def reset(self):
        self.count += 1
        return {"policy": torch.full((2, 1), float(self.count)), "obsHistory": torch.tensor([self.count])}, {}

    def step(self, actions):
        self.count += 1
        return ({"policy": torch.full((2, 1), float(self.count)), "obsHistory": torch.tensor([self.count])},
                torch.ones(2), torch.tensor([True, False]), torch.tensor([False, True]), {})


class AdapterTests(unittest.TestCase):
    def test_reads_reuse_same_sample_and_done_flags(self):
        env = FakeEnvironment()
        adapted = LegacyObservationAdapter(env)
        obs, extra = adapted.get_observations()
        again, again_extra = adapted.get_observations()
        self.assertEqual(env.count, 1)
        self.assertIs(obs, again)
        self.assertIs(extra["observations"], again_extra["observations"])
        obs, _, done, extra = adapted.step(torch.zeros(2, 8))
        self.assertEqual(done.tolist(), [1, 1])
        self.assertEqual(extra["time_outs"].tolist(), [False, True])
        self.assertIs(adapted.get_observations()[0], obs)
        self.assertEqual(env.count, 2)


if __name__ == "__main__":
    unittest.main()

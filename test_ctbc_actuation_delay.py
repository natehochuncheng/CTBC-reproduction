import unittest
from types import SimpleNamespace

import torch

from ctbc_actuation_delay import PhysicsStepActionDelay


class TargetSink:
    def set_joint_position_target(self, value, joint_ids):
        self.position = value.clone()

    def set_joint_velocity_target(self, value, joint_ids):
        self.velocity = value.clone()


class DelayTests(unittest.TestCase):
    def test_per_environment_delay_and_partial_reset(self):
        sink = TargetSink()
        pos = SimpleNamespace(action_dim=6, processed_actions=torch.zeros(2, 6), _asset=sink, _joint_ids=list(range(6)))
        vel = SimpleNamespace(action_dim=2, processed_actions=torch.zeros(2, 2), _asset=sink, _joint_ids=[6, 7])
        manager = SimpleNamespace(active_terms=["joint_pos", "joint_vel"], get_term=lambda name: pos if name == "joint_pos" else vel)
        env = SimpleNamespace(action_manager=manager, cfg=SimpleNamespace(sim=SimpleNamespace(dt=0.005)), num_envs=2, device="cpu")
        delay = PhysicsStepActionDelay(env)
        delay.buffer.set_time_lag(torch.tensor([0, 2]))
        for step in range(4):
            pos.processed_actions.fill_(step)
            vel.processed_actions.fill_(step + 10)
            manager.apply_action()
        self.assertEqual(sink.position[:, 0].tolist(), [3.0, 1.0])
        self.assertEqual(sink.velocity[:, 0].tolist(), [13.0, 11.0])
        delay.reset(torch.tensor([False, True]))
        self.assertEqual(delay.buffer.time_lags[0].item(), 0)
        self.assertIn(delay.buffer.time_lags[1].item(), range(5))
        delay.buffer.set_time_lag(torch.tensor([0, 2], dtype=torch.int32))
        pos.processed_actions.fill_(9)
        vel.processed_actions.fill_(19)
        manager.apply_action()
        self.assertEqual(sink.position[:, 0].tolist(), [9.0, 9.0])
        self.assertEqual(sink.velocity[:, 0].tolist(), [19.0, 19.0])


if __name__ == "__main__":
    unittest.main()

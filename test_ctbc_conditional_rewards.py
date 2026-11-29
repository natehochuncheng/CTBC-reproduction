import unittest

import torch

from ctbc_conditional_rewards import feet_air_time, feet_clearance, feet_contact_number, target_position_tracking


class ConditionalRewardTests(unittest.TestCase):
    def test_gate_and_target_formula(self):
        q = torch.tensor([[0., 0.], [3., 4.], [3., 4.]])
        target = torch.zeros_like(q)
        out = target_position_tracking(q, target, torch.tensor([True, True, False]))
        torch.testing.assert_close(out, torch.tensor([1., torch.exp(torch.tensor(-10.)) - 1., 0.]))

    def test_contact_and_air_time(self):
        gate = torch.tensor([True, False])
        contacts = torch.tensor([[True, True], [False, True]])
        stance = torch.tensor([[True, False], [False, True]])
        torch.testing.assert_close(feet_contact_number(contacts, stance, gate), torch.tensor([-0.3, 0.]))
        air = torch.tensor([[0.7, 0.2], [0.4, 0.3]])
        landed = torch.tensor([[True, False], [True, True]])
        torch.testing.assert_close(feet_air_time(air, landed, gate), torch.tensor([0.5, 0.]))

    def test_clearance_is_strict_and_swing_only(self):
        height = torch.tensor([[0.1, 0.2], [0.15, 0.19], [0.15, 0.19]])
        swing = torch.tensor([[True, True], [True, False], [True, True]])
        gate = torch.tensor([True, True, False])
        torch.testing.assert_close(feet_clearance(height, swing, gate, minimum=0.1, maximum=0.2),
                                   torch.tensor([0., 1., 0.]))


if __name__ == "__main__":
    unittest.main()

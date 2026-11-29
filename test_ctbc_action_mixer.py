import unittest
import torch

from ctbc_action_mixer import CTBCActionMixer


def make_mixer(n=2):
    return CTBCActionMixer(n, "cpu", dt=0.1, period=0.6, hip_amplitude=0.1,
                           action_scale=0.25, hip_indices=(2, 3), knee_indices=(4, 5),
                           leg_signs=(1, -1), anneal_horizon=10)


class MixerTests(unittest.TestCase):
    def test_four_ablations_keep_action_and_reward_paths_distinct(self):
        actions = torch.zeros(1, 8)
        no_force = torch.zeros(1, 2, 2)
        force = torch.tensor([[[40., 0.], [0., 0.]]])
        for triggered in (True, False):
            for feedforward in (True, False):
                with self.subTest(triggered=triggered, feedforward=feedforward):
                    mixer = make_mixer(1)
                    mixer.contact_trigger, mixer.feedforward = triggered, feedforward
                    for _ in range(4):
                        mixed, state = mixer.mix(actions, force, iteration=0)
                    self.assertEqual(state["active_leg"].item(), 0)
                    self.assertEqual(state["reward_gate"].item(), True)
                    self.assertGreater(state["reference_action"].abs().sum().item(), 0)
                    self.assertEqual(bool(mixed.abs().sum().item()), feedforward)
                    mixer.reset(torch.tensor([True]))
                    mixed, state = mixer.mix(actions, no_force, iteration=0)
                    self.assertEqual(state["active_leg"].item(), -1 if triggered else 0)
                    self.assertFalse(state["reward_gate"].item())
                    if not triggered:
                        for _ in range(6):
                            mixed, state = mixer.mix(actions, no_force, iteration=0)
                        self.assertEqual(state["active_leg"].item(), 1)

    def test_stable_trigger_alternation_and_rearming(self):
        mixer = make_mixer(1)
        action = torch.zeros(1, 8)
        force = torch.tensor([[[40., 0.], [0., 0.]]])
        for _ in range(3):
            mixed, info = mixer.mix(action, force, iteration=0)
        self.assertEqual(info["active_leg"].item(), 0)
        mixed, _ = mixer.mix(action, force, iteration=0)
        self.assertGreater(mixed[0, 2].item(), 0)
        self.assertAlmostEqual(mixed[0, 4].item(), 2 * mixed[0, 2].item())
        for _ in range(4):
            mixer.mix(action, force, iteration=0)
        mixed, _ = mixer.mix(action, force, iteration=0)
        mixed, info = mixer.mix(action, force, iteration=0)
        self.assertEqual(info["active_leg"].item(), 1)
        self.assertLess(mixed[0, 3].item(), 0)
        self.assertAlmostEqual(mixed[0, 5].item(), 2 * mixed[0, 3].item())
        for _ in range(4):
            mixer.mix(action, force, iteration=0)
        self.assertEqual(mixer.state.item(), mixer.HOLD)
        mixer.mix(action, force, iteration=0)
        self.assertEqual(mixer.state.item(), mixer.HOLD)
        mixer.mix(action, torch.zeros_like(force), iteration=0)
        self.assertEqual(mixer.state.item(), mixer.WAIT)

    def test_partial_reset_and_annealed_action(self):
        mixer = make_mixer()
        actions = torch.ones(2, 8)
        force = torch.tensor([[[40., 0.], [0., 0.]], [[0., 0.], [40., 0.]]])
        for _ in range(4):
            mixed, _ = mixer.mix(actions, force, iteration=0)
        self.assertFalse(torch.equal(mixed, actions))
        mixed, _ = mixer.mix(actions, force, iteration=10, reset_mask=torch.tensor([True, False]))
        torch.testing.assert_close(mixed, actions)
        self.assertEqual(mixer.state[0].item(), mixer.WAIT)
        self.assertEqual(mixer.state[1].item(), mixer.LEAD)
        self.assertFalse(mixer.contact.history[0].any().item())


if __name__ == "__main__":
    unittest.main()

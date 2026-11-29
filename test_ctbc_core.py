import unittest

import torch

from ctbc_core import BatchedContactFilter, annealed_weight, feedforward_reference, select_initial_leg, update_contact_history


class ContactTests(unittest.TestCase):
    def test_three_consecutive_frames_and_threshold_boundary(self):
        history = torch.zeros((1, 2, 3), dtype=torch.bool)
        forces = torch.tensor([[[30.0, 0.0], [0.0, 31.0]]])
        for _ in range(2):
            history, _, now, stable = update_contact_history(history, forces)
            self.assertEqual(now.tolist(), [[False, True]])
            self.assertEqual(stable.tolist(), [[False, False]])
        history, _, _, stable = update_contact_history(history, forces)
        self.assertEqual(stable.tolist(), [[False, True]])
        forces[0, 1] = 0
        _, _, _, stable = update_contact_history(history, forces)
        self.assertFalse(stable.any().item())

    def test_leg_selection_and_unspecified_cases(self):
        magnitudes = torch.tensor([[40., 5.], [40., 50.], [45., 50.], [40., 50.], [50., 50.], [0., 0.]])
        current = torch.tensor([[1, 0], [1, 1], [1, 1], [1, 1], [1, 1], [0, 0]], dtype=torch.bool)
        stable = torch.tensor([[0, 0], [1, 0], [1, 1], [0, 0], [1, 1], [0, 0]], dtype=torch.bool)
        self.assertEqual(select_initial_leg(magnitudes, current, stable).tolist(), [0, 0, 1, -2, -2, -1])

    def test_vectorized_reset_clears_only_done_environment(self):
        filt = BatchedContactFilter(2, "cpu")
        forces = torch.tensor([[[31., 0.], [0., 0.]], [[0., 0.], [0., 32.]]])
        for _ in range(3):
            _, _, stable, _ = filt.step(forces)
        self.assertEqual(stable.tolist(), [[True, False], [False, True]])
        _, current, stable, choice = filt.step(forces, torch.tensor([True, False]))
        self.assertEqual(current.tolist(), [[False, False], [False, True]])
        self.assertEqual(stable.tolist(), [[False, False], [False, True]])
        self.assertEqual(choice.tolist(), [-1, 1])
        for _ in range(2):
            _, _, stable, _ = filt.step(forces)
            self.assertFalse(stable[0, 0].item())
        _, _, stable, _ = filt.step(forces)
        self.assertTrue(stable[0, 0].item())

    def test_force_xy_magnitude_and_sloped_surface_limit(self):
        filt = BatchedContactFilter(2, "cpu")
        # Equal horizontal magnitudes remain equal under a yaw rotation. A
        # sloped ground normal also has an xy component and may cross threshold.
        forces = torch.tensor([[[40., 0.], [0., 0.]], [[24., 32.], [0., 0.]]])
        magnitude, current, _, _ = filt.step(forces)
        torch.testing.assert_close(magnitude[:, 0], torch.tensor([40., 40.]))
        self.assertEqual(current[:, 0].tolist(), [True, True])

    def test_invalid_threshold_and_inconsistent_state(self):
        with self.assertRaises(ValueError):
            BatchedContactFilter(1, "cpu", float("nan"))
        with self.assertRaises(ValueError):
            select_initial_leg(torch.tensor([[1., 0.]]), torch.tensor([[False, False]]), torch.tensor([[True, False]]))


class TrajectoryTests(unittest.TestCase):
    def test_pulse_and_annealing(self):
        times = torch.tensor([-0.1, 0.0, 0.3, 0.6, 0.7])
        pulse = feedforward_reference(times, amplitude=0.2)
        torch.testing.assert_close(pulse, torch.tensor([0., 0., 0.4, 0., 0.]), atol=1e-6, rtol=0)
        self.assertEqual([annealed_weight(i, 0.8, 100) for i in (0, 50, 100, 200)], [0.8, 0.4, 0.0, 0.0])


if __name__ == "__main__":
    unittest.main()

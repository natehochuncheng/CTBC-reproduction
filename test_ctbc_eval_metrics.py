import unittest

import torch

from ctbc_eval_metrics import PAPER_STEP_HEIGHTS_CM, StairSuccessTracker, choose_tread_start


class StairSuccessTrackerTests(unittest.TestCase):
    def test_starts_on_a_full_tread_and_rejects_wheel_overlap(self):
        start, previous, target = choose_tread_start([-3.75, -3.25], 0.5)
        self.assertAlmostEqual(start - 0.02144, (previous + target) / 2)
        with self.assertRaises(ValueError):
            choose_tread_start([-3.75, -3.50], 0.25)

    def test_first_outcome_survives_auto_reset_and_timeout(self):
        tracker = StairSuccessTracker(3, "cpu", success_distance_m=1.0, max_steps=2, step_dt=0.02)
        tracker.update(torch.tensor([1.1, 0.2, 0.3]), torch.tensor([False, True, False]), torch.zeros(3, dtype=torch.bool))
        self.assertIsNone(tracker.summary()["success_rate"])
        # Reset positions/termination flags cannot alter earlier results.
        tracker.update(torch.tensor([0.0, 10.0, 0.5]), torch.zeros(3, dtype=torch.bool), torch.zeros(3, dtype=torch.bool))
        result = tracker.summary()
        self.assertEqual((result["success"], result["failure"], result["unfinished"]), (1, 2, 0))
        self.assertAlmostEqual(result["success_rate"], 1 / 3)
        self.assertEqual(tracker.first_end_step.tolist(), [0, 1, 2])
        self.assertEqual(PAPER_STEP_HEIGHTS_CM, (8, 10, 12, 15, 18, 20, 22))
        with self.assertRaises(RuntimeError):
            tracker.update(torch.zeros(3), torch.zeros(3, dtype=torch.bool), torch.zeros(3, dtype=torch.bool))

    def test_success_before_subsequent_fall_and_explicit_parameters(self):
        with self.assertRaises(ValueError):
            StairSuccessTracker(1, "cpu", success_distance_m=0, max_steps=1, step_dt=0.02)
        tracker = StairSuccessTracker(1, "cpu", success_distance_m=1, max_steps=1, step_dt=0.02)
        tracker.update(torch.tensor([1.1]), torch.tensor([True]), torch.tensor([False]))
        self.assertEqual(tracker.summary()["success"], 1)


if __name__ == "__main__":
    unittest.main()

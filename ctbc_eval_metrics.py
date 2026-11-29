"""Provisional staircase evaluation bookkeeping, without running a simulator.

The paper specifies test heights, 100 parallel environments and randomized
evaluation, but does not fully specify geometric success criteria. Callers
must choose and record a forward-distance threshold and time limit. Progress is
sampled BEFORE env.step so auto-reset positions never count as successes.
"""
import math

import torch

PAPER_STEP_HEIGHTS_CM = (8, 10, 12, 15, 18, 20, 22)


def choose_tread_start(risers_m, tread_width_m, *, wheel_radius_m=0.127, wheel_offset_x_m=-0.02144):
    """Nominally center the wheel on the first complete tread before a riser."""
    if len(risers_m) < 2 or not math.isfinite(tread_width_m) or tread_width_m <= 0:
        raise ValueError("Two risers and a positive tread width are required")
    previous, target = float(risers_m[0]), float(risers_m[1])
    if not math.isfinite(previous) or not math.isfinite(target) or target <= previous:
        raise ValueError("Risers must be finite and ordered in the travel direction")
    start_x = target - tread_width_m / 2 - wheel_offset_x_m
    wheel_x = start_x + wheel_offset_x_m
    if wheel_x - previous <= wheel_radius_m or target - wheel_x <= wheel_radius_m:
        raise ValueError("Tread too narrow for the nominal wheel without edge overlap")
    return start_x, previous, target


class StairSuccessTracker:
    def __init__(self, num_envs, device, *, success_distance_m, max_steps, step_dt):
        if (num_envs < 1 or max_steps < 1 or not math.isfinite(success_distance_m)
                or success_distance_m <= 0 or not math.isfinite(step_dt) or step_dt <= 0):
            raise ValueError("positive trial count, distance, duration and step duration required")
        self.num_envs = num_envs
        self.target = success_distance_m
        self.max_steps = max_steps
        self.dt = step_dt
        self.elapsed = 0
        self.status = torch.zeros(num_envs, dtype=torch.int8, device=device)  # 0 active, 1 success, 2 fail
        self.first_end_step = torch.full((num_envs,), -1, dtype=torch.long, device=device)

    def update(self, progress_before_step, terminated, truncated):
        if self.elapsed >= self.max_steps:
            raise RuntimeError("trial time already elapsed")
        if progress_before_step.shape != (self.num_envs,) or not torch.isfinite(progress_before_step).all():
            raise ValueError("progress must be finite [num_envs] measured before the step")
        if terminated.shape != (self.num_envs,) or truncated.shape != (self.num_envs,):
            raise ValueError("termination masks must have shape [num_envs]")
        if terminated.dtype != torch.bool or truncated.dtype != torch.bool:
            raise ValueError("termination masks must be boolean")
        active = self.status == 0
        # The robot was alive when progress_before_step was sampled; a terminal
        # event on the subsequent physics step does not erase a prior success.
        success = active & (progress_before_step >= self.target)
        failure = active & ~success & (terminated | truncated | (self.elapsed + 1 == self.max_steps))
        self.status[success] = 1
        self.status[failure] = 2
        self.first_end_step[success] = self.elapsed
        self.first_end_step[failure] = self.elapsed + 1
        self.elapsed += 1

    def summary(self):
        success = int((self.status == 1).sum().item())
        failure = int((self.status == 2).sum().item())
        unfinished = self.num_envs - success - failure
        return {"num_envs": self.num_envs, "success": success, "failure": failure,
                "unfinished": unfinished,
                "success_rate": success / self.num_envs if not unfinished else None,
                "success_distance_m": self.target, "max_steps": self.max_steps,
                "step_dt_s": self.dt,
                "note": "Forward-distance success threshold and time limit are explicitly assumed; paper details unspecified."}

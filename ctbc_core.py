"""Paper-derived CTBC primitives; not yet connected to an Isaac Lab task.

Inputs and outputs are batched PyTorch tensors. This module deliberately does
not invent gait transitions, controller signs, amplitudes, or annealing
duration absent from the paper.
"""
import math

import torch


def update_contact_history(history: torch.Tensor, horizontal_forces: torch.Tensor, threshold: float = 30.0):
    """Update three binary frames and report instantaneous and stable contacts.

    history: bool [environment, 2 wheels, 3 frames], oldest first.
    horizontal_forces: [environment, 2 wheels, 2] in newtons, same frame.
    Call frequency must be explicitly fixed by the integrating task.
    """
    if history.ndim != 3 or history.shape[1:] != (2, 3) or history.dtype != torch.bool:
        raise ValueError("history must be bool [num_envs, 2, 3]")
    if horizontal_forces.shape != (*history.shape[:2], 2):
        raise ValueError("horizontal_forces must be [num_envs, 2, 2]")
    if history.device != horizontal_forces.device or not math.isfinite(threshold) or threshold <= 0:
        raise ValueError("inputs must share a device and threshold must be positive")
    if not torch.isfinite(horizontal_forces).all():
        raise ValueError("contact forces must be finite")
    magnitudes = torch.linalg.vector_norm(horizontal_forces, dim=-1)
    current = magnitudes > threshold
    updated = torch.cat((history[..., 1:], current.unsqueeze(-1)), dim=-1)
    return updated, magnitudes, current, updated.all(dim=-1)


def select_initial_leg(magnitudes: torch.Tensor, current: torch.Tensor, stable: torch.Tensor):
    """Choose left=0, right=1, no contact=-1, unresolved=-2.

    Single instantaneous contact is selected immediately as one reading of
    the text. For two contacts: stable-only leg wins; if both are stable,
    stronger instantaneous force wins. Two unstable contacts or exact force
    ties are unresolved because the paper does not specify the tie case.
    This is a decision helper, not the complete paper gait state machine.
    """
    if magnitudes.ndim != 2 or magnitudes.shape[1] != 2 or current.shape != magnitudes.shape or stable.shape != magnitudes.shape:
        raise ValueError("inputs must have shape [num_envs, 2]")
    if current.dtype != torch.bool or stable.dtype != torch.bool:
        raise ValueError("contact flags must be boolean")
    if magnitudes.device != current.device or magnitudes.device != stable.device:
        raise ValueError("inputs must share a device")
    if not torch.isfinite(magnitudes).all() or (magnitudes < 0).any() or (stable & ~current).any():
        raise ValueError("invalid force magnitude or inconsistent stable contact")
    result = torch.full((magnitudes.shape[0],), -1, dtype=torch.long, device=magnitudes.device)
    single = current.sum(dim=1) == 1
    result[single] = current[single].to(torch.int64).argmax(dim=1)
    both = current.all(dim=1)
    result[both] = -2
    unique_stable = both & (stable.sum(dim=1) == 1)
    result[unique_stable] = stable[unique_stable].to(torch.int64).argmax(dim=1)
    both_stable = both & stable.all(dim=1)
    unequal = both_stable & (magnitudes[:, 0] != magnitudes[:, 1])
    result[unequal] = magnitudes[unequal].argmax(dim=1)
    return result


class BatchedContactFilter:
    """Three-frame contact history for independent vectorized environments.

    Feed it one sample per documented control step. On an auto-reset step,
    pass the done mask: reset environments are cleared and ignored for that
    sample, because simulator contact data may refer to the new episode.
    The caller must use its own gait logic to prevent repeated triggering.
    """

    def __init__(self, num_envs: int, device: str | torch.device, threshold: float = 30.0):
        if num_envs <= 0 or not math.isfinite(threshold) or threshold <= 0:
            raise ValueError("num_envs and finite threshold must be positive")
        self.history = torch.zeros((num_envs, 2, 3), dtype=torch.bool, device=device)
        self.threshold = threshold

    def reset(self, reset_mask: torch.Tensor):
        if reset_mask.shape != (self.history.shape[0],) or reset_mask.dtype != torch.bool:
            raise ValueError("reset mask must be bool [num_envs]")
        if reset_mask.device != self.history.device:
            raise ValueError("reset mask must share the history device")
        self.history[reset_mask] = False

    def step(self, horizontal_forces: torch.Tensor, reset_mask: torch.Tensor | None = None):
        if reset_mask is not None:
            self.reset(reset_mask)
            if horizontal_forces.shape != (*self.history.shape[:2], 2):
                raise ValueError("horizontal_forces must be [num_envs, 2, 2]")
            horizontal_forces = torch.where(reset_mask[:, None, None], 0.0, horizontal_forces)
        self.history, magnitude, current, stable = update_contact_history(
            self.history, horizontal_forces, self.threshold
        )
        selected = select_initial_leg(magnitude, current, stable)
        return magnitude, current, stable, selected


def feedforward_reference(time_s: torch.Tensor, amplitude: float, period_s: float = 0.6):
    """Return one finite-duration A*(1-cos(2*pi*t/T)) trajectory pulse.

    Amplitude and joint direction are integration parameters, not paper values.
    Values outside [0,T] are zero. No joint-space mapping is implied.
    """
    if period_s <= 0 or not math.isfinite(period_s) or not math.isfinite(amplitude):
        raise ValueError("period must be positive and parameters must be finite")
    if not torch.isfinite(time_s).all():
        raise ValueError("time must be finite")
    phase = torch.clamp(time_s / period_s, 0.0, 1.0)
    pulse = amplitude * (1.0 - torch.cos(2.0 * math.pi * phase))
    return torch.where((time_s >= 0) & (time_s <= period_s), pulse, torch.zeros_like(pulse))


def annealed_weight(iteration: int, initial_weight: float, horizon: int):
    """Paper Eq. 4, with explicit nonnegative iteration and positive horizon."""
    if iteration < 0 or horizon <= 0 or initial_weight < 0 or not math.isfinite(initial_weight):
        raise ValueError("invalid annealing parameters")
    return max(0.0, initial_weight * (1.0 - iteration / horizon))

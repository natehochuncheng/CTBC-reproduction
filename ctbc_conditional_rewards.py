"""Contact-conditioned reward terms transcribed from CTBC Table II.

The gait state machine must provide the per-environment contact/maneuver gate,
per-wheel stance/swing flags and touchdown events. The paper does not fully
specify how long the gate is latched, nor clearance bounds; callers must set
and record those choices. Returned values are *unweighted* per-step terms;
the Isaac Lab reward manager is responsible for coefficients and dt scaling.
"""
import torch


def _check_gate(gate, batch):
    if gate.shape != (batch,) or gate.dtype != torch.bool:
        raise ValueError("gate must be boolean [num_envs]")


def target_position_tracking(q, q_target, gate):
    if q.ndim != 2 or q.shape != q_target.shape:
        raise ValueError("joint positions and target must have shape [num_envs, dofs]")
    _check_gate(gate, q.shape[0])
    distance = torch.linalg.vector_norm(q - q_target, dim=-1)
    value = torch.exp(-2.0 * distance) - 0.2 * distance
    return torch.where(gate, value, 0.0)


def feet_air_time(air_time, first_contact, gate):
    if air_time.ndim != 2 or air_time.shape[1] != 2 or first_contact.shape != air_time.shape:
        raise ValueError("air time and touchdown must be [num_envs, 2]")
    if first_contact.dtype != torch.bool or (air_time < 0).any():
        raise ValueError("touchdown must be boolean and air time nonnegative")
    _check_gate(gate, air_time.shape[0])
    value = (torch.clamp(air_time, max=0.5) * first_contact).sum(dim=-1)
    return torch.where(gate, value, 0.0)


def feet_contact_number(contact, stance, gate):
    if contact.ndim != 2 or contact.shape[1] != 2 or stance.shape != contact.shape:
        raise ValueError("contact and stance must be [num_envs, 2]")
    if contact.dtype != torch.bool or stance.dtype != torch.bool:
        raise ValueError("contact and stance must be boolean")
    _check_gate(gate, contact.shape[0])
    value = torch.where(contact == stance, 1.0, -1.3).sum(dim=-1)
    return torch.where(gate, value, 0.0)


def feet_clearance(height, swing, gate, *, minimum, maximum):
    if height.ndim != 2 or height.shape[1] != 2 or swing.shape != height.shape:
        raise ValueError("height and swing must be [num_envs, 2]")
    if swing.dtype != torch.bool or not minimum < maximum:
        raise ValueError("swing must be boolean and minimum less than maximum")
    _check_gate(gate, height.shape[0])
    value = (swing & (height > minimum) & (height < maximum)).sum(dim=-1).to(height.dtype)
    return torch.where(gate, value, 0.0)

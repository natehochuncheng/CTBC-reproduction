"""Vectorized CTBC-inspired action fusion for integration experiments.

The paper does not fully specify timing for the contralateral leg or rearming.
This implementation explicitly assumes one 0.6 s lead-leg pulse, then one 0.6 s
opposite-leg pulse, and requires both contacts to clear before rearming. These
are implementation hypotheses, not verified author code.
"""
import math

import torch

from ctbc_core import BatchedContactFilter, annealed_weight, feedforward_reference


class CTBCActionMixer:
    WAIT, LEAD, FOLLOW, HOLD = range(4)

    def __init__(self, num_envs, device, *, dt, hip_amplitude, action_scale,
                 hip_indices, knee_indices, leg_signs, anneal_horizon,
                 initial_weight=1.0, feedback_weight=1.0, threshold=30.0,
                 period=0.6, contact_trigger=True, feedforward=True):
        vals = (dt, hip_amplitude, action_scale, initial_weight, feedback_weight, threshold, period)
        if any(not math.isfinite(v) for v in vals) or dt <= 0 or action_scale <= 0 or period <= 0:
            raise ValueError("finite values and positive dt, action scale, and period required")
        if hip_amplitude < 0 or initial_weight < 0 or anneal_horizon <= 0:
            raise ValueError("invalid amplitude or annealing configuration")
        indices = tuple(hip_indices) + tuple(knee_indices)
        if len(hip_indices) != 2 or len(knee_indices) != 2 or len(leg_signs) != 2:
            raise ValueError("left and right joint indices and signs must be specified")
        if len(set(indices)) != 4 or any(not isinstance(i, int) or not 0 <= i < 8 for i in indices):
            raise ValueError("four distinct joint indices in the 8-dimensional action are required")
        if any(s not in (-1, 1) for s in leg_signs):
            raise ValueError("joint signs must be +1 or -1")
        self.contact = BatchedContactFilter(num_envs, device, threshold)
        self.state = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.lead = torch.full((num_envs,), -1, dtype=torch.long, device=device)
        self.elapsed = torch.zeros(num_envs, device=device)
        self.dt, self.period, self.amplitude, self.action_scale = dt, period, hip_amplitude, action_scale
        self.hip_indices, self.knee_indices, self.leg_signs = tuple(hip_indices), tuple(knee_indices), tuple(leg_signs)
        self.anneal_horizon, self.initial_weight, self.feedback_weight = anneal_horizon, initial_weight, feedback_weight
        self.contact_trigger, self.feedforward = bool(contact_trigger), bool(feedforward)

    def reset(self, mask):
        self.contact.reset(mask)
        self.state[mask] = self.WAIT
        self.lead[mask] = -1
        self.elapsed[mask] = 0.0

    def mix(self, policy_actions, force_xy, *, iteration, reset_mask=None):
        n = self.state.shape[0]
        if policy_actions.shape != (n, 8) or policy_actions.device != self.state.device:
            raise ValueError("policy actions must be [num_envs, 8] on the mixer device")
        if not torch.isfinite(policy_actions).all():
            raise ValueError("policy actions must be finite")
        if reset_mask is not None:
            self.reset(reset_mask)
        magnitude, current, stable, selected = self.contact.step(force_xy, reset_mask)
        weight = annealed_weight(iteration, self.initial_weight, self.anneal_horizon)

        # This test configuration requires three stable frames before a pulse.
        # It is an explicit interpretation of the paper's ambiguous timing.
        candidate = selected.clamp(min=0)
        qualifies = (selected >= 0) & stable.gather(1, candidate[:, None]).squeeze(1)
        # In the no-trigger ablation the paper describes repetitive lifting but
        # omits its exact phase. Begin with left and alternate 0.6 s pulses.
        begin = (self.state == self.WAIT) & (qualifies if self.contact_trigger else torch.ones_like(qualifies))
        self.state[begin] = self.LEAD
        self.lead[begin] = selected[begin] if self.contact_trigger else 0
        self.elapsed[begin] = 0.0

        mixed = policy_actions * self.feedback_weight
        active = (self.state == self.LEAD) | (self.state == self.FOLLOW)
        leg = torch.where(self.state == self.FOLLOW, 1 - self.lead, self.lead)
        pulse = feedforward_reference(self.elapsed, self.amplitude, self.period) * weight
        # Without action feedforward, keep an unannealed nominal target for the
        # indirect target-position reward. This is an unverified paper detail.
        reward_pulse = pulse if self.feedforward else feedforward_reference(self.elapsed, self.amplitude, self.period)
        reference = torch.zeros_like(policy_actions)
        for side in (0, 1):
            selected_side = active & (leg == side)
            offset = torch.where(selected_side, pulse * self.leg_signs[side] / self.action_scale, 0.0)
            target_offset = torch.where(selected_side, reward_pulse * self.leg_signs[side] / self.action_scale, 0.0)
            reference[:, self.hip_indices[side]] += target_offset
            reference[:, self.knee_indices[side]] += 2.0 * target_offset
            if self.feedforward:
                mixed[:, self.hip_indices[side]] += offset
                mixed[:, self.knee_indices[side]] += 2.0 * offset

        self.elapsed[active] += self.dt
        finished = active & (self.elapsed >= self.period - 1e-7)
        finish_lead = finished & (self.state == self.LEAD)
        finish_follow = finished & (self.state == self.FOLLOW)
        self.state[finish_lead] = self.FOLLOW
        self.state[finish_follow] = self.HOLD if self.contact_trigger else self.LEAD
        self.elapsed[finished] = 0.0
        clear = (self.state == self.HOLD) & ~current.any(dim=1)
        self.state[clear] = self.WAIT
        self.lead[clear] = -1
        return mixed, {"magnitude": magnitude, "current": current, "stable": stable,
                       "selected": selected, "active_leg": torch.where(active, leg, -1),
                       "pulse": torch.where(active, pulse, 0.0) if self.feedforward else torch.zeros_like(pulse),
                       "reward_gate": active if self.contact_trigger else (active & current.any(dim=1)),
                       "reference_action": reference,
                       "weight": weight, "state": self.state.clone()}

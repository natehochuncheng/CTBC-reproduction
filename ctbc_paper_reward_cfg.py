"""Opt-in provisional paper-table rewards for a terrain smoke test.

Unpublished definitions and thresholds remain assumptions, not confirmed
author settings.
"""
from isaaclab.envs import mdp
from isaaclab.managers import RewardTermCfg, SceneEntityCfg

import ctbc_isaac_reward_terms as conditioned
import ctbc_paper_reward_terms as terms


def apply_paper_reward_subset(cfg, *, stage, base_height_target, minimum_clearance, maximum_clearance):
    if stage not in (1, 2) or not minimum_clearance < maximum_clearance:
        raise ValueError("stage must be 1/2 and clearance bounds must be ordered")
    for name, value in list(vars(cfg.rewards).items()):
        if isinstance(value, RewardTermCfg):
            setattr(cfg.rewards, name, None)

    specs = {
        "paper_vx": (terms.linear_velocity_tracking, 1.2, {"axis": 0}),
        "paper_vy": (terms.linear_velocity_tracking, 1.0, {"axis": 1}),
        "paper_wz": (terms.yaw_velocity_tracking, 1.0, {}),
        "paper_default_pose": (terms.leg_default_pose, -1.0, {}),
        "paper_base_height": (terms.terrain_relative_base_height, -20.0, {"target": base_height_target}),
        "paper_orientation": (terms.orientation, -12.0, {}),
        "paper_opposite_base_velocity": (terms.opposite_base_velocity, -40.0, {}),
        "paper_wheel_spin": (terms.wheel_spin, -5.0, {"wheel_radius": 0.127}),
        # The paper omits these thresholds, widths and potential definitions.
        # Values here are explicitly provisional, not paper-specified settings.
        "paper_vx_potential": (terms.potential_progress, 1.0, {"axis": 0}),
        "paper_vy_potential": (terms.potential_progress, 0.8, {"axis": 1}),
        "paper_wz_potential": (terms.potential_progress, 0.5, {"axis": 2}),
        "paper_nominal_foot": (terms.nominal_foot_position, 1.0,
                               {"nominal_z": -0.65, "sigma_z": 0.1, "sigma_v": 1.0}),
        "paper_feet_distance": (terms.feet_distance, -10.0, {"minimum": 0.1, "maximum": 1.0}),
        "paper_wheel_zero_velocity": (terms.wheel_zero_velocity, 0.5, {}),
        "paper_opposite_wheel_velocity": (terms.opposite_wheel_velocity, -2.0, {}),
        "paper_collision": (mdp.undesired_contacts, -50.0,
                            {"sensor_cfg": SceneEntityCfg("contact_forces", body_names=["abad_.*", "hip_.*", "knee_.*", "base_Link"]), "threshold": 1.0}),
        "paper_wheel_force_limit": (terms.wheel_force_limit, -5.0, {"maximum": 100.0}),
        # Use positive violation with a negative coefficient; the printed table
        # contains two negative signs that would otherwise reward violations.
        "paper_joint_limits": (mdp.joint_pos_limits, -2.0,
                               {"asset_cfg": SceneEntityCfg("robot", joint_names=["abad_.*", "hip_.*", "knee_.*"])}),
        "paper_lin_z": (terms.vertical_velocity, -0.3, {}),
        "paper_ang_xy": (terms.horizontal_angular_velocity, -0.01, {}),
        "paper_torques": (mdp.joint_torques_l2, -1e-5, {}),
        "paper_dof_acc": (mdp.joint_acc_l2, -2.5e-7, {}),
        "paper_dof_vel": (mdp.joint_vel_l2, -1e-5, {}),
        "paper_action_rate": (mdp.action_rate_l2, -0.01, {}),
        "paper_action_smooth": (terms.action_smoothness, -0.005, {}),
        "ctbc_target": (conditioned.target_tracking, 0.8, {"action_scale": 0.25}),
        "ctbc_air": (conditioned.air_time, 2.0, {}),
        "ctbc_contact": (conditioned.contact_number, 2.0, {"contact_threshold": 1.0}),
        "ctbc_clearance": (conditioned.terrain_clearance, 2.0,
                           {"wheel_radius": 0.127, "minimum": minimum_clearance, "maximum": maximum_clearance}),
    }
    if stage == 2:
        specs["paper_same_foot_x"] = (terms.same_foot_x, -2.0, {})
    for name, (fn, weight, params) in specs.items():
        setattr(cfg.rewards, name, RewardTermCfg(func=fn, weight=weight, params=params))
    return cfg

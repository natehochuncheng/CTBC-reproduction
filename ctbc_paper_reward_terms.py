"""CTBC Table II rewards with explicit approximations for unpublished details.

Potential functions, swing state, foot position and force limits use assumptions.
"""
import torch

from isaaclab.utils.math import quat_apply_inverse


def linear_velocity_tracking(env, *, axis):
    command = env.command_manager.get_command("base_velocity")[:, axis]
    velocity = env.scene["robot"].data.root_lin_vel_b[:, axis]
    return torch.exp(-20.0 * (command - velocity).square())


def yaw_velocity_tracking(env):
    command = env.command_manager.get_command("base_velocity")[:, 2]
    velocity = env.scene["robot"].data.root_ang_vel_b[:, 2]
    return torch.exp(-20.0 * (command - velocity).abs())


def leg_default_pose(env):
    robot = env.scene["robot"]
    names = env.action_manager.get_term("joint_pos")._joint_names
    ids = [robot.joint_names.index(name) for name in names]
    return (robot.data.joint_pos[:, ids] - robot.data.default_joint_pos[:, ids]).abs().sum(dim=1)


def same_foot_x(env):
    robot = env.scene["robot"]
    ids = [robot.body_names.index(name) for name in ("wheel_L_Link", "wheel_R_Link")]
    relative = robot.data.body_link_pos_w[:, ids, :] - robot.data.root_link_pos_w[:, None, :]
    quat = robot.data.root_link_quat_w[:, None, :].expand(-1, 2, -1)
    local = quat_apply_inverse(quat.reshape(-1, 4), relative.reshape(-1, 3)).reshape(-1, 2, 3)
    return (local[:, 0, 0] - local[:, 1, 0]).abs()


def terrain_relative_base_height(env, *, target):
    robot = env.scene["robot"]
    scanner = env.scene["height_scanner"]
    # The grid has an exact center ray and no xy offset; use it as the ground
    # estimate under the base. This is an explicit terrain-relative assumption.
    center_idx = scanner.ray_starts[0, :, :2].square().sum(dim=1).argmin()
    ground = scanner.data.ray_hits_w[:, center_idx, 2]
    if not torch.isfinite(ground).all():
        raise RuntimeError("Base height ray missed the terrain")
    return (robot.data.root_link_pos_w[:, 2] - ground - target).abs()


def orientation(env):
    return env.scene["robot"].data.projected_gravity_b[:, :2].square().sum(dim=1)


def vertical_velocity(env):
    return env.scene["robot"].data.root_lin_vel_b[:, 2].square()


def horizontal_angular_velocity(env):
    return env.scene["robot"].data.root_ang_vel_b[:, :2].square().sum(dim=1)


def opposite_base_velocity(env):
    command_x = env.command_manager.get_command("base_velocity")[:, 0]
    velocity_x = env.scene["robot"].data.root_lin_vel_b[:, 0]
    return (-torch.sign(command_x) * velocity_x).clamp(min=0.0)


def wheel_spin(env, *, wheel_radius):
    # Use world-frame wheel-center velocity for |v_foot|; the paper does not
    # specify whether this means center velocity or a contact-point velocity.
    robot = env.scene["robot"]
    joint_ids = [robot.joint_names.index(name) for name in ("wheel_L_Joint", "wheel_R_Joint")]
    body_ids = [robot.body_names.index(name) for name in ("wheel_L_Link", "wheel_R_Link")]
    speed = torch.linalg.vector_norm(robot.data.body_link_lin_vel_w[:, body_ids, :], dim=-1)
    rim_speed = wheel_radius * robot.data.joint_vel[:, joint_ids].abs()
    return (0.8 * rim_speed - speed - 0.1).clamp(min=0.0).sum(dim=1)


def wheel_kinematics(env):
    robot = env.scene["robot"]
    joint_ids = [robot.joint_names.index(name) for name in ("wheel_L_Joint", "wheel_R_Joint")]
    body_ids = [robot.body_names.index(name) for name in ("wheel_L_Link", "wheel_R_Link")]
    return robot.data.joint_vel[:, joint_ids], robot.data.body_link_pos_w[:, body_ids, :]


def feet_distance(env, *, minimum, maximum):
    _, positions = wheel_kinematics(env)
    distance = torch.linalg.vector_norm(positions[:, 0, :2] - positions[:, 1, :2], dim=-1)
    return (minimum - distance).clamp(min=0) + (distance - maximum).clamp(min=0)


def wheel_zero_velocity(env):
    velocities, _ = wheel_kinematics(env)
    leg = env.ctbc_state["active_leg"]
    swing = torch.stack((leg == 0, leg == 1), dim=-1)
    return torch.exp(-(velocities.square() * swing).sum(dim=1))


def opposite_wheel_velocity(env):
    velocities, _ = wheel_kinematics(env)
    command = env.command_manager.get_command("base_velocity")[:, 0]
    # The Tron1 wheel joint axes are both +y: positive rotation rolls forward.
    return (-torch.sign(command[:, None]) * velocities).clamp(min=0).sum(dim=1)


def nominal_foot_position(env, *, nominal_z, sigma_z, sigma_v):
    robot = env.scene["robot"]
    _, positions = wheel_kinematics(env)
    relative = positions - robot.data.root_link_pos_w[:, None, :]
    quat = robot.data.root_link_quat_w[:, None, :].expand(-1, 2, -1)
    z = quat_apply_inverse(quat.reshape(-1, 4), relative.reshape(-1, 3)).reshape(-1, 2, 3)[..., 2]
    command = env.command_manager.get_command("base_velocity")[:, :2]
    return torch.exp(-((z - nominal_z).square() / sigma_z**2 + command.square().sum(dim=1)[:, None] / sigma_v**2)).mean(dim=1)


def wheel_force_limit(env, *, maximum):
    sensor = env.scene["contact_forces"]
    ids = [sensor.body_names.index(name) for name in ("wheel_L_Link", "wheel_R_Link")]
    # Average wheel z-normal force over the configured three samples; Fmax is assumed.
    forces = sensor.data.net_forces_w_history[:, :, ids, 2].mean(dim=1).clamp(min=0)
    return (forces - maximum).clamp(min=0).sum(dim=1)


def tracking_potential(env):
    """Assumed potentials: reuse paper's exponential tracking scores."""
    return torch.stack((linear_velocity_tracking(env, axis=0), linear_velocity_tracking(env, axis=1),
                        yaw_velocity_tracking(env)), dim=1)


def potential_progress(env, *, axis):
    if not hasattr(env, "ctbc_previous_potential"):
        raise RuntimeError("CTBC wrapper must initialize potential history")
    potential = tracking_potential(env)[:, axis]
    result = (potential - env.ctbc_previous_potential[:, axis]) / env.step_dt
    env.ctbc_previous_potential[:, axis] = potential.detach()
    return result


def action_smoothness(env):
    if not hasattr(env, "ctbc_previous_previous_action"):
        raise RuntimeError("CTBCActionWrapper must publish second action history")
    return (env.action_manager.action - 2 * env.action_manager.prev_action
            + env.ctbc_previous_previous_action).square().sum(dim=1)

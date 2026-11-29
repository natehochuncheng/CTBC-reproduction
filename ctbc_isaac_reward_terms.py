"""Four CTBC reward terms for an explicitly configured single-box probe.

These terms require CTBCActionWrapper, which publishes state before stepping.
Important implementation assumptions: the gate stays active during the lead
and follow pulses; q_target is the default 6-leg pose plus the current
feedforward position offset; wheel clearance uses center z minus wheel radius
and the known top of a single fixed box under the wheel center. These choices
are not fully specified in the paper and are not valid for general terrains.
"""
import torch

from ctbc_conditional_rewards import feet_air_time, feet_clearance, feet_contact_number, target_position_tracking


def _inputs(env):
    if not hasattr(env, "ctbc_state"):
        raise RuntimeError("CTBCActionWrapper must set state before computing CTBC rewards")
    robot = env.scene["robot"]
    sensor = env.scene["contact_forces"]
    wheel_sensor_ids = [sensor.body_names.index(name) for name in ("wheel_L_Link", "wheel_R_Link")]
    wheel_body_ids = [robot.body_names.index(name) for name in ("wheel_L_Link", "wheel_R_Link")]
    action_term = env.action_manager.get_term("joint_pos")
    joint_ids = [robot.joint_names.index(name) for name in action_term._joint_names]
    active_leg = env.ctbc_state["active_leg"]
    gate = env.ctbc_state.get("reward_gate", active_leg >= 0)
    swing = torch.stack((active_leg == 0, active_leg == 1), dim=-1)
    return robot, sensor, wheel_sensor_ids, wheel_body_ids, joint_ids, gate, swing


def target_tracking(env, *, action_scale):
    robot, _, _, _, joint_ids, gate, _ = _inputs(env)
    reference = env.ctbc_state["reference_action"][:, :len(joint_ids)] * action_scale
    q_target = robot.data.default_joint_pos[:, joint_ids] + reference
    return target_position_tracking(robot.data.joint_pos[:, joint_ids], q_target, gate)


def air_time(env):
    _, sensor, wheel_ids, _, _, gate, _ = _inputs(env)
    first_contact = sensor.compute_first_contact(env.step_dt)[:, wheel_ids]
    return feet_air_time(sensor.data.last_air_time[:, wheel_ids], first_contact, gate)


def contact_number(env, *, contact_threshold):
    _, sensor, wheel_ids, _, _, gate, swing = _inputs(env)
    force = sensor.data.net_forces_w[:, wheel_ids, :]
    contact = torch.linalg.vector_norm(force, dim=-1) > contact_threshold
    return feet_contact_number(contact, ~swing, gate)


def box_clearance(env, *, wheel_radius, box_front, box_back, box_half_width, box_height,
                  minimum, maximum):
    robot, _, _, wheel_ids, _, gate, swing = _inputs(env)
    wheel_w = robot.data.body_link_pos_w[:, wheel_ids, :]
    wheel_local = wheel_w - env.scene.env_origins[:, None, :]
    above_box = ((wheel_local[..., 0] >= box_front) & (wheel_local[..., 0] <= box_back)
                 & (wheel_local[..., 1].abs() <= box_half_width))
    ground = torch.where(above_box, box_height, 0.0)
    clearance = wheel_local[..., 2] - wheel_radius - ground
    return feet_clearance(clearance, swing, gate, minimum=minimum, maximum=maximum)


def terrain_wheel_clearance(env, *, wheel_radius, ray_start_offset=0.5):
    """Estimate clearance using the critic scanner's existing terrain mesh.

    A vertical ray through each wheel center is a geometric approximation; a
    wheel overhanging an edge can contact a riser not under its center. A miss
    returns an invalid mask instead of silently treating infinity as ground.
    """
    from isaaclab.utils.warp import raycast_mesh
    robot = env.scene["robot"]
    wheel_ids = [robot.body_names.index(name) for name in ("wheel_L_Link", "wheel_R_Link")]
    wheel_w = robot.data.body_link_pos_w[:, wheel_ids, :]
    scanner = env.scene["height_scanner"]
    mesh = scanner.meshes[scanner.cfg.mesh_prim_paths[0]]
    starts = wheel_w.clone()
    starts[..., 2] += ray_start_offset
    directions = torch.zeros_like(starts)
    directions[..., 2] = -1.0
    hits = raycast_mesh(starts, directions, mesh=mesh)[0]
    valid = torch.isfinite(hits[..., 2])
    clearance = torch.where(valid, wheel_w[..., 2] - wheel_radius - hits[..., 2], 0.0)
    return clearance, valid


def terrain_clearance(env, *, wheel_radius, minimum, maximum, ray_start_offset=0.5):
    _, _, _, _, _, gate, swing = _inputs(env)
    clearance, valid = terrain_wheel_clearance(env, wheel_radius=wheel_radius, ray_start_offset=ray_start_offset)
    return feet_clearance(clearance, swing & valid, gate, minimum=minimum, maximum=maximum)

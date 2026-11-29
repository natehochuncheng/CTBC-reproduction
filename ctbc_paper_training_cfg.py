"""Partial Table III randomization and provisional terrain progression.

The paper does not specify the curriculum promotion rule or which bodies receive
the COM/inertia randomization. Those implementation choices are assumptions.
This is not a complete Table III implementation.
"""
import torch

from isaaclab.envs import mdp
from isaaclab.managers import CurriculumTermCfg, EventTermCfg, SceneEntityCfg
from isaaclab_tasks.manager_based.locomotion.velocity.mdp.curriculums import terrain_levels_vel


def randomize_inertia_only(env, env_ids, asset_cfg, scale_range):
    """Scale each selected body's inertia without also changing its mass."""
    robot = env.scene[asset_cfg.name]
    ids = torch.arange(env.scene.num_envs, device="cpu") if env_ids is None else env_ids.cpu()
    bodies = (torch.arange(robot.num_bodies, device="cpu") if asset_cfg.body_ids == slice(None)
              else torch.as_tensor(asset_cfg.body_ids, dtype=torch.long, device="cpu"))
    inertias = robot.root_physx_view.get_inertias().clone()
    scales = torch.empty((len(ids), len(bodies), 1), device="cpu").uniform_(*scale_range)
    inertias[ids[:, None], bodies[None, :], :] *= scales
    robot.root_physx_view.set_inertias(inertias, ids)


def randomize_effort_limit(env, env_ids, scale_range):
    """Approximate motor-strength variation by changing PhysX effort limits."""
    robot = env.scene["robot"]
    ids = torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids
    baseline = robot.data.joint_effort_limits[ids].clone()
    factors = torch.empty_like(baseline).uniform_(*scale_range)
    randomized = baseline * factors
    robot.write_joint_effort_limit_to_sim(randomized, env_ids=ids)
    # ImplicitActuator estimates applied torque using its own effort_limit;
    # writing to PhysX does not update that buffer. Keep the reward estimate's
    # clipping limits consistent with the randomized simulation limits.
    for actuator in robot.actuators.values():
        actuator.effort_limit[ids] = randomized[:, actuator.joint_indices]


def randomize_default_leg_positions(env, env_ids, offset_range):
    """Apply the same assumed pose bias to reset, observation and action offset."""
    robot = env.scene["robot"]
    ids = torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids
    action = env.action_manager.get_term("joint_pos")
    joints = torch.as_tensor([robot.joint_names.index(name) for name in action._joint_names], device=env.device)
    offsets = torch.empty((len(ids), len(joints)), device=env.device).uniform_(*offset_range)
    robot.data.default_joint_pos[ids[:, None], joints[None, :]] += offsets
    if not isinstance(action._offset, torch.Tensor):
        raise RuntimeError("Expected a per-environment joint-position action offset")
    action._offset[ids] += offsets


def apply_paper_randomization_subset(cfg):
    events = cfg.events
    events.add_base_mass.params["mass_distribution_params"] = (-0.5, 2.0)
    events.add_link_mass = None  # independent link mass scaling is not in Table III
    events.radomize_rigid_body_mass_inertia = EventTermCfg(
        func=randomize_inertia_only, mode="startup",
        params={"asset_cfg": SceneEntityCfg("robot"), "scale_range": (0.8, 1.2)},
    )
    material = events.robot_physics_material.params
    material["static_friction_range"] = (0.2, 1.6)
    material["dynamic_friction_range"] = (0.2, 1.6)
    material["restitution_range"] = (0.0, 1.0)
    gains = events.robot_joint_stiffness_and_damping.params
    gains.update(stiffness_distribution_params=(0.8, 1.2),
                 damping_distribution_params=(0.8, 1.2), operation="scale", distribution="uniform")
    events.randomize_actuator_gains = None  # avoid compounding with old reset-time randomization
    events.robot_center_of_mass.params["asset_cfg"] = SceneEntityCfg("robot", body_names="base_Link")
    events.robot_center_of_mass.params["com_distribution_params"] = ((-0.03, 0.03), (-0.02, 0.02), (-0.03, 0.03))
    events.paper_effort_limit = EventTermCfg(func=randomize_effort_limit, mode="startup",
                                             params={"scale_range": (0.8, 1.2)})
    events.paper_default_position = EventTermCfg(func=randomize_default_leg_positions, mode="startup",
                                                 params={"offset_range": (-0.05, 0.05)})
    events.push_robot = EventTermCfg(
        func=mdp.push_by_setting_velocity, mode="interval", interval_range_s=(8.0, 8.0),
        params={"velocity_range": {"x": (-1.0, 1.0), "y": (-1.0, 1.0)}},
    )
    return cfg


def apply_provisional_terrain_curriculum(cfg):
    # Isaac Lab's distance/command rule is a documented approximation, not
    # an author-confirmed curriculum promotion rule.
    cfg.curriculum.terrain_levels = CurriculumTermCfg(func=terrain_levels_vel)
    return cfg

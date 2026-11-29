"""Approximate CTBC Table I observation layout for the Tron1 task.

Critic is ordered with linear velocity first because the LimX estimator uses
its first three entries as its supervised target. Commands remain a separate
group consumed by that runner. Noise percentages and the original averaging
window are not fully specified: existing vendor noise is retained except that
last-action noise is disabled, and wheel normal forces are averaged over the
last three control samples as an explicit approximation.
"""
import copy

from isaaclab.envs import mdp
from isaaclab.managers import ObservationTermCfg, SceneEntityCfg


def average_wheel_normal_force(env, sensor_cfg):
    sensor = env.scene.sensors[sensor_cfg.name]
    values = sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :]
    return values.mean(dim=1).reshape(env.num_envs, -1)


def apply_paper_observation_profile(cfg):
    """Set paper-like observation terms; leaves noise magnitude assumptions open."""
    if cfg.scene.height_scanner is None:
        raise ValueError("a critic-only 77-ray height scanner must be configured first")
    cfg.scene.contact_forces.history_length = 3
    cfg.scene.contact_forces.update_period = cfg.decimation * cfg.sim.dt
    for group in (cfg.observations.policy, cfg.observations.obsHistory):
        group.base_ang_vel.scale = 1.0
        group.proj_gravity.scale = 1.0
        group.joint_pos.scale = 1.0
        group.joint_vel.scale = 0.05
        group.last_action.noise = None
        group.last_action.scale = 1.0
        if hasattr(group, "heights"):
            group.heights = None

    critic = cfg.observations.critic
    # Preserve base_lin_vel as the first critic field for the vendor encoder.
    critic.base_lin_vel.scale = 2.0
    for name in ("base_ang_vel", "proj_gravity", "joint_pos", "joint_vel", "last_action"):
        setattr(critic, name, copy.deepcopy(getattr(cfg.observations.policy, name)))
    for name in ("robot_joint_torque", "robot_joint_acc", "feet_lin_vel", "robot_mass", "robot_inertia",
                 "robot_joint_pos", "robot_joint_stiffness", "robot_joint_damping", "robot_pos", "robot_vel",
                 "robot_material_properties"):
        setattr(critic, name, None)
    critic.heights = ObservationTermCfg(
        func=mdp.height_scan, params={"sensor_cfg": SceneEntityCfg("height_scanner")}, scale=5.0)
    critic.feet_contact_force = ObservationTermCfg(
        func=average_wheel_normal_force,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=["wheel_L_Link", "wheel_R_Link"],
                                             preserve_order=True)},
        scale=1.0,
    )
    critic.enable_corruption = False
    return cfg

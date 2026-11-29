"""Headless, diagnostic Tron1 single-step contact probe; not CTBC training.

Uses the vendor's flat pretrained actor solely to drive the robot toward an
8 cm box. Isaac Lab's net_forces_w is normal force only, in world coordinates.
"""
import argparse
import csv
import json
import math
import os
import sys
import traceback
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--no-step", action="store_true")
parser.add_argument("--steps", type=int, default=250)
parser.add_argument("--pulse-amplitude", type=float, default=0.0,
                    help="Diagnostic hip amplitude A in radians; knee uses 2A; 0 disables pulse")
parser.add_argument("--use-mixer", action="store_true", help="Use vectorized sequential CTBC-inspired mixer")
parser.add_argument("--use-wrapper", action="store_true", help="Exercise training-side gym wrapper")
parser.add_argument("--test-conditioned-rewards", action="store_true", help="Exercise four paper-shaped rewards using explicit single-box assumptions")
parser.add_argument("--wheel-effort-limit", type=float, default=None,
                    help="Optional explicit simulation wheel torque limit in N m; a diagnostic assumption")
parser.add_argument("--slope-deg", type=float, default=None,
                    help="Replace the step with a diagnostic uphill ramp at this angle")
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
if (args.steps <= 0 or args.pulse_amplitude < 0
        or (args.wheel_effort_limit is not None and args.wheel_effort_limit <= 0)
        or (args.slope_deg is not None and (args.no_step or not 0 < args.slope_deg <= 30))
        or (args.use_mixer and args.pulse_amplitude <= 0)
        or (args.use_wrapper and (not args.use_mixer or args.pulse_amplitude <= 0))
        or (args.test_conditioned_rewards and (not args.use_wrapper or args.no_step or args.slope_deg is not None))):
    parser.error("steps and any wheel effort limit must be positive; amplitude must be nonnegative")
ROOT = Path(__file__).resolve().parent
PROJECT = ROOT / "tron1-rl-isaaclab"
sys.path.insert(0, str(PROJECT / "rsl_rl"))
sys.path.insert(0, str(PROJECT / "exts" / "bipedal_locomotion"))
import h5py  # noqa: F401
from isaacsim import SimulationApp

app = SimulationApp({"headless": True, "extra_args": [
    "--/app/vulkan=false",
    "--/persistent/isaac/asset_root/cloud=https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1",
]})
env = None
try:
    import gymnasium as gym
    import torch
    import bipedal_locomotion  # noqa: F401
    import isaaclab.sim as sim_utils
    from isaaclab.utils.math import quat_apply_inverse
    from isaaclab.assets import AssetBaseCfg
    from isaaclab.managers import RewardTermCfg
    from isaaclab.sim import SimulationContext
    from isaaclab_tasks.utils import parse_env_cfg
    from pxr import UsdGeom
    from rsl_rl.modules import ActorCritic, MLP_Encoder
    from ctbc_core import BatchedContactFilter, feedforward_reference
    from ctbc_action_mixer import CTBCActionMixer
    from ctbc_gym_wrapper import CTBCActionWrapper
    import ctbc_isaac_reward_terms as ctbc_reward

    original_reset = SimulationContext.reset
    def hide_robot(self, *a, **kw):
        prim = self.get_initial_stage().GetPrimAtPath("/World/envs/env_0/Robot")
        if not prim.IsValid():
            raise RuntimeError("Missing robot")
        UsdGeom.Imageable(prim).MakeInvisible()
        return original_reset(self, *a, **kw)
    SimulationContext.reset = hide_robot

    cfg = parse_env_cfg("Isaac-Limx-WF-Blind-Flat-v0", device="cuda:0", num_envs=1)
    if args.wheel_effort_limit is not None:
        # A configurable diagnostic assumption, not a paper-specified limit.
        cfg.scene.robot.actuators["wheels"].effort_limit = None
        cfg.scene.robot.actuators["wheels"].effort_limit_sim = args.wheel_effort_limit
    cfg.seed = 1234
    cfg.events.push_robot = None
    cfg.events.reset_robot_base.params["pose_range"] = {"x": (0., 0.), "y": (0., 0.), "yaw": (0., 0.)}
    cfg.events.reset_robot_base.params["velocity_range"] = {k: (0., 0.) for k in ("x", "y", "z", "roll", "pitch", "yaw")}
    cfg.events.reset_robot_joints.params["position_range"] = (0., 0.)
    cfg.events.reset_robot_joints.params["velocity_range"] = (0., 0.)
    cfg.observations.policy.enable_corruption = False
    cfg.observations.obsHistory.enable_corruption = False
    cfg.commands.base_velocity.heading_command = False
    cfg.commands.base_velocity.rel_heading_envs = 0.0
    cfg.commands.base_velocity.rel_standing_envs = 0.0
    cfg.commands.base_velocity.ranges.lin_vel_x = (0.35, 0.35)
    cfg.commands.base_velocity.ranges.lin_vel_y = (0., 0.)
    cfg.commands.base_velocity.ranges.ang_vel_z = (0., 0.)
    cfg.scene.contact_forces.update_period = 0.02
    if args.test_conditioned_rewards:
        # Coefficients follow paper Table II; target/gate/clearance sources are
        # explicit integration hypotheses for this single-box test only.
        cfg.rewards.ctbc_target = RewardTermCfg(func=ctbc_reward.target_tracking, weight=0.8,
                                                params={"action_scale": 0.25})
        cfg.rewards.ctbc_air = RewardTermCfg(func=ctbc_reward.air_time, weight=2.0)
        cfg.rewards.ctbc_contact = RewardTermCfg(func=ctbc_reward.contact_number, weight=2.0,
                                                 params={"contact_threshold": 1.0})
        cfg.rewards.ctbc_clearance = RewardTermCfg(
            func=ctbc_reward.box_clearance, weight=2.0,
            params={"wheel_radius": 0.127, "box_front": 0.70, "box_back": 1.0,
                    "box_half_width": 0.75, "box_height": 0.08, "minimum": 0.02, "maximum": 0.15},
        )
    if args.slope_deg is not None:
        angle = math.radians(args.slope_deg)
        cfg.scene.step_obstacle = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/DiagnosticRamp",
            spawn=sim_utils.CuboidCfg(
                size=(1.2, 1.5, 0.10),
                collision_props=sim_utils.CollisionPropertiesCfg(),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.3, 0.3, 0.3)),
            ),
            init_state=AssetBaseCfg.InitialStateCfg(
                pos=(0.85, 0.0, 0.05 * math.cos(angle) + 0.60 * math.sin(angle)),
                rot=(math.cos(angle / 2), 0.0, -math.sin(angle / 2), 0.0),
            ),
        )
    elif not args.no_step:
        cfg.scene.step_obstacle = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/StepObstacle",
            spawn=sim_utils.CuboidCfg(
                size=(0.30, 1.50, 0.08),
                collision_props=sim_utils.CollisionPropertiesCfg(),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.3, 0.3, 0.3)),
            ),
            init_state=AssetBaseCfg.InitialStateCfg(pos=(0.85, 0.0, 0.04)),
        )
    env = gym.make("Isaac-Limx-WF-Blind-Flat-v0", cfg=cfg)
    sensor = env.unwrapped.scene["contact_forces"]
    wheel_ids = [sensor.body_names.index("wheel_L_Link"), sensor.body_names.index("wheel_R_Link")]
    robot = env.unwrapped.scene["robot"]
    robot_wheels = [robot.body_names.index("wheel_L_Link"), robot.body_names.index("wheel_R_Link")]
    measured_joint_ids = [robot.joint_names.index(name) for name in
                          ("hip_L_Joint", "knee_L_Joint", "hip_R_Joint", "knee_R_Joint")]
    joint_term = env.unwrapped.action_manager.get_term("joint_pos")
    joint_names = joint_term._joint_names
    if env.unwrapped.action_manager.active_terms != ["joint_pos", "joint_vel"] or joint_term.action_dim != 6:
        raise RuntimeError("Unexpected action ordering; cannot safely apply pulse")
    actor = ActorCritic(34, 224, 8, actor_hidden_dims=[512, 256, 128], critic_hidden_dims=[512, 256, 128], activation="elu").to("cuda:0")
    encoder = MLP_Encoder(280, 3, hidden_dims=[256, 128], activation="elu", output_detach=True).to("cuda:0")
    checkpoint = torch.load(ROOT / "runs/official_actor_for_inference.pt", map_location="cuda:0", weights_only=False)
    actor.load_state_dict(checkpoint["model_state_dict"])
    encoder.load_state_dict(checkpoint["encoder_state_dict"])
    actor.eval()
    encoder.eval()
    obs, _ = env.reset()
    wheel_joint_ids = [robot.joint_names.index("wheel_L_Joint"), robot.joint_names.index("wheel_R_Joint")]
    wheel_effort = robot.data.joint_effort_limits[0, wheel_joint_ids].tolist()
    wheel_velocity = robot.data.joint_vel_limits[0, wheel_joint_ids].tolist()
    if args.wheel_effort_limit is not None and any(abs(value - args.wheel_effort_limit) > 1e-4 for value in wheel_effort):
        raise RuntimeError(f"Requested wheel torque limit not applied: {wheel_effort}")
    contact_filter = BatchedContactFilter(1, "cuda:0", threshold=30.0)
    mixer = None
    last_force_xy = torch.zeros((1, 2, 2), device="cuda:0")
    if args.use_mixer:
        mixer = CTBCActionMixer(
            1, "cuda:0", dt=env.unwrapped.step_dt, hip_amplitude=args.pulse_amplitude,
            action_scale=0.25, hip_indices=(joint_names.index("hip_L_Joint"), joint_names.index("hip_R_Joint")),
            knee_indices=(joint_names.index("knee_L_Joint"), joint_names.index("knee_R_Joint")),
            leg_signs=(1, -1), anneal_horizon=100, initial_weight=1.0,
        )
    if args.use_wrapper:
        env = CTBCActionWrapper(env, mixer, wheel_ids)
        obs, _ = env.reset()
    rows = []
    selected_for_pulse = None
    trigger_step = None
    terminal_event = None
    with torch.no_grad():
        for step in range(args.steps):
            latent = encoder.encode(obs["obsHistory"].flatten(start_dim=1))
            action = actor.act_inference(torch.cat((latent, obs["policy"], obs["commands"]), dim=-1))
            raw_action = action.clone()
            pulse = 0.0
            mixer_state = None
            mixer_leg = -1
            if mixer is not None and not args.use_wrapper:
                action, info = mixer.mix(action, last_force_xy, iteration=0)
                pulse = float(info["pulse"][0]) if int(info["active_leg"][0]) >= 0 else 0.0
                mixer_state = int(info["state"][0])
                mixer_leg = int(info["active_leg"][0])
                if trigger_step is None and mixer_leg >= 0:
                    trigger_step = step - 1
                    selected_for_pulse = mixer_leg
            elif mixer is None and trigger_step is not None:
                t = torch.tensor((step - trigger_step - 1) * env.unwrapped.step_dt, device="cuda:0")
                pulse = float(feedforward_reference(t, args.pulse_amplitude))
                # Diagnostic only: signs inferred from mirrored URDF joint axes.
                side = "L" if selected_for_pulse == 0 else "R"
                sign = 1.0 if side == "L" else -1.0
                hip_idx = joint_names.index(f"hip_{side}_Joint")
                knee_idx = joint_names.index(f"knee_{side}_Joint")
                # Position action is scaled by 0.25 rad per action unit.
                action[0, hip_idx] += sign * pulse / 0.25
                action[0, knee_idx] += sign * 2.0 * pulse / 0.25
            obs, _, terminated, truncated, step_info = env.step(action)
            if args.use_wrapper:
                action = step_info["ctbc"]["fused_action"]
                info = step_info["ctbc"]["state"]
                pulse = float(info["pulse"][0])
                mixer_state = int(info["state"][0])
                mixer_leg = int(info["active_leg"][0])
                if trigger_step is None and mixer_leg >= 0:
                    trigger_step = step - 1
                    selected_for_pulse = mixer_leg
            if terminated[0] or truncated[0]:
                # The vectorized environment has already reset on a done step.
                # Sensor and robot tensors now belong to the next episode.
                terminal_event = {"time_s": (step + 1) * env.unwrapped.step_dt,
                                  "terminated": bool(terminated[0]), "truncated": bool(truncated[0])}
                break
            # Confirm the exact fused action reaches the action manager, and
            # its scaled position target reaches the articulation.
            torch.testing.assert_close(env.unwrapped.action_manager.action, action, rtol=0, atol=1e-6)
            term_joint_ids = [robot.joint_names.index(name) for name in joint_names]
            torch.testing.assert_close(robot.data.joint_pos_target[:, term_joint_ids],
                                       joint_term.processed_actions, rtol=0, atol=1e-6)
            # In this probe policy corruption is disabled; last eight values
            # must reflect the actual fused action, as required by the paper.
            torch.testing.assert_close(obs["policy"][:, -8:], action, rtol=0, atol=1e-6)
            reward_values = {}
            if args.test_conditioned_rewards:
                reward_values = dict(env.unwrapped.reward_manager.get_active_iterable_terms(0))
                reward_values = {name: float(reward_values[name][0]) for name in
                                 ("ctbc_target", "ctbc_air", "ctbc_contact", "ctbc_clearance")}
                if not all(math.isfinite(value) for value in reward_values.values()):
                    raise RuntimeError("Non-finite CTBC conditional reward")
                if mixer_leg < 0 and any(abs(value) > 1e-7 for value in reward_values.values()):
                    raise RuntimeError("Conditional reward active outside the configured gate")
            # World xy, sampled once at the end of each 20 ms control step.
            force = sensor.data.net_forces_w[:, wheel_ids, :]
            last_force_xy = force[..., :2].clone()
            magnitude, current, stable, choice = contact_filter.step(force[..., :2])
            if mixer is None and args.pulse_amplitude > 0 and trigger_step is None and int(choice[0]) >= 0 and stable[0, int(choice[0])]:
                selected_for_pulse = int(choice[0])
                trigger_step = step
            base = robot.data.root_pos_w[0]
            wheel_z = robot.data.body_link_pos_w[0, robot_wheels, 2]
            wheel_delta = robot.data.body_link_pos_w[:, robot_wheels, :] - robot.data.root_link_pos_w[:, None, :]
            base_quat = robot.data.root_link_quat_w[:, None, :].expand(-1, 2, -1)
            wheel_base = quat_apply_inverse(base_quat.reshape(-1, 4), wheel_delta.reshape(-1, 3)).reshape(1, 2, 3)
            measured_q = robot.data.joint_pos[0, measured_joint_ids]
            target_q = robot.data.joint_pos_target[0, measured_joint_ids]
            rows.append({
                "time_s": (step + 1) * env.unwrapped.step_dt,
                "base_x_m": float(base[0]), "base_z_m": float(base[2]),
                "left_fx_n": float(force[0, 0, 0]), "left_fy_n": float(force[0, 0, 1]),
                "right_fx_n": float(force[0, 1, 0]), "right_fy_n": float(force[0, 1, 1]),
                "left_xy_n": float(magnitude[0, 0]), "right_xy_n": float(magnitude[0, 1]),
                "left_above_threshold": int(current[0, 0]), "right_above_threshold": int(current[0, 1]),
                "left_stable": int(stable[0, 0]), "right_stable": int(stable[0, 1]),
                "left_wheel_z_m": float(wheel_z[0]), "right_wheel_z_m": float(wheel_z[1]),
                "left_wheel_base_z_m": float(wheel_base[0, 0, 2]),
                "right_wheel_base_z_m": float(wheel_base[0, 1, 2]),
                "left_hip_q_rad": float(measured_q[0]), "left_knee_q_rad": float(measured_q[1]),
                "right_hip_q_rad": float(measured_q[2]), "right_knee_q_rad": float(measured_q[3]),
                "left_hip_target_rad": float(target_q[0]), "left_knee_target_rad": float(target_q[1]),
                "right_hip_target_rad": float(target_q[2]), "right_knee_target_rad": float(target_q[3]),
                "hip_pulse_rad": pulse,
                "action_delta_max": float(torch.max(torch.abs(action - raw_action))),
                "mixer_state": mixer_state, "mixer_active_leg": mixer_leg,
                **reward_values,
                "selected_leg": int(choice[0]), "terminated": int(terminated[0]), "truncated": int(truncated[0]),
            })
    if not rows:
        raise RuntimeError(f"No valid samples before termination: {terminal_event}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.with_suffix(".csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "step_present": not args.no_step and args.slope_deg is None,
        "step_height_m": 0.08 if not args.no_step and args.slope_deg is None else None,
        "step_front_x_m": 0.70 if not args.no_step and args.slope_deg is None else None,
        "slope_angle_deg": args.slope_deg, "command_x_m_s": 0.35,
        "sensor": "net normal force, world xy, once per 0.02 s; tangential force excluded",
        "threshold_n": 30., "frames": len(rows), "terminal_event": terminal_event,
        "wheel_effort_limits_nm": wheel_effort, "wheel_velocity_limits_rad_s": wheel_velocity,
        "wheel_limit_note": "Explicit option is a diagnostic assumption; no paper-specific wheel limit established",
        "max_left_xy_n": max(x["left_xy_n"] for x in rows),
        "max_right_xy_n": max(x["right_xy_n"] for x in rows),
        "above_threshold_frames": sum(bool(x["left_above_threshold"] or x["right_above_threshold"]) for x in rows),
        "stable_frames": sum(bool(x["left_stable"] or x["right_stable"]) for x in rows),
        "first_selected": next((x for x in rows if x["selected_leg"] >= 0), None),
        "pulse_hip_amplitude_rad": args.pulse_amplitude,
        "pulse_trigger_time_s": None if trigger_step is None else (trigger_step + 1) * env.unwrapped.step_dt,
        "pulse_selected_leg": selected_for_pulse,
        "mixer_enabled": args.use_mixer,
        "training_wrapper_enabled": args.use_wrapper,
        "max_action_delta": max(x["action_delta_max"] for x in rows),
        "mixer_active_legs_seen": sorted({x["mixer_active_leg"] for x in rows if x["mixer_active_leg"] >= 0}),
        "action_delivery_checked": True, "last_action_observation_checked": True,
        "conditional_rewards_tested": args.test_conditioned_rewards,
        "conditional_reward_nonzero_frames": (sum(any(abs(row[name]) > 1e-7 for name in
                                             ("ctbc_target", "ctbc_air", "ctbc_contact", "ctbc_clearance"))
                                             for row in rows) if args.test_conditioned_rewards else None),
        "reward_assumptions": ("active-pulse gate; target=default leg pose plus feedforward; foot ground=single-box center projection; "
                               "wheel radius 0.127m; clearance (0.02,0.15)m; contact threshold 1N; not verified paper settings")
                              if args.test_conditioned_rewards else None,
        "pulse_assumptions": ("stable lead then opposite leg for 0.6 s each; rearm on both contacts clear; "
                              "hip A=argument, knee 2A, signs inferred from mirrored URDF; not specified paper parameters")
                             if args.use_mixer else
                             "one-shot, first stable contact, hip A=argument, knee 2A, signs inferred from mirrored URDF, not specified paper parameters",
        "note": "Controlled force-detection probe only; actor has no CTBC, step geometry is not paper training terrain.",
    }
    args.output.with_suffix(".json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("CTBC_STEP_PROBE", json.dumps(summary), flush=True)
except BaseException:
    traceback.print_exc()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(1)
finally:
    if env is not None:
        env.close()
    app.close(wait_for_replicator=False, skip_cleanup=True)

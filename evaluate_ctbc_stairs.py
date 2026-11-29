"""Evaluate one CTBC checkpoint on one explicitly configured stair height.

Evaluation conventions missing from the paper are required CLI parameters. A
distance threshold is an approximation, not the authors' verified criterion.
"""
import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import threading
import traceback
from pathlib import Path

from ctbc_eval_metrics import PAPER_STEP_HEIGHTS_CM, StairSuccessTracker, choose_tread_start

parser = argparse.ArgumentParser()
parser.add_argument("checkpoint", type=Path)
parser.add_argument("--height-cm", type=int, choices=PAPER_STEP_HEIGHTS_CM, required=True)
parser.add_argument("--tread-width-m", type=float, required=True, help="Assumed stair tread width in meters")
parser.add_argument("--success-distance-m", type=float, required=True, help="Assumed forward progress required for success")
parser.add_argument("--duration-s", type=float, required=True, help="Assumed episode evaluation duration")
parser.add_argument("--num-envs", type=int, default=100)
parser.add_argument("--seed", type=int, default=1234)
parser.add_argument("--forward-speed", type=float, default=0.35, help="Assumed constant forward command in m/s")
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--allow-diagnostic", action="store_true", help="Allow non-experiment checkpoint for interface tests only")
args = parser.parse_args()
if (args.num_envs < 1 or any(not math.isfinite(x) or x <= 0 for x in
        (args.tread_width_m, args.success_distance_m, args.duration_s, args.forward_speed))):
    parser.error("environment count, width, success distance, duration and speed must be positive")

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
stop = threading.Event()
readings = []


def sample_gpu():
    while not stop.is_set():
        try:
            out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used,memory.total",
                                           "--format=csv,noheader,nounits"], text=True).strip()
            readings.append(int(out.split(",")[0]))
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
        stop.wait(0.5)


sampler = threading.Thread(target=sample_gpu, daemon=True)
sampler.start()
try:
    import gymnasium as gym
    import torch
    import bipedal_locomotion  # noqa: F401
    from pxr import UsdGeom
    from isaaclab.sim import SimulationContext
    from isaaclab.sensors import RayCasterCfg, patterns
    from isaaclab.terrains import MeshPyramidStairsTerrainCfg
    from isaaclab.utils.warp import raycast_mesh
    from isaaclab_tasks.utils import parse_env_cfg, load_cfg_from_registry
    from rsl_rl.modules import ActorCritic, MLP_Encoder
    from ctbc_action_mixer import CTBCActionMixer
    from ctbc_actuation_delay import PhysicsStepActionDelay
    from ctbc_gym_wrapper import CTBCActionWrapper
    from ctbc_paper_observations import apply_paper_observation_profile
    from ctbc_paper_reward_cfg import apply_paper_reward_subset
    from ctbc_paper_terrain import make_terrain_cfg
    from ctbc_paper_training_cfg import apply_paper_randomization_subset

    checkpoint = torch.load(args.checkpoint, map_location="cuda:0", weights_only=False)
    if checkpoint.get("format") != "ctbc_tron1_baseline_v1":
        raise ValueError("Expected a CTBC training checkpoint")
    if not args.allow_diagnostic and not checkpoint.get("experiment", False):
        raise ValueError("Diagnostic checkpoints require --allow-diagnostic and are not paper results")
    if not args.allow_diagnostic and (not checkpoint.get("paper_terrain") or not checkpoint.get("paper_reward_subset")
                                      or not checkpoint.get("paper_randomization_subset")):
        raise ValueError("Checkpoint lacks required experiment profiles")
    if not args.allow_diagnostic:
        hashes = checkpoint.get("ctbc_source_sha256")
        required = {"ctbc_core.py", "ctbc_action_mixer.py", "ctbc_gym_wrapper.py", "ctbc_conditional_rewards.py",
                    "ctbc_isaac_reward_terms.py", "ctbc_paper_terrain.py", "ctbc_paper_observations.py",
                    "ctbc_paper_reward_cfg.py", "ctbc_paper_reward_terms.py", "ctbc_paper_training_cfg.py",
                    "ctbc_actuation_delay.py"}
        if not isinstance(hashes, dict) or set(hashes) != required:
            raise ValueError("Checkpoint lacks the complete source hash manifest")
        for name, expected in hashes.items():
            if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
                raise ValueError(f"Current source differs from checkpoint: {name}")
    variant = checkpoint.get("variant", "full")
    if variant not in ("full", "no_feedforward", "no_contact", "no_both"):
        raise ValueError(f"Unknown checkpoint variant: {variant}")

    original_reset = SimulationContext.reset
    def hide_robots(self, *a, **kw):
        for i in range(args.num_envs):
            prim = self.get_initial_stage().GetPrimAtPath(f"/World/envs/env_{i}/Robot")
            if not prim.IsValid():
                raise RuntimeError(f"Missing robot {i}")
            UsdGeom.Imageable(prim).MakeInvisible()
        return original_reset(self, *a, **kw)
    SimulationContext.reset = hide_robots

    task = "Isaac-Limx-WF-Blind-Flat-v0"
    cfg = parse_env_cfg(task, device="cuda:0", num_envs=args.num_envs)
    cfg.seed = args.seed
    cfg.scene.robot.actuators["wheels"].effort_limit = None
    cfg.scene.robot.actuators["wheels"].effort_limit_sim = 40.0
    terrain = make_terrain_cfg()
    terrain.seed = args.seed
    terrain.num_rows = terrain.num_cols = 1
    terrain.curriculum = False
    height_m = args.height_cm / 100.0
    terrain.sub_terrains = {"stairs": MeshPyramidStairsTerrainCfg(
        proportion=1.0, step_height_range=(height_m, height_m), step_width=args.tread_width_m,
        platform_width=1.5, border_width=0.25, holes=False)}
    cfg.scene.terrain.terrain_type = "generator"
    cfg.scene.terrain.terrain_generator = terrain
    cfg.scene.terrain.max_init_terrain_level = 0
    cfg.scene.height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base_Link", offset=RayCasterCfg.OffsetCfg(pos=(0., 0., 0.5)),
        ray_alignment="yaw", pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=(1.0, 0.6)),
        mesh_prim_paths=["/World/ground"], update_period=0.02)
    apply_paper_observation_profile(cfg)
    apply_paper_reward_subset(cfg, stage=int(checkpoint.get("stage", 1)), base_height_target=0.8,
                              minimum_clearance=0.02, maximum_clearance=0.15)
    apply_paper_randomization_subset(cfg)
    cfg.curriculum.terrain_levels = None
    cfg.events.reset_robot_base.params["pose_range"] = {"x": (0., 0.), "y": (0., 0.), "yaw": (0., 0.)}
    cfg.events.reset_robot_base.params["velocity_range"] = {k: (0., 0.) for k in ("x", "y", "z", "roll", "pitch", "yaw")}
    cfg.events.reset_robot_joints.params["position_range"] = (0., 0.)
    cfg.events.reset_robot_joints.params["velocity_range"] = (0., 0.)
    cfg.commands.base_velocity.heading_command = False
    cfg.commands.base_velocity.rel_heading_envs = 0.0
    cfg.commands.base_velocity.rel_standing_envs = 0.0
    cfg.commands.base_velocity.ranges.lin_vel_x = (args.forward_speed, args.forward_speed)
    cfg.commands.base_velocity.ranges.lin_vel_y = (0., 0.)
    cfg.commands.base_velocity.ranges.ang_vel_z = (0., 0.)
    env = gym.make(task, cfg=cfg)
    env.unwrapped.ctbc_action_delay = PhysicsStepActionDelay(env.unwrapped)
    scene = env.unwrapped.scene
    origin = scene.terrain.terrain_origins[0, 0]
    xs = torch.linspace(-3.8, -0.3, 701, device="cuda:0")
    starts = origin.expand(1, xs.numel(), 3).clone()
    starts[0, :, 0] += xs
    starts[0, :, 2] += 3.0
    directions = torch.zeros_like(starts)
    directions[..., 2] = -1.0
    scanner = scene["height_scanner"]
    hits = raycast_mesh(starts, directions, mesh=scanner.meshes[scanner.cfg.mesh_prim_paths[0]])[0][0, :, 2]
    if not torch.isfinite(hits).all():
        raise RuntimeError("Stair height scan missed terrain")
    edges = ((hits[1:] - hits[:-1]) > height_m * 0.5).nonzero(as_tuple=False).flatten()
    if len(edges) < 2:
        raise RuntimeError("Need two successive risers to place the initial wheel safely on a tread")
    # Pick the second riser so the preceding support is a complete tread,
    # rather than the narrower terrain border. The wheel-center x relative
    # to the zero-pose base is -0.02144 m.
    start_x, previous_edge_x, edge_x = choose_tread_start(xs[edges[:2]].tolist(), args.tread_width_m)
    idx = (xs - start_x).abs().argmin()
    z_offset = float(hits[idx] - origin[2])
    env.unwrapped.event_manager.get_term_cfg("reset_robot_base").params["pose_range"].update(
        x=(start_x, start_x), z=(z_offset, z_offset))

    sensor = scene["contact_forces"]
    wheels = [sensor.body_names.index(n) for n in ("wheel_L_Link", "wheel_R_Link")]
    names = env.unwrapped.action_manager.get_term("joint_pos")._joint_names
    horizon = int(checkpoint.get("anneal_horizon", 100))
    mixer = CTBCActionMixer(args.num_envs, "cuda:0", dt=env.unwrapped.step_dt,
        hip_amplitude=float(checkpoint.get("hip_amplitude", 0.06)), action_scale=0.25,
        hip_indices=(names.index("hip_L_Joint"), names.index("hip_R_Joint")),
        knee_indices=(names.index("knee_L_Joint"), names.index("knee_R_Joint")),
        leg_signs=(1, -1), anneal_horizon=horizon,
        contact_trigger=variant not in ("no_contact", "no_both"),
        feedforward=variant not in ("no_feedforward", "no_both"))
    env = CTBCActionWrapper(env, mixer, wheels)
    env.set_training_iteration(horizon)  # paper's final policy runs without feedforward
    obs, _ = env.reset()
    agent = load_cfg_from_registry(task, "rsl_rl_cfg_entry_point").to_dict()
    encoder_cfg = dict(agent["encoder"])
    encoder_cfg["num_input_dim"] = obs["obsHistory"].flatten(start_dim=1).shape[1]
    encoder = MLP_Encoder(**encoder_cfg).to("cuda:0")
    actor = ActorCritic(obs["policy"].shape[1] + encoder.num_output_dim + obs["commands"].shape[1],
                        obs["critic"].shape[1] + obs["commands"].shape[1], 8, **agent["policy"]).to("cuda:0")
    actor.load_state_dict(checkpoint["model_state_dict"])
    encoder.load_state_dict(checkpoint["encoder_state_dict"])
    actor.eval()
    encoder.eval()
    robot = env.unwrapped.scene["robot"]
    initial_x = robot.data.root_link_pos_w[:, 0].clone()
    max_steps = max(1, math.ceil(args.duration_s / env.unwrapped.step_dt))
    tracker = StairSuccessTracker(args.num_envs, "cuda:0", success_distance_m=args.success_distance_m,
                                  max_steps=max_steps, step_dt=env.unwrapped.step_dt)
    with torch.inference_mode():
        for _ in range(max_steps):
            # Read before step: Isaac Lab may automatically reset failed robots.
            progress = robot.data.root_link_pos_w[:, 0] - initial_x
            latent = encoder.encode(obs["obsHistory"].flatten(start_dim=1))
            action = actor.act_inference(torch.cat((latent, obs["policy"], obs["commands"]), dim=-1))
            if not torch.isfinite(action).all():
                raise RuntimeError("Non-finite policy output")
            obs, _, terminated, truncated, _ = env.step(action)
            tracker.update(progress, terminated, truncated)
            if not (tracker.status == 0).any().item():
                break
    result = tracker.summary()
    result.update({"height_cm": args.height_cm, "tread_width_m": args.tread_width_m,
        "seed": args.seed, "forward_speed_m_s": args.forward_speed, "variant": variant,
        "checkpoint": str(args.checkpoint.resolve()), "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "checkpoint_iteration": int(checkpoint.get("iter", 0)), "checkpoint_stage": checkpoint.get("stage"),
        "diagnostic_checkpoint_allowed": args.allow_diagnostic, "feedforward_enabled_during_evaluation": False,
        "stair_geometry": "Isaac Lab pyramid; 8 m tile and tread-centered start are assumptions",
        "randomization": "configured subset of Table III; IMU offset unavailable",
        "start_x_m": start_x, "previous_riser_x_m": previous_edge_x, "target_riser_x_m": edge_x,
        "sampled_gpu_peak_mib": max(readings) if readings else None,
        "individual_outcomes": tracker.status.cpu().tolist(), "first_outcome_step": tracker.first_end_step.cpu().tolist()})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("CTBC_STAIR_EVALUATION", json.dumps(result), flush=True)
except BaseException:
    traceback.print_exc()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(1)
finally:
    stop.set()
    sampler.join()
    if env is not None:
        env.close()
    app.close(wait_for_replicator=False, skip_cleanup=True)

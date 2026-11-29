"""Small PPO/action-fusion integration check; not full CTBC training."""
import argparse
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--num-envs", type=int, default=8)
parser.add_argument("--iterations", type=int, default=1)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--save-interval", type=int, default=100)
parser.add_argument("--resume", type=Path, help="Checkpoint produced by this script")
parser.add_argument("--near-step", action="store_true", help="Controlled initial position near obstacle for trigger smoke test")
parser.add_argument("--test-conditioned-rewards", action="store_true", help="Exercise four reward terms with single-box assumptions")
parser.add_argument("--verify-closed-loop", action="store_true", help="Use pretrained actor and controlled settings solely to verify contact/reward/PPO plumbing")
parser.add_argument("--paper-terrain", action="store_true", help="Use the approximate 10x10 paper-shaped terrain and observation profile")
parser.add_argument("--paper-reward-subset", action="store_true", help="Use incomplete provisional paper reward subset instead of vendor rewards")
parser.add_argument("--paper-randomization-subset", action="store_true", help="Apply partial paper randomization and provisional terrain progression")
parser.add_argument("--stage", type=int, choices=(1, 2), default=1, help="Paper reward stage; stage 2 adds same-foot-x")
parser.add_argument("--initialize-stage2-from", type=Path, help="Initialize stage 2 from a compatible stage 1 checkpoint")
parser.add_argument("--verify-mixed-contact", action="store_true", help="Controlled contact probe on an actual mixed-terrain stair tile")
parser.add_argument("--anneal-horizon", type=int, help="PPO iterations for feedforward annealing; required explicitly for experiments")
parser.add_argument("--hip-amplitude", type=float, help="Feedforward hip amplitude in radians; required explicitly for experiments")
parser.add_argument("--experiment", action="store_true", help="Record an actual CTBC reproduction training segment, not a diagnostic")
parser.add_argument("--variant", choices=("full", "no_feedforward", "no_contact", "no_both"), default="full",
                    help="CTBC ablation; no-contact periodic phases and no-feedforward reward target are assumptions")
args = parser.parse_args()
if args.experiment and (args.anneal_horizon is None or args.hip_amplitude is None):
    parser.error("experiments must explicitly specify the assumed --anneal-horizon and --hip-amplitude")
if args.anneal_horizon is None:
    args.anneal_horizon = 100  # diagnostic default only
if args.hip_amplitude is None:
    args.hip_amplitude = 0.06  # diagnostic default only
if args.num_envs < 4 or args.iterations < 1 or args.save_interval < 1:
    parser.error("use at least four environments and positive iterations/save interval")
if args.anneal_horizon < 1 or not math.isfinite(args.hip_amplitude) or args.hip_amplitude <= 0:
    parser.error("feedforward annealing horizon and amplitude must be positive")
if args.verify_closed_loop and (not args.test_conditioned_rewards or args.near_step or args.resume):
    parser.error("closed-loop verification requires conditioned rewards, no --near-step and no resume")
if args.paper_terrain and (args.near_step or args.verify_closed_loop):
    parser.error("single-box contact-probe assumptions cannot be used with paper terrain")
if args.paper_reward_subset and (not args.paper_terrain or args.test_conditioned_rewards):
    parser.error("paper reward subset requires paper terrain and excludes --test-conditioned-rewards")
if args.paper_randomization_subset and not args.paper_reward_subset:
    parser.error("paper randomization subset requires the paper terrain and reward subset")
if args.stage == 2 and (not args.paper_reward_subset or bool(args.initialize_stage2_from) == bool(args.resume)):
    parser.error("stage 2 requires --paper-reward-subset and exactly one of --initialize-stage2-from or --resume")
if args.stage == 1 and args.initialize_stage2_from:
    parser.error("--initialize-stage2-from requires --stage 2")
if args.verify_mixed_contact and (not args.paper_randomization_subset or args.resume or args.stage != 1):
    parser.error("mixed-terrain contact verification requires stage 1 paper randomization and no resume")
if args.experiment and (not args.paper_randomization_subset or args.verify_mixed_contact or args.verify_closed_loop or args.near_step):
    parser.error("experiment requires paper terrain, reward and randomization profiles without diagnostic modes")
if args.variant != "full" and (args.verify_mixed_contact or args.verify_closed_loop or not args.paper_reward_subset):
    parser.error("ablations require paper reward profile and cannot use the controlled full-method probe")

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
    import numpy as np
    import torch
    import bipedal_locomotion  # noqa: F401
    from pxr import UsdGeom
    from isaaclab.sim import SimulationContext
    import isaaclab.sim as sim_utils
    from isaaclab.assets import AssetBaseCfg
    from isaaclab.managers import RewardTermCfg
    from isaaclab.sensors import RayCasterCfg, patterns
    from isaaclab_tasks.utils import parse_env_cfg, load_cfg_from_registry
    from isaaclab.utils.io import dump_yaml
    from rsl_rl.runner import OnPolicyRunner
    from ctbc_legacy_adapter import LegacyObservationAdapter
    from ctbc_action_mixer import CTBCActionMixer
    from ctbc_gym_wrapper import CTBCActionWrapper
    import ctbc_isaac_reward_terms as ctbc_reward
    from ctbc_paper_terrain import make_terrain_cfg
    from ctbc_paper_observations import apply_paper_observation_profile
    from ctbc_paper_reward_cfg import apply_paper_reward_subset
    from ctbc_paper_training_cfg import apply_paper_randomization_subset, apply_provisional_terrain_curriculum
    from ctbc_actuation_delay import PhysicsStepActionDelay

    class CheckpointRunner(OnPolicyRunner):
        """Persist both optimizers and the completed iteration count."""
        def save(self, path, infos=None):
            index = int(Path(path).stem.rsplit("_", 1)[1])
            # Upstream calls save inside its loop before updating this field;
            # after the loop it calls save once more with the final count.
            completed = index + 1 if index < self.run_end_iteration else index
            checkpoint = {
                "format": "ctbc_tron1_baseline_v1",
                "model_state_dict": self.alg.actor_critic.state_dict(),
                "encoder_state_dict": self.alg.encoder.state_dict(),
                "optimizer_state_dict": self.alg.optimizer.state_dict(),
                "encoder_optimizer_state_dict": self.alg.extra_optimizer.state_dict(),
                "learning_rate": self.alg.learning_rate,
                "iter": completed,
                "num_envs": self.env.num_envs,
                "seed": args.seed,
                "near_step": args.near_step,
                "conditioned_rewards": args.test_conditioned_rewards,
                "verify_closed_loop": args.verify_closed_loop,
                "paper_terrain": args.paper_terrain,
                "paper_reward_subset": args.paper_reward_subset,
                "paper_randomization_subset": args.paper_randomization_subset,
                "stage": args.stage,
                "verify_mixed_contact": args.verify_mixed_contact,
                "anneal_horizon": args.anneal_horizon,
                "hip_amplitude": args.hip_amplitude,
                "experiment": args.experiment,
                "variant": args.variant,
                "upstream_revision": revision,
                "script_sha256": script_sha256,
                "adapter_sha256": adapter_sha256,
                "ctbc_source_sha256": ctbc_source_sha256,
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all(),
                "numpy_rng": np.random.get_state(),
                "python_rng": random.getstate(),
                "infos": infos,
            }
            # Name the file after completed iterations, not the upstream loop index.
            path = Path(path).with_name(f"model_{completed}.pt")
            temporary = path.with_name(path.name + ".tmp")
            torch.save(checkpoint, temporary)
            os.replace(temporary, path)

        def restore(self, path):
            checkpoint = torch.load(path, map_location=self.device, weights_only=False)
            if checkpoint.get("format") != "ctbc_tron1_baseline_v1":
                raise ValueError("Not a checkpoint from this compatibility runner")
            if checkpoint.get("paper_reward_subset", False) != args.paper_reward_subset:
                raise ValueError("Resume requires matching reward profile")
            if checkpoint.get("paper_randomization_subset", False) != args.paper_randomization_subset:
                raise ValueError("Resume requires matching randomization profile")
            if checkpoint.get("stage", 1) != args.stage:
                raise ValueError("Resume requires the same training stage")
            if checkpoint.get("experiment", False) != args.experiment:
                raise ValueError("Resume requires matching experiment/diagnostic mode")
            if checkpoint.get("variant", "full") != args.variant:
                raise ValueError("Resume requires matching ablation variant")
            if (checkpoint.get("verify_mixed_contact", False) != args.verify_mixed_contact
                    or checkpoint.get("anneal_horizon", 100) != args.anneal_horizon
                    or checkpoint.get("hip_amplitude", 0.06) != args.hip_amplitude):
                raise ValueError("Resume requires matching diagnostic mode and feedforward settings")
            if (checkpoint["num_envs"], checkpoint["seed"], checkpoint.get("near_step"), checkpoint.get("conditioned_rewards"), checkpoint.get("verify_closed_loop"), checkpoint.get("paper_terrain"), checkpoint["upstream_revision"], checkpoint.get("script_sha256"), checkpoint.get("adapter_sha256"), checkpoint.get("ctbc_source_sha256")) != (args.num_envs, args.seed, args.near_step, args.test_conditioned_rewards, args.verify_closed_loop, args.paper_terrain, revision, script_sha256, adapter_sha256, ctbc_source_sha256):
                raise ValueError("Resume requires matching environment count, seed, upstream revision, script and adapter")
            self.alg.actor_critic.load_state_dict(checkpoint["model_state_dict"])
            self.alg.encoder.load_state_dict(checkpoint["encoder_state_dict"])
            self.alg.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            self.alg.extra_optimizer.load_state_dict(checkpoint["encoder_optimizer_state_dict"])
            self.alg.learning_rate = checkpoint["learning_rate"]
            self.current_learning_iteration = int(checkpoint["iter"])
            torch.set_rng_state(checkpoint["torch_rng"].cpu())
            torch.cuda.set_rng_state_all([state.cpu() for state in checkpoint["cuda_rng"]])
            np.random.set_state(checkpoint["numpy_rng"])
            random.setstate(checkpoint["python_rng"])
            return checkpoint

    def gpu_read():
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
        return out

    def gpu_snapshot(label):
        out = gpu_read()
        print(f"CTBC_GPU_{label} {out} MiB (whole GPU, including other apps)", flush=True)

    original_reset = SimulationContext.reset
    def reset_with_hidden_robots(self, *reset_args, **reset_kwargs):
        stage = self.get_initial_stage()
        for index in range(args.num_envs):
            prim = stage.GetPrimAtPath(f"/World/envs/env_{index}/Robot")
            if not prim.IsValid():
                raise RuntimeError(f"Missing robot prim {index}")
            UsdGeom.Imageable(prim).MakeInvisible()
        return original_reset(self, *reset_args, **reset_kwargs)
    SimulationContext.reset = reset_with_hidden_robots

    task = "Isaac-Limx-WF-Blind-Flat-v0"
    cfg = parse_env_cfg(task, device="cuda:0", num_envs=args.num_envs)
    cfg.seed = args.seed
    cfg.scene.contact_forces.update_period = 0.02
    if args.test_conditioned_rewards:
        cfg.rewards.ctbc_target = RewardTermCfg(func=ctbc_reward.target_tracking, weight=0.8,
                                                params={"action_scale": 0.25})
        cfg.rewards.ctbc_air = RewardTermCfg(func=ctbc_reward.air_time, weight=2.0)
        cfg.rewards.ctbc_contact = RewardTermCfg(func=ctbc_reward.contact_number, weight=2.0,
                                                 params={"contact_threshold": 1.0})
        if args.paper_terrain:
            cfg.rewards.ctbc_clearance = RewardTermCfg(
                func=ctbc_reward.terrain_clearance, weight=2.0,
                params={"wheel_radius": 0.127, "minimum": 0.02, "maximum": 0.15},
            )
        else:
            cfg.rewards.ctbc_clearance = RewardTermCfg(
                func=ctbc_reward.box_clearance, weight=2.0,
                params={"wheel_radius": 0.127, "box_front": 0.70, "box_back": 1.0,
                        "box_half_width": 0.75, "box_height": 0.08, "minimum": 0.02, "maximum": 0.15},
            )
    # URDF/deployment-derived diagnostic limit; paper value is not confirmed.
    cfg.scene.robot.actuators["wheels"].effort_limit = None
    cfg.scene.robot.actuators["wheels"].effort_limit_sim = 40.0
    if args.paper_terrain:
        cfg.scene.terrain.terrain_type = "generator"
        cfg.scene.terrain.terrain_generator = make_terrain_cfg()
        cfg.scene.terrain.max_init_terrain_level = 1
        cfg.scene.height_scanner = RayCasterCfg(
            prim_path="{ENV_REGEX_NS}/Robot/base_Link",
            offset=RayCasterCfg.OffsetCfg(pos=(0., 0., 0.5)), ray_alignment="yaw",
            pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=(1.0, 0.6)),
            mesh_prim_paths=["/World/ground"], update_period=0.02,
        )
        apply_paper_observation_profile(cfg)
        if args.paper_reward_subset:
            apply_paper_reward_subset(cfg, stage=args.stage, base_height_target=0.8,
                                      minimum_clearance=0.02, maximum_clearance=0.15)
        if args.paper_randomization_subset:
            apply_paper_randomization_subset(cfg)
            apply_provisional_terrain_curriculum(cfg)
    else:
        cfg.scene.step_obstacle = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/StepObstacle",
            spawn=sim_utils.CuboidCfg(size=(0.30, 1.50, 0.08),
                                      collision_props=sim_utils.CollisionPropertiesCfg()),
            init_state=AssetBaseCfg.InitialStateCfg(pos=(0.85, 0.0, 0.04)),
        )
    if args.near_step:
        # Controlled smoke-test initialization; not a paper training setup.
        cfg.events.reset_robot_base.params["pose_range"] = {"x": (0.50, 0.50), "y": (0., 0.), "yaw": (0., 0.)}
        cfg.events.reset_robot_base.params["velocity_range"] = {k: (0., 0.) for k in ("x", "y", "z", "roll", "pitch", "yaw")}
        cfg.events.reset_robot_base.params["velocity_range"]["x"] = (0.5, 0.5)
        cfg.events.reset_robot_joints.params["position_range"] = (0., 0.)
        cfg.events.reset_robot_joints.params["velocity_range"] = (0., 0.)
        cfg.events.push_robot = None
        # Keep this artificial integration probe alive long enough to observe
        # the full pulse even if the untrained robot falls. Not a training setup.
        cfg.terminations.base_contact = None
    if args.verify_closed_loop:
        # Reuse the independently validated actor to drive into the step.
        # This controlled plumbing check is not a paper training run.
        cfg.events.reset_robot_base.params["pose_range"] = {"x": (0., 0.), "y": (0., 0.), "yaw": (0., 0.)}
        cfg.events.reset_robot_base.params["velocity_range"] = {k: (0., 0.) for k in ("x", "y", "z", "roll", "pitch", "yaw")}
        cfg.events.reset_robot_joints.params["position_range"] = (0., 0.)
        cfg.events.reset_robot_joints.params["velocity_range"] = (0., 0.)
        cfg.events.push_robot = None
        cfg.observations.policy.enable_corruption = False
        cfg.observations.obsHistory.enable_corruption = False
        cfg.commands.base_velocity.heading_command = False
        cfg.commands.base_velocity.rel_heading_envs = 0.0
        cfg.commands.base_velocity.rel_standing_envs = 0.0
        cfg.commands.base_velocity.ranges.lin_vel_x = (0.35, 0.35)
        cfg.commands.base_velocity.ranges.lin_vel_y = (0., 0.)
        cfg.commands.base_velocity.ranges.ang_vel_z = (0., 0.)
    if args.verify_mixed_contact:
        # Controlled initial pose/command and pretrained actor only for a
        # contact plumbing check; physical randomization and delay remain on.
        cfg.events.reset_robot_base.params["pose_range"] = {"x": (0., 0.), "y": (0., 0.), "yaw": (0., 0.)}
        cfg.events.reset_robot_base.params["velocity_range"] = {k: (0., 0.) for k in ("x", "y", "z", "roll", "pitch", "yaw")}
        cfg.events.reset_robot_joints.params["position_range"] = (0., 0.)
        cfg.events.reset_robot_joints.params["velocity_range"] = (0., 0.)
        cfg.observations.policy.enable_corruption = False
        cfg.observations.obsHistory.enable_corruption = False
        # The borrowed LimX diagnostic actor expects this observation scale.
        cfg.observations.policy.base_ang_vel.scale = 0.25
        cfg.observations.obsHistory.base_ang_vel.scale = 0.25
        cfg.commands.base_velocity.heading_command = False
        cfg.commands.base_velocity.rel_heading_envs = 0.0
        cfg.commands.base_velocity.rel_standing_envs = 0.0
        cfg.commands.base_velocity.ranges.lin_vel_x = (0.35, 0.35)
        cfg.commands.base_velocity.ranges.lin_vel_y = (0., 0.)
        cfg.commands.base_velocity.ranges.ang_vel_z = (0., 0.)
        cfg.curriculum.terrain_levels = None  # keep the selected diagnostic stair tile fixed
    torch.manual_seed(args.seed)
    env = gym.make(task, cfg=cfg)
    if args.paper_randomization_subset:
        robot = env.unwrapped.scene["robot"]
        for name, actuator in robot.actuators.items():
            limits = robot.data.joint_effort_limits[:, actuator.joint_indices]
            if not torch.allclose(actuator.effort_limit, limits):
                raise RuntimeError(f"Randomized PhysX and torque-estimate limits differ for {name}")
        print("CTBC_EFFORT_LIMITS_ALIGNED physical_and_reward_estimate", flush=True)
    if args.verify_mixed_contact:
        from isaaclab.utils.warp import raycast_mesh
        terrain = env.unwrapped.scene.terrain
        terrain.terrain_levels[:] = 0
        terrain.terrain_types[:] = 4  # one of the six stair columns
        terrain.env_origins[:] = terrain.terrain_origins[0, 4]
        origin = terrain.terrain_origins[0, 4]
        xs = torch.linspace(-2.8, -0.5, 231, device="cuda:0")
        starts = origin.expand(1, xs.numel(), 3).clone()
        starts[0, :, 0] += xs
        starts[0, :, 2] += 3.0
        directions = torch.zeros_like(starts)
        directions[..., 2] = -1.0
        scanner = env.unwrapped.scene["height_scanner"]
        heights = raycast_mesh(starts, directions, mesh=scanner.meshes[scanner.cfg.mesh_prim_paths[0]])[0][0, :, 2]
        if not torch.isfinite(heights).all():
            raise RuntimeError("Stair probe could not raycast terrain")
        risers = ((heights[1:] - heights[:-1]) > 0.04).nonzero(as_tuple=False).flatten()
        if len(risers) == 0:
            raise RuntimeError("No upward stair riser found")
        pick = risers[(xs[risers] + 1.5).abs().argmin()]
        # Spawn on the tread immediately before the chosen riser. A larger
        # setback can cross the preceding riser on ~0.5 m treads and create
        # a misleading contact before the robot reaches the chosen obstacle.
        start_x = float(xs[pick] - 0.26)
        base_index = (xs - start_x).abs().argmin()
        ground_offset = float(heights[base_index] - origin[2])
        pose = env.unwrapped.event_manager.get_term_cfg("reset_robot_base").params["pose_range"]
        pose.update(x=(start_x, start_x), z=(ground_offset, ground_offset))
        env.unwrapped.ctbc_probe_riser_x = origin[0] + xs[pick]
        print(f"CTBC_MIXED_CONTACT_SETUP riser_x={float(xs[pick]):.3f} start_x={start_x:.3f} ground_offset={ground_offset:.3f}", flush=True)
    if args.paper_randomization_subset:
        env.unwrapped.ctbc_action_delay = PhysicsStepActionDelay(env.unwrapped)
    if args.paper_reward_subset:
        actual = set(env.unwrapped.reward_manager.active_terms)
        expected = {"paper_vx", "paper_vy", "paper_wz", "paper_default_pose", "paper_base_height",
                    "paper_orientation", "paper_lin_z", "paper_ang_xy", "paper_torques", "paper_dof_acc",
                    "paper_dof_vel", "paper_action_rate", "paper_action_smooth", "ctbc_target", "ctbc_air",
                    "ctbc_contact", "ctbc_clearance", "paper_opposite_base_velocity", "paper_wheel_spin",
                    "paper_vx_potential", "paper_vy_potential", "paper_wz_potential", "paper_nominal_foot",
                    "paper_feet_distance", "paper_wheel_zero_velocity", "paper_opposite_wheel_velocity",
                    "paper_collision", "paper_wheel_force_limit", "paper_joint_limits"}
        if args.stage == 2:
            expected.add("paper_same_foot_x")
        if actual != expected:
            raise RuntimeError(f"Unexpected reward terms: {actual ^ expected}")
        print(f"CTBC_PAPER_REWARD_SUBSET {sorted(actual)}", flush=True)
    contact_sensor = env.unwrapped.scene["contact_forces"]
    wheel_ids = [contact_sensor.body_names.index(name) for name in ("wheel_L_Link", "wheel_R_Link")]
    action_term = env.unwrapped.action_manager.get_term("joint_pos")
    names = action_term._joint_names
    if env.unwrapped.action_manager.active_terms != ["joint_pos", "joint_vel"] or action_term.action_dim != 6:
        raise RuntimeError("Unexpected action ordering")
    mixer = CTBCActionMixer(args.num_envs, "cuda:0", dt=env.unwrapped.step_dt,
                            hip_amplitude=args.hip_amplitude, action_scale=0.25,
                            hip_indices=(names.index("hip_L_Joint"), names.index("hip_R_Joint")),
                            knee_indices=(names.index("knee_L_Joint"), names.index("knee_R_Joint")),
                            leg_signs=(1, -1), anneal_horizon=args.anneal_horizon,
                            contact_trigger=args.variant not in ("no_contact", "no_both"),
                            feedforward=args.variant not in ("no_feedforward", "no_both"))
    env = CTBCActionWrapper(env, mixer, wheel_ids)
    adapted = LegacyObservationAdapter(env)
    agent_cfg = load_cfg_from_registry(task, "rsl_rl_cfg_entry_point").to_dict()
    agent_cfg["save_interval"] = args.save_interval
    if args.verify_closed_loop or args.verify_mixed_contact:
        agent_cfg["algorithm"]["learning_rate"] = 1e-6
        agent_cfg["algorithm"]["est_learning_rate"] = 1e-6
        agent_cfg["algorithm"]["schedule"] = "fixed"
    revision = subprocess.check_output(["git", "-C", str(PROJECT), "rev-parse", "HEAD"], text=True).strip()
    script_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    adapter_sha256 = hashlib.sha256((ROOT / "ctbc_legacy_adapter.py").read_bytes()).hexdigest()
    ctbc_source_sha256 = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                          for name in ("ctbc_core.py", "ctbc_action_mixer.py", "ctbc_gym_wrapper.py",
                                       "ctbc_conditional_rewards.py", "ctbc_isaac_reward_terms.py",
                                       "ctbc_paper_terrain.py", "ctbc_paper_observations.py",
                                       "ctbc_paper_reward_cfg.py", "ctbc_paper_reward_terms.py",
                                       "ctbc_paper_training_cfg.py", "ctbc_actuation_delay.py")}
    run_label = f"ctbc_stage{args.stage}" if args.experiment else "ppo_smoke"
    run_dir = ROOT / "runs" / f"{run_label}_{time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}"
    run_dir.mkdir(parents=True, exist_ok=False)
    manifest = {
        "task": task, "num_envs": args.num_envs, "additional_iterations": args.iterations,
        "seed": args.seed, "save_interval": args.save_interval, "upstream_revision": revision,
        "script_sha256": script_sha256,
        "adapter_sha256": adapter_sha256,
        "ctbc_source_sha256": ctbc_source_sha256,
        "source_checkpoint": str(args.resume.resolve()) if args.resume else None,
        "note": (f"CTBC reproduction experiment with unverified assumptions: Isaac Lab, approximate terrain/rewards/randomization, 40 Nm wheel limit, A={args.hip_amplitude}, anneal horizon={args.anneal_horizon}, IMU offset not implemented. Stage lengths are not established by the paper." if args.experiment else
                 f"Integration smoke only; approximate paper-shaped terrain and observation profile; assumed 40 Nm, A={args.hip_amplitude} and horizon={args.anneal_horizon}; rewards use approximate target/gating/raycast; vendor rewards excluded." if args.paper_reward_subset else
                 f"Integration smoke only; approximate paper-shaped terrain and observation profile; assumed 40 Nm, A={args.hip_amplitude} and horizon={args.anneal_horizon}; optional conditioned rewards use approximate target/gating/raycast; vendor flat rewards remain. Not paper training."
                 if args.paper_terrain else
                 f"Integration smoke only; 8 cm box, assumed 40 Nm, A={args.hip_amplitude}, horizon={args.anneal_horizon}, contact timing assumptions. Optional four rewards use assumed gate/target/box clearance; official flat rewards remain. Not the paper training task."),
        "near_step": args.near_step,
        "conditioned_rewards": args.test_conditioned_rewards,
        "verify_closed_loop": args.verify_closed_loop,
        "verify_mixed_contact": args.verify_mixed_contact,
        "anneal_horizon": args.anneal_horizon,
        "hip_amplitude": args.hip_amplitude,
        "experiment": args.experiment,
        "variant": args.variant,
        "paper_terrain": args.paper_terrain,
        "paper_reward_subset": args.paper_reward_subset,
        "paper_randomization_subset": args.paper_randomization_subset,
        "stage": args.stage,
        "stage1_checkpoint": str(args.initialize_stage2_from.resolve()) if args.initialize_stage2_from else None,
        "velocity_limits_rad_s": env.unwrapped.scene["robot"].data.joint_vel_limits[0].tolist(),
        "effort_limits_nm": env.unwrapped.scene["robot"].data.joint_effort_limits[0].tolist(),
        "joint_names": env.unwrapped.scene["robot"].joint_names,
        "torch_version": torch.__version__, "cuda_version": torch.version.cuda,
    }
    if args.resume:
        manifest["source_checkpoint_sha256"] = hashlib.sha256(args.resume.read_bytes()).hexdigest()
    if args.initialize_stage2_from:
        manifest["stage1_checkpoint_sha256"] = hashlib.sha256(args.initialize_stage2_from.read_bytes()).hexdigest()
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    dump_yaml(str(run_dir / "env.yaml"), cfg)
    dump_yaml(str(run_dir / "agent.yaml"), agent_cfg)
    runner = CheckpointRunner(adapted, agent_cfg, log_dir=str(run_dir), device="cuda:0")
    if args.verify_closed_loop or args.verify_mixed_contact:
        initial = torch.load(ROOT / "runs/official_actor_for_inference.pt", map_location="cuda:0", weights_only=False)
        if initial.get("format") != "ctbc_official_actor_v1":
            raise RuntimeError("Expected converted official diagnostic actor")
        actor_state = runner.alg.actor_critic.state_dict()
        for key, value in initial["model_state_dict"].items():
            if key.startswith("actor."):
                actor_state[key] = value
        runner.alg.actor_critic.load_state_dict(actor_state)
        runner.alg.encoder.load_state_dict(initial["encoder_state_dict"])
        with torch.no_grad():
            runner.alg.actor_critic.logstd.fill_(math.log(0.01))
        print("CTBC_CONTROLLED_ACTOR_LOADED diagnostic_only", flush=True)
    if args.resume:
        state = runner.restore(args.resume)
        print(f"CTBC_RESUMED iteration={state['iter']} lr={state['learning_rate']}", flush=True)
    if args.initialize_stage2_from:
        state = torch.load(args.initialize_stage2_from, map_location="cuda:0", weights_only=False)
        if (state.get("format") != "ctbc_tron1_baseline_v1" or state.get("stage", 1) != 1
                or not state.get("paper_reward_subset") or state.get("paper_randomization_subset", False) != args.paper_randomization_subset
                or state.get("verify_mixed_contact") is not False or state.get("verify_closed_loop", False)
                or state.get("experiment", False) != args.experiment
                or state.get("variant", "full") != args.variant
                or state.get("anneal_horizon", 100) != args.anneal_horizon
                or state.get("hip_amplitude", 0.06) != args.hip_amplitude
                or state.get("ctbc_source_sha256") != ctbc_source_sha256):
            raise ValueError("Stage 2 requires a compatible stage 1 paper-task checkpoint and matching source files")
        runner.alg.actor_critic.load_state_dict(state["model_state_dict"])
        runner.alg.encoder.load_state_dict(state["encoder_state_dict"])
        # Preserve annealing progress so a converged stage 1 never re-enables
        # feedforward guidance. Optimizer reset is an unconfirmed assumption.
        runner.current_learning_iteration = int(state["iter"])
        print(f"CTBC_STAGE2_INITIALIZED stage1_iteration={state['iter']} optimizer_reset=True anneal_preserved=True", flush=True)
    env.set_training_iteration(runner.current_learning_iteration)
    original_update = runner.alg.update
    def update_and_advance_iteration():
        result = original_update()
        env.set_training_iteration(env.iteration + 1)
        return result
    runner.alg.update = update_and_advance_iteration
    runner.run_end_iteration = runner.current_learning_iteration + args.iterations
    before = [p.detach().clone() for p in runner.alg.actor_critic.parameters()]
    gpu_snapshot("BEFORE")
    readings = []
    stop_sampling = threading.Event()
    def sample_gpu():
        while not stop_sampling.is_set():
            try:
                readings.append(int(gpu_read().split(",")[0].strip()))
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                print(f"CTBC_GPU_SAMPLE_ERROR {exc}", flush=True)
            stop_sampling.wait(0.5)
    sampler = threading.Thread(target=sample_gpu, daemon=True)
    sampler.start()
    start = time.perf_counter()
    try:
        runner.learn(num_learning_iterations=args.iterations, init_at_random_ep_len=False)
        torch.cuda.synchronize()
    finally:
        stop_sampling.set()
        sampler.join()
    duration = time.perf_counter() - start
    gpu_snapshot("AFTER")
    if readings:
        print(f"CTBC_GPU_SAMPLED_PEAK {max(readings)} MiB (whole GPU, sampled during PPO)", flush=True)
    params = list(runner.alg.actor_critic.parameters())
    if not all(torch.isfinite(p).all().item() for p in params):
        raise RuntimeError("PPO produced non-finite policy parameters")
    delta = sum((p.detach() - old).abs().sum().item() for p, old in zip(params, before))
    if delta == 0:
        raise RuntimeError("PPO did not change the policy parameters")
    print(f"CTBC_PPO_OK envs={args.num_envs} iterations={args.iterations} seconds={duration:.2f} parameter_delta_l1={delta:.6f} run_dir={run_dir}", flush=True)
    print(f"CTBC_ANNEAL_ITERATION {env.iteration}", flush=True)
    print(f"CTBC_ACTIVE_ENV_STEPS {env.active_environment_steps.item()} MAX_ACTION_DELTA {env.maximum_action_delta.item():.6f}", flush=True)
    print(f"CTBC_FORCE_MAX_N {env.maximum_horizontal_force.item():.3f} ABOVE_THRESHOLD_ENV_STEPS {env.threshold_environment_steps.item()}", flush=True)
    print(f"CTBC_CONDITIONED_REWARD_ENV_STEPS {env.nonzero_conditional_reward_steps.item()}", flush=True)
    if args.verify_mixed_contact:
        print(f"CTBC_ACTIVE_NEAR_RISER_ENV_STEPS {env.probe_near_riser_steps.item()} "
              f"ACTIVE_WITHOUT_TERMINATION_ENV_STEPS {env.probe_active_no_termination_steps.item()}", flush=True)
    if (args.verify_closed_loop or args.verify_mixed_contact) and (env.active_environment_steps.item() == 0
                                    or env.maximum_action_delta.item() <= 0
                                    or env.nonzero_conditional_reward_steps.item() == 0):
        raise RuntimeError("Controlled run did not exercise contact, nonzero action fusion and conditioned rewards")
except BaseException:
    traceback.print_exc()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(1)  # Isaac Sim may terminate the process during shutdown.
finally:
    if env is not None:
        env.close()
    app.close(wait_for_replicator=False, skip_cleanup=True)

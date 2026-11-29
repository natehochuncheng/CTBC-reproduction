"""Run the four provisional ablation paths in simulation without PPO updates."""
import os
import subprocess
import sys
import threading
import traceback
from pathlib import Path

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
readings = []
stop = threading.Event()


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
    from isaaclab_tasks.utils import parse_env_cfg
    from ctbc_action_mixer import CTBCActionMixer
    from ctbc_actuation_delay import PhysicsStepActionDelay
    from ctbc_gym_wrapper import CTBCActionWrapper
    from ctbc_paper_observations import apply_paper_observation_profile
    from ctbc_paper_reward_cfg import apply_paper_reward_subset
    from ctbc_paper_terrain import make_terrain_cfg
    from ctbc_paper_training_cfg import apply_paper_randomization_subset, apply_provisional_terrain_curriculum

    original_reset = SimulationContext.reset
    def hide_robots(self, *a, **kw):
        for i in range(2):
            prim = self.get_initial_stage().GetPrimAtPath(f"/World/envs/env_{i}/Robot")
            if not prim.IsValid():
                raise RuntimeError(f"Missing robot {i}")
            UsdGeom.Imageable(prim).MakeInvisible()
        return original_reset(self, *a, **kw)
    SimulationContext.reset = hide_robots

    cfg = parse_env_cfg("Isaac-Limx-WF-Blind-Flat-v0", device="cuda:0", num_envs=2)
    cfg.seed = 42
    cfg.scene.robot.actuators["wheels"].effort_limit = None
    cfg.scene.robot.actuators["wheels"].effort_limit_sim = 40.0
    cfg.scene.terrain.terrain_type = "generator"
    cfg.scene.terrain.terrain_generator = make_terrain_cfg()
    cfg.scene.terrain.max_init_terrain_level = 1
    cfg.scene.height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base_Link", offset=RayCasterCfg.OffsetCfg(pos=(0., 0., 0.5)),
        ray_alignment="yaw", pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=(1.0, 0.6)),
        mesh_prim_paths=["/World/ground"], update_period=0.02,
    )
    apply_paper_observation_profile(cfg)
    apply_paper_reward_subset(cfg, stage=1, base_height_target=0.8, minimum_clearance=0.02, maximum_clearance=0.15)
    apply_paper_randomization_subset(cfg)
    apply_provisional_terrain_curriculum(cfg)
    env = gym.make("Isaac-Limx-WF-Blind-Flat-v0", cfg=cfg)
    env.unwrapped.ctbc_action_delay = PhysicsStepActionDelay(env.unwrapped)
    robot = env.unwrapped.scene["robot"]
    for name, actuator in robot.actuators.items():
        if not torch.allclose(actuator.effort_limit, robot.data.joint_effort_limits[:, actuator.joint_indices]):
            raise RuntimeError(f"Effort limits do not agree for {name}")
    sensor = env.unwrapped.scene["contact_forces"]
    wheel_ids = [sensor.body_names.index(n) for n in ("wheel_L_Link", "wheel_R_Link")]
    names = env.unwrapped.action_manager.get_term("joint_pos")._joint_names
    for variant in ("full", "no_feedforward", "no_contact", "no_both"):
        mixer = CTBCActionMixer(2, "cuda:0", dt=env.unwrapped.step_dt, hip_amplitude=0.1363486,
                               action_scale=0.25, hip_indices=(names.index("hip_L_Joint"), names.index("hip_R_Joint")),
                               knee_indices=(names.index("knee_L_Joint"), names.index("knee_R_Joint")),
                               leg_signs=(1, -1), anneal_horizon=80000,
                               contact_trigger=variant not in ("no_contact", "no_both"),
                               feedforward=variant not in ("no_feedforward", "no_both"))
        wrapped = CTBCActionWrapper(env, mixer, wheel_ids)
        obs, _ = wrapped.reset()
        for _ in range(12):
            obs, reward, terminated, truncated, info = wrapped.step(torch.zeros((2, 8), device="cuda:0"))
            if not torch.isfinite(reward).all() or not all(torch.isfinite(v).all() for v in obs.values()):
                raise RuntimeError(f"Non-finite value in {variant}")
            if variant in ("no_feedforward", "no_both") and info["ctbc"]["fused_action"].abs().max().item() != 0:
                raise RuntimeError(f"Feedforward incorrectly active in {variant}")
        print(f"CTBC_ABLATION_SIM_OK variant={variant} steps=12 ppo_updates=0 "
              f"active_env_steps={wrapped.active_environment_steps.item()}", flush=True)
except BaseException:
    traceback.print_exc()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(1)
finally:
    stop.set()
    sampler.join()
    if readings:
        print(f"CTBC_ABLATION_GPU_PEAK {max(readings)} MiB whole GPU", flush=True)
    if env is not None:
        env.close()
    app.close(wait_for_replicator=False, skip_cleanup=True)

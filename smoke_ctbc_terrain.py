"""Check Tron1 against the CTBC-shaped terrain and critic-only height scan.

This keeps the vendor's existing actor/critic and is not a CTBC training run.
The paper observation profile and full rewards remain to be implemented.
"""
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
stop = threading.Event()
readings = []
def sample_gpu():
    while not stop.is_set():
        try:
            data = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used,memory.total",
                                            "--format=csv,noheader,nounits"], text=True).strip()
            readings.append(int(data.split(",")[0]))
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
    from isaaclab.managers import ObservationTermCfg, SceneEntityCfg
    from isaaclab.envs import mdp
    from isaaclab_tasks.utils import parse_env_cfg
    from ctbc_paper_terrain import make_terrain_cfg
    from ctbc_paper_observations import apply_paper_observation_profile
    from ctbc_isaac_reward_terms import terrain_wheel_clearance

    original_reset = SimulationContext.reset
    def hide_robots(self, *a, **kw):
        stage = self.get_initial_stage()
        for i in range(2):
            prim = stage.GetPrimAtPath(f"/World/envs/env_{i}/Robot")
            if not prim.IsValid():
                raise RuntimeError(f"Missing robot {i}")
            UsdGeom.Imageable(prim).MakeInvisible()
        return original_reset(self, *a, **kw)
    SimulationContext.reset = hide_robots

    cfg = parse_env_cfg("Isaac-Limx-WF-Blind-Flat-v0", device="cuda:0", num_envs=2)
    cfg.seed = 42
    cfg.scene.terrain.terrain_type = "generator"
    cfg.scene.terrain.terrain_generator = make_terrain_cfg()
    cfg.scene.terrain.max_init_terrain_level = 1
    cfg.scene.height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base_Link",
        offset=RayCasterCfg.OffsetCfg(pos=(0., 0., 0.5)),
        ray_alignment="yaw", pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=(1.0, 0.6)),
        mesh_prim_paths=["/World/ground"], update_period=0.02,
    )
    cfg.observations.critic.heights = ObservationTermCfg(
        func=mdp.height_scan, params={"sensor_cfg": SceneEntityCfg("height_scanner")}, scale=5.0)
    cfg.observations.policy.heights = None
    apply_paper_observation_profile(cfg)
    env = gym.make("Isaac-Limx-WF-Blind-Flat-v0", cfg=cfg)
    obs, _ = env.reset()
    scanner = env.unwrapped.scene["height_scanner"]
    if scanner.num_rays != 77 or obs["policy"].shape != (2, 28) or obs["critic"].shape != (2, 114):
        raise RuntimeError(f"Unexpected ray/actor/critic shape: {scanner.num_rays}, {obs['policy'].shape}, {obs['critic'].shape}")
    for _ in range(10):
        obs, reward, _, _, _ = env.step(torch.zeros((2, 8), device="cuda:0"))
        if not torch.isfinite(scanner.data.ray_hits_w).all() or not torch.isfinite(reward).all():
            raise RuntimeError("Non-finite ray hit or reward")
        if not all(torch.isfinite(value).all() for value in obs.values()):
            raise RuntimeError("Non-finite observation")
    clearance, valid = terrain_wheel_clearance(env.unwrapped, wheel_radius=0.127)
    if clearance.shape != (2, 2) or not valid.all() or not torch.isfinite(clearance).all():
        raise RuntimeError("Wheel ground raycast did not return four finite hits")
    print("CTBC_TERRAIN_ENV_OK", {"envs": 2, "steps": 10, "num_rays": scanner.num_rays,
          "shapes": {k: tuple(v.shape) for k, v in obs.items()},
          "wheel_clearance_m": clearance.tolist(),
          "note": "Critic 28+3+6+77; noise, force averaging and wheel-center clearance are approximate."}, flush=True)
except BaseException:
    traceback.print_exc()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(1)
finally:
    stop.set()
    sampler.join()
    if readings:
        print(f"CTBC_TERRAIN_GPU_SAMPLED_PEAK {max(readings)} MiB whole GPU", flush=True)
    if env is not None:
        env.close()
    app.close(wait_for_replicator=False, skip_cleanup=True)

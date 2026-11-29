"""Small, headless Tron1 environment check; no training or package installation."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT / "tron1-rl-isaaclab"
sys.path.insert(0, str(PROJECT / "rsl_rl"))
sys.path.insert(0, str(PROJECT / "exts" / "bipedal_locomotion"))

import h5py  # noqa: F401 -- load before Isaac Sim on this Windows environment
from isaacsim import SimulationApp

app = SimulationApp({"headless": True, "extra_args": [
    "--/app/vulkan=false",
    "--/persistent/isaac/asset_root/cloud=https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1",
]})
env = None
try:
    import gymnasium as gym
    import torch
    import bipedal_locomotion  # noqa: F401 -- registers environments
    from pxr import UsdGeom
    from isaaclab.sim import SimulationContext
    from isaaclab_tasks.utils import parse_env_cfg

    task = "Isaac-Limx-WF-Blind-Flat-v0"
    original_reset = SimulationContext.reset

    def reset_with_hidden_robots(self, *args, **kwargs):
        stage = self.get_initial_stage()
        for index in range(2):
            prim = stage.GetPrimAtPath(f"/World/envs/env_{index}/Robot")
            if not prim.IsValid():
                raise RuntimeError(f"Missing robot prim for environment {index}")
            UsdGeom.Imageable(prim).MakeInvisible()
        print("CTBC_SMOKE_HIDDEN_ROBOTS 2", flush=True)
        return original_reset(self, *args, **kwargs)

    SimulationContext.reset = reset_with_hidden_robots
    cfg = parse_env_cfg(task, device="cuda:0", num_envs=2)
    cfg.seed = 42
    env = gym.make(task, cfg=cfg)
    obs, _ = env.reset()
    robot = env.unwrapped.scene["robot"]
    print("CTBC_SMOKE_JOINT_NAMES", robot.joint_names, flush=True)
    print("CTBC_SMOKE_JOINT_VEL_LIMITS_RAD_S", robot.data.joint_vel_limits[0].tolist(), flush=True)
    print("CTBC_SMOKE_JOINT_EFFORT_LIMITS_NM", robot.data.joint_effort_limits[0].tolist(), flush=True)
    print("CTBC_SMOKE_ACTION_SHAPE", env.unwrapped.action_manager.action.shape, flush=True)
    print("CTBC_SMOKE_OBS_SHAPES", {k: tuple(v.shape) for k, v in obs.items()}, flush=True)
    for _ in range(10):
        actions = torch.zeros_like(env.unwrapped.action_manager.action)
        obs, reward, terminated, truncated, _ = env.step(actions)
        if not all(torch.isfinite(v).all().item() for v in obs.values()):
            raise RuntimeError("Non-finite observations")
        if not torch.isfinite(reward).all().item():
            raise RuntimeError("Non-finite rewards")
    print("CTBC_SMOKE_OK: 2 environments, 10 zero-action steps, finite observations and rewards", flush=True)
    print("CTBC_SMOKE_GPU_PEAK_MIB", round(torch.cuda.max_memory_allocated() / 1024**2, 1), flush=True)
except BaseException:
    import os
    import traceback
    traceback.print_exc()
    sys.stdout.flush()
    sys.stderr.flush()
    # Isaac Sim's shutdown can terminate the process before a raised exception
    # reaches Python's exit handler. Preserve a failing status for automation.
    os._exit(1)
finally:
    if env is not None:
        env.close()
    app.close(wait_for_replicator=False, skip_cleanup=True)

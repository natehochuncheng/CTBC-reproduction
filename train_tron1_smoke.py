"""Check one PPO update using LimX's runner on the local Isaac Lab version.

This is a compatibility test, not a converged or paper reproduction run.
"""
import argparse
import hashlib
import json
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
args = parser.parse_args()
if args.num_envs < 4 or args.iterations < 1 or args.save_interval < 1:
    parser.error("use at least four environments and positive iterations/save interval")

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
    from isaaclab_tasks.utils import parse_env_cfg, load_cfg_from_registry
    from isaaclab.utils.io import dump_yaml
    from rsl_rl.runner import OnPolicyRunner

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
                "upstream_revision": revision,
                "script_sha256": script_sha256,
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all(),
                "numpy_rng": np.random.get_state(),
                "python_rng": random.getstate(),
                "infos": infos,
            }
            path = Path(path)
            temporary = path.with_name(path.name + ".tmp")
            torch.save(checkpoint, temporary)
            os.replace(temporary, path)

        def restore(self, path):
            checkpoint = torch.load(path, map_location=self.device, weights_only=False)
            if checkpoint.get("format") != "ctbc_tron1_baseline_v1":
                raise ValueError("Not a checkpoint from this compatibility runner")
            if (checkpoint["num_envs"], checkpoint["seed"], checkpoint["upstream_revision"], checkpoint.get("script_sha256")) != (args.num_envs, args.seed, revision, script_sha256):
                raise ValueError("Resume requires the same environment count, seed, upstream revision and training script")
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

    class LegacyObservationAdapter:
        """Adapt Gymnasium observations to LimX's older RSL-RL runner API."""
        def __init__(self, gym_env):
            self.env = gym_env
            self.unwrapped = gym_env.unwrapped
            self.num_envs = self.unwrapped.num_envs
            self.num_actions = self.unwrapped.action_manager.total_action_dim
            self.device = self.unwrapped.device
            self.max_episode_length = self.unwrapped.max_episode_length
            self.cfg = self.unwrapped.cfg

        @property
        def episode_length_buf(self):
            return self.unwrapped.episode_length_buf

        @episode_length_buf.setter
        def episode_length_buf(self, value):
            self.unwrapped.episode_length_buf = value

        def reset(self):
            obs, extra = self.env.reset()
            extra["observations"] = obs
            return obs["policy"], extra

        def get_observations(self):
            obs = self.unwrapped.observation_manager.compute()
            return obs["policy"], {"observations": obs}

        def step(self, actions):
            obs, reward, terminated, truncated, extra = self.env.step(actions)
            extra["observations"] = obs
            if not self.cfg.is_finite_horizon:
                extra["time_outs"] = truncated
            return obs["policy"], reward, (terminated | truncated).long(), extra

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
    torch.manual_seed(args.seed)
    env = gym.make(task, cfg=cfg)
    adapted = LegacyObservationAdapter(env)
    agent_cfg = load_cfg_from_registry(task, "rsl_rl_cfg_entry_point").to_dict()
    agent_cfg["save_interval"] = args.save_interval
    revision = subprocess.check_output(["git", "-C", str(PROJECT), "rev-parse", "HEAD"], text=True).strip()
    script_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    run_dir = ROOT / "runs" / f"ppo_smoke_{time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}"
    run_dir.mkdir(parents=True, exist_ok=False)
    manifest = {
        "task": task, "num_envs": args.num_envs, "additional_iterations": args.iterations,
        "seed": args.seed, "save_interval": args.save_interval, "upstream_revision": revision,
        "script_sha256": script_sha256,
        "source_checkpoint": str(args.resume.resolve()) if args.resume else None,
        "note": "Baseline compatibility run; environment state resets on resume, not a bitwise continuation.",
        "velocity_limits_rad_s": env.unwrapped.scene["robot"].data.joint_vel_limits[0].tolist(),
        "effort_limits_nm": env.unwrapped.scene["robot"].data.joint_effort_limits[0].tolist(),
        "joint_names": env.unwrapped.scene["robot"].joint_names,
        "torch_version": torch.__version__, "cuda_version": torch.version.cuda,
    }
    if args.resume:
        manifest["source_checkpoint_sha256"] = hashlib.sha256(args.resume.read_bytes()).hexdigest()
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    dump_yaml(str(run_dir / "env.yaml"), cfg)
    dump_yaml(str(run_dir / "agent.yaml"), agent_cfg)
    runner = CheckpointRunner(adapted, agent_cfg, log_dir=str(run_dir), device="cuda:0")
    if args.resume:
        state = runner.restore(args.resume)
        print(f"CTBC_RESUMED iteration={state['iter']} lr={state['learning_rate']}", flush=True)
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
except BaseException:
    traceback.print_exc()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(1)  # Isaac Sim may terminate the process during shutdown.
finally:
    if env is not None:
        env.close()
    app.close(wait_for_replicator=False, skip_cleanup=True)

"""Compare baseline checkpoints in seeded 10-second flat-ground trials."""
import argparse
import json
import os
import sys
import traceback
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("checkpoints", type=Path, nargs="+")
parser.add_argument("--num-envs", type=int, default=32)
parser.add_argument("--steps", type=int, default=500)
parser.add_argument("--seed", type=int, default=1234)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
if args.num_envs < 1 or args.steps < 1:
    parser.error("environment count and steps must be positive")
ROOT = Path(__file__).resolve().parent
PROJECT = ROOT / "tron1-rl-isaaclab"
sys.path.insert(0, str(PROJECT / "rsl_rl"))
sys.path.insert(0, str(PROJECT / "exts" / "bipedal_locomotion"))
sys.path.insert(0, str(ROOT / "local_deps"))
import h5py  # noqa: F401
if any(path.suffix.lower() == ".onnx" for path in args.checkpoints):
    # Import the native runtime before Isaac Sim to avoid a Windows DLL conflict.
    import onnxruntime as ort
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
    from isaaclab_tasks.utils import parse_env_cfg
    from rsl_rl.modules import ActorCritic, MLP_Encoder

    original_reset = SimulationContext.reset
    def hide_robot(self, *a, **kw):
        stage = self.get_initial_stage()
        for i in range(args.num_envs):
            prim = stage.GetPrimAtPath(f"/World/envs/env_{i}/Robot")
            if not prim.IsValid():
                raise RuntimeError(f"Missing robot {i}")
            UsdGeom.Imageable(prim).MakeInvisible()
        return original_reset(self, *a, **kw)
    SimulationContext.reset = hide_robot

    cfg = parse_env_cfg("Isaac-Limx-WF-Blind-Flat-v0", device="cuda:0", num_envs=args.num_envs)
    cfg.seed = args.seed
    cfg.events.push_robot = None
    cfg.observations.policy.enable_corruption = False
    cfg.observations.obsHistory.enable_corruption = False
    env = gym.make("Isaac-Limx-WF-Blind-Flat-v0", cfg=cfg)
    robot = env.unwrapped.scene["robot"]
    all_results = []
    for path in args.checkpoints:
        is_onnx = path.suffix.lower() == ".onnx"
        if is_onnx:
            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            encoder_session = ort.InferenceSession(str(path.with_name("encoder.onnx")), options, providers=["CPUExecutionProvider"])
            policy_session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
            state = {"iter": None}
        else:
            state = torch.load(path, map_location="cuda:0", weights_only=False)
            if state.get("format") not in {"ctbc_tron1_baseline_v1", "ctbc_official_actor_v1"}:
                raise ValueError("Unsupported checkpoint")
            encoder = MLP_Encoder(280, 3, hidden_dims=[256, 128], activation="elu", output_detach=True).to("cuda:0")
            actor = ActorCritic(34, 224, 8, actor_hidden_dims=[512, 256, 128], critic_hidden_dims=[512, 256, 128], activation="elu").to("cuda:0")
            encoder.load_state_dict(state["encoder_state_dict"])
            actor.load_state_dict(state["model_state_dict"])
            encoder.eval()
            actor.eval()
        env.unwrapped.seed(args.seed)
        obs, _ = env.reset()
        alive = torch.ones(args.num_envs, dtype=torch.bool, device="cuda:0")
        first_failure_steps = torch.full((args.num_envs,), args.steps, device="cuda:0", dtype=torch.long)
        total_error = 0.0
        valid_samples = 0
        with torch.no_grad():
            for step in range(args.steps):
                # Compare planar body velocity with the command used for this action.
                error = torch.linalg.vector_norm(robot.data.root_lin_vel_b[:, :2] - obs["commands"][:, :2], dim=1)
                total_error += error[alive].sum().item()
                valid_samples += int(alive.sum().item())
                if is_onnx:
                    history_np = obs["obsHistory"].flatten(start_dim=1).cpu().numpy()
                    policy_np = obs["policy"].cpu().numpy()
                    command_np = obs["commands"].cpu().numpy()
                    output = []
                    for history, policy_obs, command in zip(history_np, policy_np, command_np):
                        latent = encoder_session.run(None, {encoder_session.get_inputs()[0].name: history})[0]
                        actor_input = np.concatenate((latent, policy_obs, command)).astype(np.float32)
                        output.append(policy_session.run(None, {policy_session.get_inputs()[0].name: actor_input})[0])
                    actions = torch.from_numpy(np.stack(output)).to("cuda:0")
                else:
                    latent = encoder.encode(obs["obsHistory"].flatten(start_dim=1))
                    actions = actor.act_inference(torch.cat((latent, obs["policy"], obs["commands"]), dim=-1))
                if not torch.isfinite(actions).all().item():
                    raise RuntimeError("Non-finite policy action")
                obs, _, terminated, truncated, _ = env.step(actions)
                new_failures = alive & terminated
                first_failure_steps[new_failures] = step + 1
                alive &= ~(terminated | truncated)
                if not alive.any().item():
                    break
        result = {
            "checkpoint": str(path.resolve()), "iteration": state["iter"],
            "num_envs": args.num_envs, "steps": args.steps, "seed": args.seed,
            "survived_full_trial": int(alive.sum().item()),
            "mean_time_to_first_failure_or_end_s": float(first_failure_steps.float().mean().item() * env.unwrapped.step_dt),
            "mean_planar_velocity_error_while_alive_m_s": total_error / valid_samples if valid_samples else None,
            "evaluation": "Random velocity commands and reset randomization; observation noise and external pushes disabled. Metrics stop at first termination. Simulator may auto-reset after termination.",
        }
        all_results.append(result)
        print("CTBC_FLAT_EVAL", json.dumps(result), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
except BaseException:
    traceback.print_exc()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(1)
finally:
    if env is not None:
        env.close()
    app.close(wait_for_replicator=False, skip_cleanup=True)

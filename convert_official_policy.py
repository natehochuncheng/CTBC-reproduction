"""Convert LimX's published ONNX actor/encoder for local inference checks.

This is not a full PPO training checkpoint: the critic is untrained and no
optimizer state exists. Validate numerical equivalence before using outputs.
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT / "tron1-rl-isaaclab"
POLICY = ROOT / "tron1-rl-deploy-python/controllers/model/WF_TRON1A/policy/isaaclab"
sys.path.insert(0, str(PROJECT / "rsl_rl"))
sys.path.insert(0, str(ROOT / "local_deps"))
import numpy as np
import onnx
from onnx import numpy_helper
import onnxruntime as ort
import torch
from rsl_rl.modules import ActorCritic, MLP_Encoder

torch.manual_seed(42)
actor = ActorCritic(34, 224, 8, actor_hidden_dims=[512, 256, 128], critic_hidden_dims=[512, 256, 128], activation="elu")
encoder = MLP_Encoder(280, 3, hidden_dims=[256, 128], activation="elu", output_detach=True)

def transfer(path, network):
    model = onnx.load(str(path))
    values = {x.name: numpy_helper.to_array(x).copy() for x in model.graph.initializer}
    weights = [values[x.name] for x in model.graph.initializer if x.name.startswith("onnx::MatMul_")]
    biases = [values[x.name] for x in model.graph.initializer if x.name.endswith(".bias")]
    linear = [layer for layer in network if isinstance(layer, torch.nn.Linear)]
    if len(weights) != len(linear) or len(biases) != len(linear):
        raise ValueError("Unexpected network layer structure")
    with torch.no_grad():
        for layer, weight, bias in zip(linear, weights, biases):
            if weight.T.shape != tuple(layer.weight.shape) or bias.shape != tuple(layer.bias.shape):
                raise ValueError("Unexpected network layer dimensions")
            layer.weight.copy_(torch.from_numpy(weight.T.copy()))
            layer.bias.copy_(torch.from_numpy(bias))

transfer(POLICY / "policy.onnx", actor.actor)
transfer(POLICY / "encoder.onnx", encoder.encoder)
actor.eval()
encoder.eval()
options = ort.SessionOptions()
options.intra_op_num_threads = 1
rng = np.random.default_rng(1234)
errors = {}
for name, model, size in [("policy", actor.actor, 34), ("encoder", encoder.encoder, 280)]:
    session = ort.InferenceSession(str(POLICY / f"{name}.onnx"), options, providers=["CPUExecutionProvider"])
    sample = rng.normal(0, 1, (32, size)).astype(np.float32)
    expected = np.stack([session.run(None, {session.get_inputs()[0].name: x})[0] for x in sample])
    with torch.no_grad():
        actual = model(torch.from_numpy(sample)).numpy()
    errors[name] = float(np.max(np.abs(expected - actual)))
    if not np.allclose(expected, actual, rtol=1e-5, atol=1e-5):
        raise RuntimeError(f"{name} output does not match ONNX: {errors[name]}")

output = ROOT / "runs" / "official_actor_for_inference.pt"
output.parent.mkdir(parents=True, exist_ok=True)
torch.save({
    "format": "ctbc_official_actor_v1", "iter": None,
    "model_state_dict": actor.state_dict(), "encoder_state_dict": encoder.state_dict(),
    "source_policy_sha256": hashlib.sha256((POLICY / "policy.onnx").read_bytes()).hexdigest(),
    "source_encoder_sha256": hashlib.sha256((POLICY / "encoder.onnx").read_bytes()).hexdigest(),
    "warning": "Inference only: critic is randomly initialized and optimizer states are absent.",
}, output)
print(json.dumps({"output": str(output), "max_abs_error": errors}, indent=2))

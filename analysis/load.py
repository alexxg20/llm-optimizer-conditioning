import sys
from pathlib import Path
import torch
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gpt_model import GPT, GPTConfig

def read_state(ckpt_path):
    if ckpt_path.endswith(".safetensors"):
        state = load_file(ckpt_path, device="cpu")          # plain dict of tensors
        step = int(Path(ckpt_path).stem.split("step")[-1])   # step is in the file name
    else:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        state = ckpt["model"] if "model" in ckpt else ckpt
        step = ckpt.get("step")
    return state, step

def load_model(ckpt_path, device="cuda", bf16_embeddings=True):
    config = GPTConfig(vocab_size=50304, n_layer=12, n_head=6, n_embd=768)
    state, step = read_state(ckpt_path)
    print("checkpoint step:", step)
    state = {k.replace("_orig_mod.", "").replace("module.", ""): v for k, v in state.items()}
    model = GPT(config)
    model.load_state_dict(state, strict=True)
    model = model.float().to(device).eval()
    if bf16_embeddings:
        # the checkpoint stores these in bf16, so keeping them in bf16 loses nothing
        model.transformer.wte.to(torch.bfloat16)
        model.transformer.vte.to(torch.bfloat16)
    print(f"loaded {ckpt_path} with {sum(p.numel() for p in model.parameters())/1e6:.1f}M parameters")
    return model

def load_adam_lmhead(full_path, step, W):
    """Adam's state for lm_head (optimizers[1] in build_optimizers(), pretraining/train_feasibility.py) from a
    full checkpoint, after checking that its lm_head equals W."""
    full = torch.load(full_path, map_location="cpu", mmap=True, weights_only=True)
    assert full["step"] == step, f"full checkpoint is at step {full['step']}, not {step}"
    w_diff = float((full["model"]["lm_head.weight"].float().to(W.device) - W).abs().max())
    assert w_diff == 0.0, f"lm_head differs between the weights and the full checkpoint (max |diff| = {w_diff:.3e})"
    opt = full["optimizers"][1]
    (state,) = opt["state"].values()
    group = opt["param_groups"][0]
    m, v = state["exp_avg"].float().to(W.device), state["exp_avg_sq"].float().to(W.device)
    assert m.shape == W.shape and v.shape == W.shape
    return {"m": m, "v": v, "beta1": group["betas"][0], "beta2": group["betas"][1], "eps": group["eps"],
            "lr": group["lr"], "t": float(state["step"])}

def adam_next_step(adam, g):
    """(m'_hat, sqrt(v'_hat)) of Adam's next update m'_hat / (sqrt(v'_hat) + eps) if its next gradient were g.
    v' must include g: dividing by the stored v alone blows up coordinates whose stored v is ~0."""
    b1, b2, t1 = adam["beta1"], adam["beta2"], adam["t"] + 1
    m1_hat = (b1 * adam["m"] + (1 - b1) * g) / (1 - b1 ** t1)
    return m1_hat, ((b2 * adam["v"] + (1 - b2) * g * g) / (1 - b2 ** t1)).sqrt()

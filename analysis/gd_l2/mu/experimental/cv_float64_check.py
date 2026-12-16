"""Float32 against float64 Rayleigh quotients of G along the flattest directions cv_structure.py found.

Rebuilds cv_structure.py's flattest structured direction (the head with the smallest bottom-axis Rayleigh quotient;
same seed and draws) and checks that its float32 Rayleigh quotient on all windows reproduces summary.json. Then
compares float32 and float64 on --sub windows for that direction, the saved Lanczos Ritz vector (if present) and a
random vector.
Only the first --tokens tokens of each window are used: the model is causal, so their per-token terms are the same
as in the full window, and a float64 product on 4,096 tokens does not fit in 11.5 GiB.

  python -m gd_l2.mu.experimental.cv_float64_check --ckpt $W8/model_step001530.safetensors --step 1530 --shard $VAL10
"""
import argparse, json, time
from pathlib import Path

import numpy as np
import torch

from common.gpt_model import norm
from common.load import load_model
from common.prox_hvp import block_mask, cache_last_block, make_matvec_last_block

p = argparse.ArgumentParser()
p.add_argument("--ckpt", required=True)
p.add_argument("--step", type=int, required=True)
p.add_argument("--shard", required=True)
p.add_argument("--res", default="gd_l2/mu/results/last_block/step001530_L11_attn-c-v", help="cv_structure.py output folder")
p.add_argument("--sub", type=int, nargs="+", default=[0, 32, 64, 96], help="windows for the comparison")
p.add_argument("--tokens", type=int, default=1024, help="first tokens of each window used for the comparison")
args = p.parse_args()

res = Path(args.res)
ref = json.loads((res / "summary.json").read_text())
cfg = ref["config"]
assert cfg["param"] == "attn.c_v.weight" and cfg["step"] == args.step
S, W = cfg["S"], cfg["W"]

t0 = time.time()
log = lambda msg: print(f"[{time.time() - t0:6.0f} s] {msg}", flush=True)
unit = lambda x: x / np.linalg.norm(x)


def load_shard(path):
    header = np.fromfile(path, dtype=np.int32, count=256)
    assert header[0] == 20240520 and header[1] == 1, "not a valid shard"
    return np.fromfile(path, dtype=np.uint16, count=int(header[2]), offset=256 * 4)


attn_blocksize = int(64 * ((args.step / 1530 * (1792 - 64) + 64) // 64))
tokens = load_shard(args.shard)
starts = np.linspace(0, len(tokens) - S - 1, W).astype(int)
windows = [torch.from_numpy(tokens[s : s + S].astype(np.int64)).cuda() for s in starts]
model = load_model(args.ckpt, bf16_embeddings=True)
model.requires_grad_(False)
blk = model.transformer.h[-1]
att = blk.attn
W_ref = att.c_v.weight.detach()
n = W_ref.numel()
H, hd, d = att.n_head, W_ref.shape[0] // att.n_head, W_ref.shape[1]
cache = cache_last_block(model, windows, attn_blocksize)
log(f"cached {len(windows)} windows; n = {n:,}")

# cv_structure.py draws u and v for its checks, then one a per head (power_iteration has its own generator)
rng = np.random.default_rng(cfg["seed"])
rng.standard_normal(n), rng.standard_normal(n)
a_heads = [unit(rng.standard_normal(hd)) for _ in range(H)]
v_rand = unit(rng.standard_normal(n))
head = int(np.argmin([h["rq_bottom"] for h in ref["structure"]["heads"]]))

Cz = torch.zeros(d, d, dtype=torch.float64, device="cuda")
with torch.no_grad():
    for w, (x, vi, x0) in zip(windows, cache):
        x, x0 = x.cuda(), x0.cuda()
        mask = block_mask(w, attn_blocksize)
        xa = norm(blk.lambdas[0] * x + blk.lambdas[1] * x0)
        q = norm(att.c_q(xa).view(1, -1, H, hd))
        k = norm(att.c_k(xa).view(1, -1, H, hd))
        qh, kh = att.rotary(q).transpose(1, 2), att.rotary(k).transpose(1, 2)
        A = torch.softmax(((qh @ kh.transpose(-2, -1)) / hd ** 0.5).masked_fill(~mask, float("-inf")), dim=-1)
        z = (A[:, head] @ xa).double()[0]
        Cz += z.T @ z
        del A, z
_, U = np.linalg.eigh((Cz / (W * S)).cpu().numpy())
M = np.zeros(W_ref.shape)
M[head * hd : (head + 1) * hd] = np.outer(a_heads[head], U[:, 0])
v_best = M.ravel()

mv_all, _ = make_matvec_last_block(model, ["attn.c_v.weight"], windows, cache, attn_blocksize)
rq_all = float(v_best @ mv_all(v_best))
rq_ref = ref["structure"]["heads"][head]["rq_bottom"]
log(f"float32 Rayleigh quotient of the rebuilt direction (head {head}) on all {W} windows: {rq_all:.6e} "
    f"(summary.json: {rq_ref:.6e})")
assert abs(rq_all - rq_ref) <= 1e-6 * rq_ref, "the rebuilt direction differs from cv_structure.py's"
del mv_all
torch.cuda.empty_cache()

vecs = {f"flattest (head {head} bottom axis)": v_best}
if (res / "ritz_vector.npy").exists():  # not in the repository; written by a cv_structure.py run with Lanczos
    vecs["Lanczos Ritz vector"] = unit(np.load(res / "ritz_vector.npy"))
vecs["random"] = v_rand
assert all(t.shape[1] == S for t in cache[0])
sub_w = [windows[i][: args.tokens] for i in args.sub]
sub_c = [tuple(t[:, : args.tokens] for t in cache[i]) for i in args.sub]
out = {"head": head, "rq_all_windows_float32": rq_all, "rq_summary": rq_ref, "sub": args.sub, "tokens": args.tokens,
       "directions": {}}
for dtype in (torch.float32, torch.float64):
    mvd, _ = make_matvec_last_block(model, ["attn.c_v.weight"], sub_w, sub_c, attn_blocksize, dtype=dtype)
    key = str(dtype).split(".")[-1]
    for name, x in vecs.items():
        t = time.time()
        out["directions"].setdefault(name, {})[key] = float(x @ mvd(x))
        out["directions"][name][f"seconds_{key}"] = time.time() - t
    del mvd
    torch.cuda.empty_cache()
for name, r in out["directions"].items():
    r["relative_difference"] = abs(r["float32"] - r["float64"]) / abs(r["float64"])
    log(f"{name:30s} float32 {r['float32']:.6e}  float64 {r['float64']:.6e}  relative difference "
        f"{r['relative_difference']:.1e}  (windows {args.sub}, first {args.tokens} tokens)")
(res / "float64_check.json").write_text(json.dumps(out, indent=2))
log(f"saved {res / 'float64_check.json'}")

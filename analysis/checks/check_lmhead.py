"""Check 1 (cached path vs full model) for the lm_head operator.

cv_structure.py runs three checks on the *last-block* cached path before it computes
anything. The lm_head path -- the one that produces the headline L = 10.16 -- has never
had the first of them: nobody has built make_matvec_lmhead and make_matvec_windows side
by side and compared their output on the same vector. This script does that.

What it checks, on check_windows x check_S tokens (short, because the full-model path is
expensive and correctness does not need the whole token set):

  cached_vs_full      ||G_cached v - G_full v|| / ||G_full v||
                      The caching of hidden states is only valid if those states really do
                      not depend on lm_head. If they were captured at the wrong point, or
                      the reduced function 30*tanh(h W^T / 30) does not reproduce what the
                      full model computes, the fast path is a well-behaved operator that is
                      not G. Only a comparison against the uncached path can see this.

  symmetry            |u'Gv - v'Gu| / |u'Gv|
                      G = (1/N) sum_t J_t' H_t J_t is symmetric for any J_t, so this must
                      hold exactly in exact arithmetic, with no reference value needed. It
                      fires if the jvp and vjp stages do not correspond to the same J_t.
                      Needs u != v: u'Gv = v'Gu is trivially true when u = v.

float32 vs float64 for this path is already covered by mu_float64.py (6.4e-7), so it is
not repeated here.

    python -m checks.check_lmhead --ckpt $W8/model_step001530.safetensors --step 1530 --shard $VAL10

Runtime: a few minutes on a V100. Writes checks/results/lmhead_step<step>.json.
"""
import argparse, json, platform, subprocess, time
from pathlib import Path

import numpy as np
import torch

from common.load import load_model
from common.prox_hvp import cache_hidden, make_matvec_lmhead, make_matvec_windows

p = argparse.ArgumentParser()
p.add_argument("--ckpt", required=True)
p.add_argument("--step", type=int, required=True)
p.add_argument("--shard", required=True)
p.add_argument("--S", type=int, default=4096, help="window length of the real runs (only sets the starts)")
p.add_argument("--W", type=int, default=128, help="window count of the real runs (only sets the starts)")
p.add_argument("--set", type=int, default=0)
p.add_argument("--check_windows", type=int, default=2)
p.add_argument("--check_S", type=int, default=1024, help="window length for the full-model check (memory)")
p.add_argument("--tol", type=float, default=1e-5, help="pass threshold for both checks")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out", default="checks/results")
args = p.parse_args()


def load_shard(path):
    header = np.fromfile(path, dtype=np.int32, count=256)
    assert header[0] == 20240520 and header[1] == 1, "not a valid shard"
    return np.fromfile(path, dtype=np.uint16, count=int(header[2]), offset=256 * 4)


t0 = time.time()
log = lambda msg: print(f"[{time.time() - t0:6.0f} s] {msg}", flush=True)
rng = np.random.default_rng(args.seed)
unit = lambda x: x / np.linalg.norm(x)

# ---------------------------------------------- setup, identical to run_power.py
attn_blocksize = int(64 * ((args.step / 1530 * (1792 - 64) + 64) // 64))
tokens = load_shard(args.shard)
starts = np.linspace(0, len(tokens) - args.S - 1 - args.set * args.S, args.W).astype(int) + args.set * args.S
assert np.all(np.diff(starts) >= args.S), "windows overlap"
windows = [torch.from_numpy(tokens[s : s + args.S].astype(np.int64)).cuda() for s in starts]

model = load_model(args.ckpt, bf16_embeddings=True)   # lm_head is not an embedding
model.requires_grad_(False)
W_ref = dict(model.named_parameters())["lm_head.weight"].detach()
n = W_ref.numel()
log(f"lm_head {tuple(W_ref.shape)}, n = {n:,}; attn_blocksize = {attn_blocksize}")

# the first check_windows windows, truncated to check_S tokens
cw = [w[: args.check_S] for w in windows[: args.check_windows]]
log(f"check on {len(cw)} windows x {args.check_S} tokens")

# ---------------------------------------------- the two implementations of the same operator
hs = cache_hidden(model, cw, attn_blocksize)                       # blocks run once
mv_cached, n_c = make_matvec_lmhead(W_ref, hs)                     # each product: lm_head only
mv_full, n_f = make_matvec_windows(model, {"lm_head.weight": W_ref}, cw, attn_blocksize)
assert n_c == n_f == n, f"dimension mismatch: {n_c}, {n_f}, {n}"

u = unit(rng.standard_normal(n)).astype(np.float32)
v = unit(rng.standard_normal(n)).astype(np.float32)

log("product 1/3: cached, v")
Gv_c = mv_cached(v).astype(np.float64)
log("product 2/3: cached, u   (for symmetry)")
Gu_c = mv_cached(u).astype(np.float64)
log("product 3/3: full model, v")
Gv_f = mv_full(v).astype(np.float64)

chk = {
    "cached_vs_full": float(np.linalg.norm(Gv_c - Gv_f) / np.linalg.norm(Gv_f)),
    "symmetry": float(abs(u @ Gv_c - v @ Gu_c) / abs(u @ Gv_c)),
}

# a couple of quantities that make the numbers readable rather than bare ratios
chk["rayleigh_cached"] = float(v @ Gv_c)
chk["rayleigh_full"] = float(v @ Gv_f)
chk["norm_Gv_full"] = float(np.linalg.norm(Gv_f))
chk["max_abs_diff"] = float(np.abs(Gv_c - Gv_f).max())

log("")
log(f"cached_vs_full     = {chk['cached_vs_full']:.3e}   (threshold {args.tol:.0e})")
log(f"symmetry           = {chk['symmetry']:.3e}   (threshold {args.tol:.0e})")
log(f"  v'Gv cached      = {chk['rayleigh_cached']:.9e}")
log(f"  v'Gv full model  = {chk['rayleigh_full']:.9e}")
log(f"  largest |diff|   = {chk['max_abs_diff']:.3e}  on ||Gv|| = {chk['norm_Gv_full']:.3e}")

passed = chk["cached_vs_full"] < args.tol and chk["symmetry"] < args.tol
chk["passed"] = bool(passed)
log("")
if passed:
    log("PASS: the cached lm_head path computes the same operator as the full model,")
    log("      and the operator it computes is symmetric.")
else:
    log("FAIL: at least one check is above threshold. Do not trust L from this path until")
    log("      this is resolved -- a converged eigenvalue of the wrong matrix looks normal.")

# ---------------------------------------------- save
try:
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip() or None
except Exception:
    commit = None

out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
dest = out / f"lmhead_step{args.step:06d}_set{args.set}.json"
dest.write_text(json.dumps({
    "config": vars(args) | {"attn_blocksize": attn_blocksize, "n": n,
                            "timestamp": time.strftime("%Y%m%d-%H%M%S"),
                            "git_commit": commit, "torch": torch.__version__,
                            "host": platform.node()},
    "checks": chk,
}, indent=2))
log(f"saved {dest}")
raise SystemExit(0 if passed else 1)
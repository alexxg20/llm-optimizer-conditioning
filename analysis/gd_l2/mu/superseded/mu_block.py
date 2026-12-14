"""mu for one parameter block of the Gauss-Newton matrix G.

  G is full rank      ->  mu = smallest eigenvalue of G
  G is not full rank  ->  mu = smallest nonzero eigenvalue of G

Blocks:
  --block lm_head   unembedding, lm_head.weight
  --block wte       embedding, transformer.wte.weight
  --block attn      query, key and value weights of one attention layer (--layer L)

Solvers for the shifted operator c*I - G:
  --solver lanczos  eigsh / ARPACK, k eigenvalues at once, NOT checkpointable
  --solver power    the same power iteration used for lambda_max; state is one vector,
                    so it checkpoints every --ckpt_every iterations and --resume continues it

Examples:
  python -m gd_l2.mu.superseded.mu_block --ckpt $W8/model_step001530.safetensors --step 1530 --shard $VAL10 \
      --block lm_head --lam_max <lambda_max of lm_head at step 1530>
  python -m gd_l2.mu.superseded.mu_block --ckpt $W8/model_step001530.safetensors --step 1530 --shard $VAL10 \
      --block lm_head --lam_max 10.156249046325684 \
      --solver power --ckpt_every 20 --max_hours 12 --resume
  python -m gd_l2.mu.superseded.mu_block --ckpt $W8/model_step001530.safetensors --step 1530 --shard $VAL10 \
      --block attn --layer 0 --lam_max <lambda_max of that block> --W 16
"""
import argparse, json, re, time
from pathlib import Path

import numpy as np
import torch
from scipy.sparse.linalg import LinearOperator, eigsh

from common.load import load_model
from common.prox_hvp import cache_hidden, make_matvec_lmhead, make_matvec_windows

p = argparse.ArgumentParser()
p.add_argument("--ckpt", required=True)
p.add_argument("--step", type=int, required=True)
p.add_argument("--shard", required=True)
p.add_argument("--block", required=True, choices=["lm_head", "wte", "attn"])
p.add_argument("--layer", type=int, default=0, help="attention layer, for --block attn")
p.add_argument("--S", type=int, default=4096, help="tokens per window")
p.add_argument("--W", type=int, default=128, help="number of windows")
p.add_argument("--set", type=int, default=0)
p.add_argument("--lam_max", type=float, required=True,
               help="lambda_max of this block from run_power.py (sets the shift)")
p.add_argument("--k", type=int, default=10, help="--solver lanczos: number of smallest eigenvalues")
p.add_argument("--rank_tol", type=float, default=1e-10,
               help="lm_head: hidden-state eigenvalues below rank_tol * largest count as zero")
p.add_argument("--zero_tol", type=float, default=1e-6,
               help="an eigenvalue below zero_tol * lam_max counts as zero")
p.add_argument("--seed", type=int, default=0)
# --- solver choice and checkpointing -------------------------------------------------
p.add_argument("--solver", choices=["lanczos", "power"], default="lanczos",
               help="power: the same power_iteration used for lambda_max; checkpointable")
p.add_argument("--iters", type=int, default=100000, help="--solver power: max iterations")
p.add_argument("--tol_power", type=float, default=1e-3,
               help="--solver power: stop when ||Bv - lam v|| / |lam| < tol")
p.add_argument("--min_iters", type=int, default=15, help="--solver power: never stop before this")
p.add_argument("--ckpt_every", type=int, default=20,
               help="--solver power: write the state file every N iterations")
p.add_argument("--max_hours", type=float, default=0.0,
               help="--solver power: stop cleanly after this many hours (0 = no limit)")
p.add_argument("--resume", action="store_true",
               help="--solver power: continue from the state file if it exists")
p.add_argument("--state", default=None, help="state file path (default: alongside the results)")
# -------------------------------------------------------------------------------------
p.add_argument("--out", default="gd_l2/mu/superseded/results")
p.add_argument("--exp", default="mu_block")
args = p.parse_args()


def load_shard(path):
    header = np.fromfile(path, dtype=np.int32, count=256)
    assert header[0] == 20240520 and header[1] == 1, "not a valid shard"
    return np.fromfile(path, dtype=np.uint16, count=int(header[2]), offset=256 * 4)


#  1. windows and the parameter block
attn_blocksize = int(64 * ((args.step / 1530 * (1792 - 64) + 64) // 64))
tokens = load_shard(args.shard)
starts = np.linspace(0, len(tokens) - args.S - 1 - args.set * args.S, args.W).astype(int) + args.set * args.S
assert np.all(np.diff(starts) >= args.S), "windows overlap"
windows = [torch.from_numpy(tokens[s : s + args.S].astype(np.int64)).cuda() for s in starts]

patterns = {
    "lm_head": r"^lm_head\.weight$",
    "wte": r"^transformer\.wte\.weight$",
    "attn": rf"^transformer\.h\.{args.layer}\.attn\.c_[qkv]\.weight$",
}
model = load_model(args.ckpt, bf16_embeddings=(args.block != "wte"))
model.requires_grad_(False)
theta_ref = {k: q.detach().float() for k, q in model.named_parameters()
             if re.search(patterns[args.block], k)}
assert theta_ref, "no parameter matched"
names = list(theta_ref)
shapes = {k: tuple(theta_ref[k].shape) for k in names}
offsets, acc = {}, 0
for k in names:
    offsets[k] = acc                       # start of this tensor in the flat vector
    acc += theta_ref[k].numel()
n = acc
print(f"block {args.block}: {len(names)} tensor(s), n = {n:,} parameters")
for k in names:
    print("   ", k, shapes[k])

# 2. the operator G (never formed)
## For lm_head it uses the cached hidden states, which is fast. For wte and attn it runs the full model for each window, which is slow.

if args.block == "lm_head":
    W_ref = theta_ref["lm_head.weight"]
    hs = cache_hidden(model, windows, attn_blocksize)
    matvec_raw, _ = make_matvec_lmhead(W_ref, hs)                  # fast
else:
    matvec_raw, _ = make_matvec_windows(model, theta_ref, windows, attn_blocksize)   # slow


def G(x):
    """Gauss-Newton matrix (averaged over windows) times a flat vector of length n."""
    return matvec_raw(np.asarray(x, dtype=np.float32).reshape(-1)).astype(np.float64)


# 3. exact null directions: projector Pn
rng = np.random.default_rng(args.seed)
probe = None                # one exact null vector, used to measure the noise floor
lam = args.lam_max

if args.block == "lm_head":
    V, d = W_ref.shape
    M = np.zeros((d, d), dtype=np.float64)
    for h in hs:
        hd = h.double().numpy()
        M += hd.T @ hd                                             # sum over tokens of h h^T
    evals, evecs = np.linalg.eigh(M)
    rel = evals / evals[-1]
    N = evecs[:, rel <= args.rank_tol]                             # d x m: unused hidden directions
    nullity = V * N.shape[1]
    print(f"[structure] hidden-state rank = {d - N.shape[1]} of {d}; exact nullity = {nullity:,}")

    def Pn(x):
        X = x.reshape(V, d)
        return (X @ N @ N.T).reshape(-1)

    if N.shape[1] > 0:
        probe = np.outer(rng.standard_normal(V), N[:, 0]).ravel()

elif args.block == "wte":
    V, d = shapes[names[0]]
    used = np.unique(np.concatenate([w.cpu().numpy() for w in windows]))
    unused = np.ones(V, dtype=bool)
    unused[used] = False
    nullity = int(unused.sum()) * d
    print(f"[structure] tokens used: {len(used):,} of {V:,}; unused: {int(unused.sum()):,}; "
          f"exact nullity = {nullity:,}")

    def Pn(x):
        X = x.reshape(V, d)
        return np.where(unused[:, None], X, 0.0).reshape(-1)       # keep unused rows only

    if nullity > 0:
        i = int(np.argmax(unused))
        probe = np.zeros(n)
        probe[i * d : (i + 1) * d] = rng.standard_normal(d)        # row of an unused token

else:  # attn: scaling one head's W_q or W_k leaves the QK-normalised output unchanged
    n_head = model.transformer.h[args.layer].attn.n_head
    heads = []                                                     # (start, end, unit vector)
    for k in names:
        if "c_q.weight" in k or "c_k.weight" in k:
            out_dim, in_dim = shapes[k]
            hd_ = out_dim // n_head
            W_t = theta_ref[k].cpu().numpy().astype(np.float64)
            for h in range(n_head):
                vec = W_t[h * hd_ : (h + 1) * hd_].ravel()
                s = offsets[k] + h * hd_ * in_dim
                heads.append((s, s + hd_ * in_dim, vec / np.linalg.norm(vec)))
    nullity = len(heads)
    print(f"[structure] exact nullity = {nullity} (one scale direction per head of W_q and W_k)")

    def Pn(x):
        y = np.zeros_like(x)
        for s, e, u in heads:
            y[s:e] += (x[s:e] @ u) * u                             # supports are disjoint
        return y

    if nullity > 0:
        s, e, u = heads[0]
        probe = np.zeros(n)
        probe[s:e] = u

# noise floor: G on an exact null direction should be zero, so this is rounding error
if probe is not None:
    floor = float(np.linalg.norm(G(probe)) / (lam * np.linalg.norm(probe)))
    print(f"[floor] relative size of G applied to an exact null direction: {floor:.3e}")
else:
    floor = None
    print("[floor] no exact null direction for this block")

# 4. operator on the complement of the null space
def Pc(x):
    return x - Pn(x)


c = 2.0 * lam          # value placed on the null space, so it sits at the bottom of the operator
count = {"products": 0}
t0 = time.time()


def Bop(x):
    """c*I - G restricted to the complement of the null space; zero on the null space."""
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    count["products"] += 1
    if count["products"] % 10 == 0:
        print(f"   product {count['products']}, {time.time() - t0:.0f} s", flush=True)
    y = Pc(x)
    if not np.any(y):
        return np.zeros(n)
    return c * y - Pc(G(y))


# 5. largest eigenvalues of Bop  ==  smallest eigenvalues of G on the complement
suffix0 = f"_L{args.layer}" if args.block == "attn" else ""
state_path = Path(args.state) if args.state else (
    Path(args.out) / args.exp / f"{args.block}{suffix0}_step{args.step:06d}_W{args.W}_state.npz")
state_path.parent.mkdir(parents=True, exist_ok=True)

stop_reason, iters_done, hist_lam, hist_res = "eigsh", None, [], []

if args.solver == "power":
    srng = np.random.default_rng(args.seed + 1)
    v = srng.standard_normal(n)
    it = it0 = 0
    elapsed0 = 0.0

    if args.resume and state_path.exists():
        st = np.load(state_path)
        if st["v"].shape[0] != n or not np.isclose(float(st["lam_max"]), lam):
            print(f"[resume] {state_path} does not match this run (n or lam_max differ); "
                  f"starting fresh", flush=True)
        else:
            v = st["v"]
            it = it0 = int(st["iters"])
            elapsed0 = float(st["elapsed"])
            hist_lam, hist_res = st["lam"].tolist(), st["res"].tolist()
            print(f"[resume] {state_path}: {it0} iterations done, {elapsed0 / 3600:.2f} h elapsed, "
                  f"last mu estimate {c - hist_lam[-1]:.6e}", flush=True)
    else:
        print(f"[resume] starting fresh; state will be written to {state_path}", flush=True)

    v = Pc(v)
    v /= np.linalg.norm(v)

    def save_state(k):
        np.savez(state_path, v=v, iters=k, elapsed=elapsed0 + time.time() - t0,
                 lam=np.array(hist_lam), res=np.array(hist_res), c=c, lam_max=lam)

    stop_reason = "iteration budget"
    for it in range(it0 + 1, args.iters + 1):
        w = Bop(v)
        lam_B = float(v @ w)                                       # Rayleigh quotient on B
        mu_est = c - lam_B                                         # = v' G v
        rn = float(np.linalg.norm(w - lam_B * v))                  # = ||G v - (v'Gv) v||
        resid = rn / abs(mu_est) if mu_est != 0 else np.inf        # relative to mu, not to c
        hist_lam.append(lam_B)
        hist_res.append(resid)
        hrs = (elapsed0 + time.time() - t0) / 3600
        print(f"   iter {it:6d}  mu_est={mu_est:.6e}  resid/mu={resid:.3e}  "
              f"resid={rn:.3e}  {hrs:.2f} h", flush=True)

        nw = np.linalg.norm(w)
        if nw == 0:
            raise RuntimeError("Bop returned zero: the vector is in the null space")
        v = w / nw

        if it % args.ckpt_every == 0:
            save_state(it)
        if resid < args.tol_power and it >= args.min_iters:
            stop_reason = "converged"
            break
        if args.max_hours and hrs > args.max_hours:
            stop_reason = "wall-clock limit"
            break

    save_state(it)
    iters_done = int(it)
    print(f"[solver] power iteration stopped: {stop_reason}; {it} iterations, "
          f"{count['products']} products, state in {state_path}", flush=True)
    g = np.array([c - hist_lam[-1]])
    vecs = v.reshape(-1, 1)
else:
    B = LinearOperator((n, n), matvec=Bop, dtype=np.float64)
    vals, vecs = eigsh(B, k=args.k, which="LA", tol=1e-6)           # Lanczos, not checkpointable
    order = np.argsort(c - vals)
    g = (c - vals)[order]
    vecs = vecs[:, order]
    print(f"[solver] Lanczos (eigsh), k = {args.k}, tol = 1e-6", flush=True)

print(f"\n[7d] {count['products']} products in {time.time() - t0:.0f} s")
print("[7d] smallest eigenvalues of G on the complement:")
for m in g:
    print(f"      {m:.6e}   (relative to lam: {m / lam:.3e})")

# 5b. is the result converged? one extra G product, and the better-conditioned number
vb = Pc(vecs[:, 0])
vb /= np.linalg.norm(vb)
Gv = G(vb)
ray = float(vb @ Gv)
res_chk = float(np.linalg.norm(Gv - ray * vb))
print(f"\n[check] from the solver (c - lam_B)      : {g[0]:.6e}")
print(f"[check] Rayleigh quotient v'Gv           : {ray:.6e}")
print(f"[check] ||Gv||_2                         : {np.linalg.norm(Gv):.6e}")
print(f"[check] residual ||Gv - (v'Gv)v||        : {res_chk:.6e}")
print(f"[check] an eigenvalue lies in [{ray - res_chk:.6e}, {ray + res_chk:.6e}]")
print(f"[check] solver accuracy ~ tol * ||B||    : "
      f"{(args.tol_power if args.solver == 'power' else 1e-6) * c:.3e}")
print(f"[check] rigorous: lambda_min(G) <= v'Gv = {ray:.6e}  (holds for any unit v)")
if res_chk > abs(ray):
    print("[check] residual exceeds the value: NOT converged. Report as an upper bound only.")
if ray > 0.5 * lam:
    print("[check] *** v'Gv is near lam_max, not near zero: the shift failed. "
          "Check --lam_max matches this --block / --step / --W.")
g = g.copy()
g[0] = min(g[0], ray)            # both are valid upper bounds; keep the better-conditioned one

# 6. full rank, and mu
thr = args.zero_tol * lam
n_zero = int(np.sum(g < thr))
full_rank = (nullity == 0) and (g[0] >= thr)
if full_rank:
    mu = float(g[0])
    mu_def = "smallest eigenvalue (G is full rank)"
else:
    nz = g[g >= thr]
    mu = float(nz[0]) if len(nz) else None
    mu_def = "smallest nonzero eigenvalue (G is not full rank)"

print(f"\n[rank] exact nullity = {nullity:,}")
print(f"[rank] zero threshold = {thr:.3e}; computed eigenvalues below it: {n_zero} of {len(g)}")
print(f"[rank] full rank: {full_rank}")
if mu is None:
    if args.solver == "power":
        print("[mu] the estimate is below the zero threshold: this run has not resolved mu.")
    else:
        print("[mu] no nonzero eigenvalue among the k computed: rerun with a larger --k")
else:
    print(f"[mu] {mu_def} = {mu:.6e}  (relative {mu / lam:.3e}); lam / mu = {lam / mu:.3e}")
print(f"[mu] upper bound from this run = {ray:.6e}; kappa >= {lam / ray:.3e}")

# 7. save
out = Path(args.out) / args.exp
out.mkdir(parents=True, exist_ok=True)
stamp = time.strftime("%Y%m%d-%H%M%S")
suffix = f"_L{args.layer}" if args.block == "attn" else ""
tag = f"{args.block}{suffix}_step{args.step:06d}_W{args.W}_{args.solver}_{stamp}"
results = {"config": vars(args) | {"n": n}, "tensors": {k: list(shapes[k]) for k in names},
           "exact_nullity": nullity, "noise_floor": floor, "lam_max": lam, "shift_c": c,
           "smallest_eigs": g.tolist(), "relative": (g / lam).tolist(),
           "zero_threshold": thr, "full_rank": full_rank, "mu": mu, "mu_definition": mu_def,
           "products": count["products"],
           "solver": args.solver, "stop_reason": stop_reason, "iterations": iters_done,
           "rayleigh_on_G": ray, "residual_on_G": res_chk,
           "interval": [ray - res_chk, ray + res_chk],
           "kappa_lower_bound": lam / ray,
           "seconds": time.time() - t0,
           "history": {"lam_B": hist_lam, "rel_resid": hist_res} if args.solver == "power" else None}
(out / f"{tag}.json").write_text(json.dumps(results, indent=2, default=float))
print(f"saved {out / (tag + '.json')}")
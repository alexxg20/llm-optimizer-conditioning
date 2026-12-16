"""Two-sided bounds on L_inf of one matrix of the last block: L_inf = max of x^T G x over x in [-1, 1]^n, G the
Gauss-Newton matrix of the mean loss in that matrix (the G of gd_l2/L/run_power.py and muon_op/opnorm_bounds.py:
same windows, cached inputs of the last block, products through it, the final norm and lm_head, float32).

Lower bounds: sign ascent from random sign vectors (as linf_smooth.py) and from each certificate's rounded Ritz vector.
Upper bounds: for any d > 0, L_inf <= (sum d) lambda_max(D^-1/2 G D^-1/2), with lambda_max from k Lanczos steps and
the Kuczynski-Wozniakowski bound (probability >= 1 - delta), as in linf_bounds.py. lm_head's structural d rests on its
per-token softmax and has no analogue inside the network; here d comes from one pass with targets sampled from the
model, which for each window and sample gives the gradient g = sum_t delta_t x_t^T of the summed cross-entropy and
the matrix's inputs x_t and output gradients delta_t:
  diagonal  d = mean of g (.) g / S, an unbiased estimate of diag(G) (tests/test_numerics.py)
  kron      d = d_B (x) d_A with diag(d_A) >= A = mean x x^T and diag(d_B) >= B = mean delta delta^T
            (jacobi_dominating): the diagonal certificate of the K-FAC model B (x) A
  xstar     d = |G x*|, x* the best sign vector from the restarts
The bound holds for every d > 0, so the sampling noise and the K-FAC model's error only loosen it.

  --mode small  4 windows x 1024 tokens: the block of G on 2 rows x 10 columns of the matrix (the largest sampled
                diagonal) from 20 float64 products. What it tests: G is PSD and symmetric there, the hooks see
                autograd's gradient, diag(d_A) >= A and diag(d_B) >= B, and the sampled diagonal matches the exact
                one within a factor 1.5 (scale errors). Bounds >= the brute-force maximum and Lanczos = eigh hold for
                any d and any 20 x 20 block, so they only check the code that applies the certificates
  --mode full   the whole matrix

  python -m sign_linf.linf_block --ckpt $W8/model_step001530.safetensors --step 1530 --shard $VAL10 \
      --param attn.c_q.weight --mode full
"""
import argparse, json, platform, re, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.func import functional_call

from common.gpt_model import CastedLinear, norm
from common.load import load_model
from common.power_method import exact_max, jacobi_dominating, kw_eps, lanczos_top, sign_ascent, sign_power
from common.prox_hvp import block_mask, cache_last_block, make_matvec_last_block

p = argparse.ArgumentParser()
p.add_argument("--ckpt", required=True)
p.add_argument("--step", type=int, required=True)
p.add_argument("--shard", required=True)
p.add_argument("--param", default="attn.c_q.weight", help="matrix of the last block, relative to it")
p.add_argument("--mode", required=True, choices=["small", "full"])
p.add_argument("--restarts", type=int, default=10, help="random starts of sign ascent")
p.add_argument("--iters", type=int, default=100, help="maximum sign-ascent steps from a random start")
p.add_argument("--round_iters", type=int, default=60, help="maximum sign-ascent steps from a rounded Ritz vector")
p.add_argument("--certs", default="diagonal,kron", help="comma-separated: diagonal, kron, xstar")
p.add_argument("--lanczos", type=int, default=80, help="Lanczos steps per certificate (one product each)")
p.add_argument("--delta", type=float, default=1e-3, help="failure probability of each Lanczos upper bound")
p.add_argument("--samples", type=int, default=None, help="sampled targets per window (default: small 64, full 16)")
p.add_argument("--S", type=int, default=None, help="tokens per window (default: small 1024, full 4096)")
p.add_argument("--W", type=int, default=None, help="windows (default: small 4, full 128)")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out", default="sign_linf/results/linf_block")
args = p.parse_args()
args.S = args.S or (1024 if args.mode == "small" else 4096)
args.W = args.W or (4 if args.mode == "small" else 128)
args.samples = args.samples or (64 if args.mode == "small" else 16)
CERTS = args.certs.split(",")
assert set(CERTS) <= {"diagonal", "kron", "xstar"}, f"unknown certificate in --certs {args.certs}"

t0 = time.time()
log = lambda msg: print(f"[{time.time() - t0:6.0f} s] {msg}", flush=True)
rng = np.random.default_rng(args.seed)
torch.manual_seed(args.seed)
torch.backends.cuda.matmul.allow_tf32 = False
torch.set_float32_matmul_precision("highest")


def load_shard(path):
    header = np.fromfile(path, dtype=np.int32, count=256)
    assert header[0] == 20240520 and header[1] == 1, "not a valid shard"
    return np.fromfile(path, dtype=np.uint16, count=int(header[2]), offset=256 * 4)


def floored(d):
    return np.maximum(d, 1e-3 * d.mean())


# ------------------------------------------------ setup (same windows as run_power.py)
attn_blocksize = int(64 * ((args.step / 1530 * (1792 - 64) + 64) // 64))
tokens = load_shard(args.shard)
starts = np.linspace(0, len(tokens) - args.S - 1, args.W).astype(int)
windows = [torch.from_numpy(tokens[s : s + args.S].astype(np.int64)).cuda() for s in starts]
model = load_model(args.ckpt, bf16_embeddings=True)
model.requires_grad_(False)
layer = len(model.transformer.h) - 1
blk, head = model.transformer.h[layer], model.lm_head
mod = blk.get_submodule(args.param.rsplit(".", 1)[0]) if "." in args.param else blk
assert isinstance(mod, CastedLinear) and args.param.endswith(".weight"), f"{args.param} is not a linear layer's weight"
W0 = dict(blk.named_parameters())[args.param].detach()
m, k_in = W0.shape
n = W0.numel()
cache = cache_last_block(model, windows, attn_blocksize)
tag = re.sub(r"[^A-Za-z0-9]+", "-", args.param.replace(".weight", "")).strip("-")
outdir = Path(args.out) / f"step{args.step:06d}_L{layer}_{tag}"
outdir.mkdir(parents=True, exist_ok=True)
env = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "cuda": torch.version.cuda,
       "host": platform.node()}
log(f"layer {layer} {args.param} ({m} x {k_in}), n = {n:,}; {args.W} windows x {args.S} tokens cached; {env['gpu']}")
res = {"config": vars(args) | {"n": n, "shape": [m, k_in], "layer": layer}, "env": env}
eps = kw_eps(n, args.lanczos, args.delta) if args.mode == "full" else None


# ------------------------------------------------ 1. sampled-target pass: diag(G) estimate, K-FAC factors
def logits_of(p_, i):
    """Soft-capped logits (S x V) of window i with the last block's parameters p_ (as make_matvec_last_block)."""
    x, vi, x0 = (t.cuda() for t in cache[i])
    mask = block_mask(windows[i], attn_blocksize)
    return (30 * torch.tanh(head(norm(functional_call(blk, p_, (x, vi, x0, mask)))) / 30))[0]


ts = time.time()
pw = {args.param: W0.clone().requires_grad_(True)}
gsq = torch.zeros(m, k_in, dtype=torch.float64, device="cuda")
A = torch.zeros(k_in, k_in, dtype=torch.float64, device="cuda")
B = torch.zeros(m, m, dtype=torch.float64, device="cuda")
grad_vs_hooks = 0.0
for i in range(len(windows)):
    for s in range(args.samples):
        io = {}

        def fwd_hook(module, inp, out):
            io["x"] = inp[0].detach()[0].double()
            out.register_hook(lambda g_: io.__setitem__("delta", g_.detach()[0].double()))

        h_ = mod.register_forward_hook(fwd_hook)
        try:
            with torch.enable_grad():
                z = logits_of(pw, i).float()
                yhat = torch.multinomial(torch.softmax(z.detach(), dim=-1), 1).squeeze(1)
                F.cross_entropy(z, yhat, reduction="sum").backward()
                del z
        finally:
            h_.remove()
        g = pw[args.param].grad.double()
        pw[args.param].grad = None
        gsq += g * g
        if s == 0:                                       # x does not depend on the sampled targets
            A += io["x"].T @ io["x"]
        B += io["delta"].T @ io["delta"]
        if i == 0 and s == 0:                            # the hooks see the same gradient as autograd
            grad_vs_hooks = float((io["delta"].T @ io["x"] - g).norm() / g.norm())
# the gradient of the mean loss G belongs to (as muon_op.opnorm_bounds), for the one-step guarantees ||g||_1^2 / 2 L_inf
targets = [torch.from_numpy(tokens[s + 1 : s + args.S + 1].astype(np.int64)).cuda() for s in starts]
loss = 0.0
for i in range(len(windows)):
    with torch.enable_grad():
        li = F.cross_entropy(logits_of(pw, i).float(), targets[i]) / len(windows)
        li.backward()
    loss += li.item()
g = pw[args.param].grad.double()
res["gradient"] = {"loss": loss, "l1": float(g.abs().sum()), "l2": float(g.norm()), "linf": float(g.abs().max())}
k_samp = len(windows) * args.samples
d_diag = (gsq / (k_samp * args.S)).cpu().numpy().ravel()
A, B = (A / (len(windows) * args.S)).cpu().numpy(), (B / (k_samp * args.S)).cpu().numpy()
dA, dB = jacobi_dominating(A), jacobi_dominating(B)
d_kron = np.outer(dB, dA).ravel()
dom = {"A": float(np.linalg.eigvalsh(np.diag(dA) - A)[0] / np.abs(A).max()),
       "B": float(np.linalg.eigvalsh(np.diag(dB) - B)[0] / np.abs(B).max())}
del gsq, pw, g
torch.cuda.empty_cache()
peak_sampled = torch.cuda.max_memory_allocated() / 2**30
torch.cuda.reset_peak_memory_stats()
res["sampled"] = {"samples_per_window": args.samples, "trace_G_estimate": float(d_diag.sum()),
                  "grad_vs_hooks": grad_vs_hooks, "kron_sum_d": float(d_kron.sum()),
                  "factor_dominance_min_eig": dom, "seconds": time.time() - ts, "peak_gpu_gib": peak_sampled}
log(f"1. sampled pass ({args.samples} per window, {time.time() - ts:.0f} s): tr G ~ {d_diag.sum():.6e}; "
    f"kron sum d = {d_kron.sum():.6e}; gradient vs hooks {grad_vs_hooks:.1e}; "
    f"diag(d) - factor min eig A {dom['A']:.1e}, B {dom['B']:.1e}")
gr = res["gradient"]
log(f"   gradient: loss {gr['loss']:.6f}; |g|_1 {gr['l1']:.6e}, |g|_2 {gr['l2']:.6e}, |g|_inf {gr['linf']:.6e}; "
    f"phi = |g|_1^2 / (n |g|_2^2) = {gr['l1'] ** 2 / (n * gr['l2'] ** 2):.4e}")

# ------------------------------------------------ small mode: 2 rows x 10 columns, exact block, brute force
if args.mode == "small":
    R = np.argsort(d_diag.reshape(m, k_in).sum(1))[-2:]
    C = np.argsort(d_diag.reshape(m, k_in).sum(0))[-10:]
    idx = (R[:, None] * k_in + C[None, :]).ravel()
    mv64, _ = make_matvec_last_block(model, [args.param], windows, cache, attn_blocksize, dtype=torch.float64)
    ts = time.time()
    Gs = np.zeros((20, 20))
    e = np.zeros(n)
    for c, j in enumerate(idx):
        e[j] = 1.0
        Gs[:, c] = mv64(e)[idx]
        e[j] = 0.0
    asym = float(np.abs(Gs - Gs.T).max() / np.abs(Gs).max())
    Gs = 0.5 * (Gs + Gs.T)
    scale = np.abs(Gs).max()
    log(f"small: rows {R.tolist()}, columns {C.tolist()}; block from 20 float64 products ({time.time() - ts:.0f} s)")
    exact, _ = exact_max(Gs)
    heur, xh, _ = sign_power(lambda x: Gs @ x, 20, 10, 50, rng)
    diag_ratio = float(d_diag[idx].sum() / np.trace(Gs))
    log(f"small: exact max {exact:.6e}, sign power {heur:.6e}; sampled / exact diagonal (sum over the block) "
        f"{diag_ratio:.3f}, largest entry ratio {np.max(d_diag[idx] / np.diag(Gs)):.3f}")
    checks = {"exact": exact, "sign_power": heur, "asymmetry": asym, "diag_ratio": diag_ratio,
              "psd_min_eig": float(np.linalg.eigvalsh(Gs)[0] / scale)}
    for name, dv in [("diagonal", d_diag[idx]), ("kron", d_kron[idx]), ("xstar", np.abs(Gs @ xh))]:
        dv = floored(dv)
        Ms = Gs / np.sqrt(np.outer(dv, dv))
        lam = float(np.linalg.eigvalsh(Ms)[-1])
        th, _, y = lanczos_top(lambda v: Ms @ v, 20, 20, rng, basis=np.zeros((20, 20)), log=log)
        val, _, _ = sign_ascent(lambda x: Gs @ x, np.where(y / np.sqrt(dv) >= 0, 1.0, -1.0), 50)
        checks[name] = {"sum_d": float(dv.sum()), "bound": float(dv.sum() * lam),
                        "lanczos_vs_eigh": abs(th - lam) / lam, "rounding": val}
        log(f"   {name:9s}: bound {dv.sum() * lam:.6e} (sum d {dv.sum():.4e}, lambda {lam:.4f}); "
            f"Lanczos vs eigh {abs(th - lam) / lam:.1e}; rounding + ascent {val:.6e}")
    ok = (checks["psd_min_eig"] > -1e-10 and asym < 1e-8 and heur <= exact * (1 + 1e-12)
          and grad_vs_hooks < 1e-4 and min(dom.values()) > -1e-10 and 2 / 3 < diag_ratio < 1.5
          and all(checks[c]["bound"] >= exact * (1 - 1e-12) and checks[c]["rounding"] <= exact * (1 + 1e-12)
                  and checks[c]["lanczos_vs_eigh"] < 1e-8 for c in ("diagonal", "kron", "xstar")))
    log(f"small: PSD {checks['psd_min_eig']:.1e}, asymmetry {asym:.1e}, gradient vs hooks {grad_vs_hooks:.1e}, "
        f"sampled diagonal ratio {diag_ratio:.3f}; all checks {'passed' if ok else 'FAILED'}")
    res["small"] = checks | {"rows": R.tolist(), "columns": C.tolist(), "passed": bool(ok)}
    (outdir / "linf_block_small.json").write_text(json.dumps(res, indent=2))
    log(f"saved {outdir / 'linf_block_small.json'}")
    raise SystemExit(0 if ok else 1)

# ------------------------------------------------ full mode
mv_raw, _ = make_matvec_last_block(model, [args.param], windows, cache, attn_blocksize)
nprod = {"k": 0}


def G(x):
    t = time.time()
    y = mv_raw(np.asarray(x, dtype=np.float32))
    nprod["k"] += 1
    if nprod["k"] == 1:
        log(f"   first product: {time.time() - t:.1f} s; peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
    return y.astype(np.float64)


def save(phase):
    """Results so far (phase says how far the run got), so a job killed later keeps them."""
    res.update(phase=phase, products=nprod["k"], minutes=(time.time() - t0) / 60)
    np.save(outdir / "best_signs.npy", best_x.astype(np.int8))
    (outdir / "linf_block.json").write_text(json.dumps(res, indent=2))


# 2. lower bound: sign ascent from random sign vectors (the draws of sign_power)
log(f"2. sign ascent: {args.restarts} random starts, at most {args.iters} steps each")
restarts, best_val, best_x = [], -np.inf, None
for r in range(args.restarts):
    val, x, steps = sign_ascent(G, rng.choice(np.array([-1.0, 1.0]), size=n), args.iters)
    restarts.append({"value": val, "steps": steps, "converged": steps < args.iters})
    log(f"   restart {r + 1}/{args.restarts}: value {val:.6e}, steps {steps}")
    if val > best_val:
        best_val, best_x = val, x.copy()
gx = G(best_x)
lower = {"value": float(best_x @ gx), "source": "sign ascent from a random start"}
res |= {"restarts": restarts, "xstar_value": lower["value"], "lower_bound": lower}
log(f"   best x*^T G x* = {lower['value']:.6e}; x*_i (G x*)_i >= 0 on {np.mean(best_x * gx >= 0):.4%} of coordinates")
save("restarts")

# 3. upper bounds
res["lanczos"] = {"steps": args.lanczos, "delta": args.delta, "eps": eps}
log(f"3. Lanczos upper bounds: {args.lanczos} steps, lambda_max <= theta / (1 - {eps:.4f}) with probability >= "
    f"{1 - args.delta}")
basis = np.zeros((args.lanczos, n), dtype=np.float32)
dvecs = {"diagonal": d_diag, "kron": d_kron, "xstar": np.abs(gx)}
certs = []
for name in CERTS:
    dv = floored(dvecs[name])
    s_inv = 1 / np.sqrt(dv)
    t = time.time()
    log(f"   certificate {name}: sum d = {dv.sum():.6e}")
    th, track, y = lanczos_top(lambda v: s_inv * G(s_inv * v), n, args.lanczos, rng, basis=basis, log=log)
    bound = float(dv.sum() * th / (1 - eps))
    rec = {"name": name, "sum_d": float(dv.sum()), "theta": th, "bound": bound, "track": track,
           "minutes": (time.time() - t) / 60}
    log(f"   {name}: theta = {th:.6e}, L_inf <= {bound:.6e}")
    val, x, steps = sign_ascent(G, np.where(s_inv * y >= 0, 1.0, -1.0), args.round_iters)
    rec["rounding"] = {"value": val, "steps": steps, "converged": steps < args.round_iters}
    log(f"   rounding of the {name} Ritz vector + sign ascent: {val:.6e} after {steps} steps")
    if val > lower["value"]:
        lower.update(value=val, source=f"rounding of the {name} certificate")
        best_x = x
    certs.append(rec)
    res |= {"certificates": certs, "upper_bound": min(c["bound"] for c in certs)}
    save(f"certificate {name}")

upper = res["upper_bound"]
res["upper_bound_probability"] = 1 - len(certs) * args.delta              # union bound over the certificates
log(f"L_inf in [{lower['value']:.6e}, {upper:.6e}] (ratio {upper / lower['value']:.2f}; upper bound with "
    f"probability >= {res['upper_bound_probability']:.4f}); {nprod['k']} products")
save("complete")
log(f"saved {outdir / 'linf_block.json'}")

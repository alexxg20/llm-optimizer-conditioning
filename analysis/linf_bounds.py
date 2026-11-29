"""Two-sided bounds on the L_inf smoothness of lm_head: L_inf = max of x^T G x over x in [-1, 1]^n.

Upper bounds (diagonal certificates, the dual of the SDP relaxation; the best d is within pi/2 of L_inf):
for any d > 0, L_inf <= (sum d) lambda_max(D^-1/2 G D^-1/2), D = diag(d).
  structural  d_kl = mean_t p_tk D_tk^2 |h_tl| |h_t|_1. G <= (1/N) sum_t J_t^T diag(p_t) J_t and
              h h^T <= |h|_1 diag|h| (Cauchy-Schwarz), so diag(d) >= G: L_inf <= sum d with no eigensolver,
              and lambda_max <= 1 can only tighten it
  diagonal    d = diag(G)
  xstar       d = |G x*|, x* the best known sign vector (sum d = x*^T G x* at a sign-ascent fixed point)
Each d is floored at 1e-3 mean(d) (any d > 0 is valid; the floor adds at most 0.1% to sum d and keeps the
scaled operator well conditioned in float32). lambda_max comes from k Lanczos steps from a random start:
lambda_max <= theta_k / (1 - eps) except with probability <= 1.648 sqrt(n) exp(-sqrt(eps) (2k - 1))
(Kuczynski & Wozniakowski 1992); eps is set from --delta.
Lower bounds: sign ascent from x* and from sign(D^-1/2 y), y the top Ritz vector of each certificate.
--updates m: m multiplicative steps of d toward the best certificate after the first one (optional).

  --mode small  the certificates on G restricted to 2 rows x 10 hidden dimensions (exact, from the hidden
                states) against brute force over all 2^20 sign vectors; no Gauss-Newton products
  --mode full   the whole block

  python linf_bounds.py --ckpt $W8/model_step000918.safetensors --step 918 --shard $VAL10 --mode full \
      --signs results/linf/signs_lm_head_20261124-231159.npy
"""
import argparse, json, math, time
from pathlib import Path

import numpy as np
import torch
from scipy.linalg import eigh_tridiagonal

from load import load_model
from power_method import exact_max, sign_ascent, sign_power
from prox_hvp import cache_hidden, make_matvec_lmhead

p = argparse.ArgumentParser()
p.add_argument("--ckpt", required=True)
p.add_argument("--step", type=int, required=True)
p.add_argument("--shard", required=True)
p.add_argument("--mode", required=True, choices=["small", "full"])
p.add_argument("--signs", default=None, help="best known sign vector (.npy from linf_smooth.py), for --mode full")
p.add_argument("--certs", default="structural,diagonal,xstar")
p.add_argument("--lanczos", type=int, default=80, help="Lanczos steps per certificate (one product each)")
p.add_argument("--delta", type=float, default=1e-3, help="failure probability of each Lanczos upper bound")
p.add_argument("--iters", type=int, default=60, help="maximum sign-ascent steps from each rounding")
p.add_argument("--updates", type=int, default=0, help="multiplicative updates of the best d (Lanczos run each)")
p.add_argument("--S", type=int, default=4096)
p.add_argument("--W", type=int, default=128)
p.add_argument("--chunk", type=int, default=1024, help="tokens per chunk in the diagonal pass")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out", default="results/linf_bounds")
args = p.parse_args()
assert args.mode == "small" or args.signs, "--mode full needs --signs (linf_smooth.py --mode full)"

t0 = time.time()
log = lambda msg: print(f"[{time.time() - t0:6.0f} s] {msg}", flush=True)
rng = np.random.default_rng(args.seed)


def load_shard(path):
    header = np.fromfile(path, dtype=np.int32, count=256)
    assert header[0] == 20240520 and header[1] == 1, "not a valid shard"
    return np.fromfile(path, dtype=np.uint16, count=int(header[2]), offset=256 * 4)


def kw_eps(n, k, delta):
    """eps with 1.648 sqrt(n) exp(-sqrt(eps) (2k - 1)) = delta."""
    eps = (math.log(1.648 * math.sqrt(n) / delta) / (2 * k - 1)) ** 2
    assert eps < 1, "too few Lanczos steps for this delta"
    return eps


def lanczos_top(matvec, n, k, rng, basis=None):
    """Largest Ritz value after k Lanczos steps from a random unit vector, without reorthogonalization
    (the largest Ritz value stays accurate). With basis (k x n, e.g. a memmap) also the top Ritz vector."""
    q = rng.standard_normal(n)
    q /= np.linalg.norm(q)
    q_prev, beta = np.zeros(n), 0.0
    al, be, track = [], [], []
    for j in range(k):
        if basis is not None:
            basis[j] = q
        w = matvec(q)
        a = float(q @ w)
        w -= a * q + beta * q_prev
        beta = float(np.linalg.norm(w))
        al.append(a)
        be.append(beta)
        q_prev, q = q, w / beta
        if (j + 1) % 10 == 0 or j + 1 == k:
            th = eigh_tridiagonal(np.array(al), np.array(be[:-1]), eigvals_only=True,
                                  select="i", select_range=(j, j))[0]
            track.append({"k": j + 1, "theta": float(th)})
            log(f"   Lanczos {j + 1:3d}: theta = {th:.6e}")
    th, s = eigh_tridiagonal(np.array(al), np.array(be[:-1]), select="i", select_range=(k - 1, k - 1))
    y = None
    if basis is not None:
        y = np.zeros(n)
        for j in range(k):
            y += s[j, 0] * basis[j]
    return float(th[0]), track, y


def floored(d):
    return np.maximum(d, 1e-3 * d.mean())


# ------------------------------------------------ setup (same windows as run_power.py)
attn_blocksize = int(64 * ((args.step / 1530 * (1792 - 64) + 64) // 64))
tokens = load_shard(args.shard)
starts = np.linspace(0, len(tokens) - args.S - 1, args.W).astype(int)
windows = [torch.from_numpy(tokens[s : s + args.S].astype(np.int64)).cuda() for s in starts]
model = load_model(args.ckpt, bf16_embeddings=True)
model.requires_grad_(False)
Wt = model.lm_head.weight.detach().float()
V, d = Wt.shape
n = V * d
hs = cache_hidden(model, windows, attn_blocksize)
del model, windows
torch.cuda.empty_cache()
torch.backends.cuda.matmul.allow_tf32 = False
N = len(hs) * args.S
log(f"lm_head: n = {n:,}; {len(hs)} windows x {args.S} tokens cached")

# ------------------------------------------------ 1. diagonal pass: structural d, diag(G)
d_st = torch.zeros(V, d, dtype=torch.float64, device="cuda")
d_dg = torch.zeros(V, d, dtype=torch.float64, device="cuda")
habs = torch.zeros(d, dtype=torch.float64, device="cuda")
l1_l2 = []                                                     # |h_t|_1 / |h_t|_2 per token
with torch.no_grad():
    for h_cpu in hs:
        for c0 in range(0, args.S, args.chunk):
            H = h_cpu[c0 : c0 + args.chunk].cuda()
            T = torch.tanh(H @ Wt.T / 30)
            P = torch.softmax(30 * T, dim=1)
            PD2 = P * (1 - T * T) ** 2
            A = H.abs()
            d_st += PD2.T.double() @ (A * A.sum(1, keepdim=True)).double()
            d_dg += (PD2 * (1 - P)).T.double() @ (H * H).double()
            habs += A.sum(0).double()
            l1_l2.append((A.sum(1) / H.norm(dim=1)).cpu())
            del T, P, PD2, A
d_st, d_dg, habs = (d_st / N).cpu().numpy().ravel(), (d_dg / N).cpu().numpy().ravel(), (habs / N).cpu().numpy()
torch.cuda.empty_cache()
U1 = float(d_st.sum())
l1_l2 = torch.cat(l1_l2).double()
hid = {"median": float(l1_l2.median()), "mean_square": float((l1_l2 ** 2).mean()),
       "gaussian": math.sqrt(2 / math.pi) * math.sqrt(d)}
log(f"1. structural bound L_inf <= sum d = {U1:.6e} (rigorous); tr G = {d_dg.sum():.6e}; |h|_1/|h|_2 per token: "
    f"median {hid['median']:.2f}, mean square {hid['mean_square']:.1f} (Gaussian vector: {hid['gaussian']:.1f})")
res = {"config": vars(args) | {"n": n, "N": N}, "structural_bound": U1, "trace_G": float(d_dg.sum()),
       "hidden_l1_over_l2": hid}
outdir = Path(args.out) / f"step{args.step:06d}"
outdir.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------ small mode: 2 rows x 10 dims, exact block, brute force
if args.mode == "small":
    K = np.argsort(d_st.reshape(V, d).sum(1))[-2:]                 # the two sharpest rows
    L = np.argsort(habs)[-10:]                                     # the dimensions with the largest |h|
    idx = (K[:, None] * d + L[None, :]).ravel()
    Kt, Lt = torch.from_numpy(K).cuda(), torch.from_numpy(L).cuda()
    Gs = torch.zeros(20, 20, dtype=torch.float64, device="cuda")
    with torch.no_grad():
        for h_cpu in hs:
            for c0 in range(0, args.S, args.chunk):
                H = h_cpu[c0 : c0 + args.chunk].cuda()
                T = torch.tanh(H @ Wt.T / 30)
                P = torch.softmax(30 * T, dim=1)[:, Kt].double()
                Dk = (1 - T[:, Kt] ** 2).double()
                J = torch.zeros(H.shape[0], 2, 20, dtype=torch.float64, device="cuda")
                for r in range(2):
                    J[:, r, r * 10 : (r + 1) * 10] = Dk[:, r : r + 1] * H[:, Lt].double()
                M = torch.diag_embed(P) - P[:, :, None] * P[:, None, :]
                Gs += torch.einsum("cri,crs,csj->ij", J, M, J)
                del T
    Gs = (Gs / N).cpu().numpy()
    Gs = 0.5 * (Gs + Gs.T)
    scale = np.abs(Gs).max()
    exact, _ = exact_max(Gs)
    heur, xh, _ = sign_power(lambda x: Gs @ x, 20, 10, 50, rng)
    log(f"small: rows {K.tolist()}, dims {L.tolist()}; exact max {exact:.6e}, sign power {heur:.6e}")
    checks = {"exact": exact, "sign_power": heur,
              "psd_min_eig": float(np.linalg.eigvalsh(Gs)[0] / scale),
              "diag_matches_full_pass": float(np.abs(np.diag(Gs) - d_dg[idx]).max() / np.diag(Gs).max()),
              "structural_dominance_min_eig": float(np.linalg.eigvalsh(np.diag(d_st[idx]) - Gs)[0] / scale)}
    for name, dv in [("structural", d_st[idx]), ("diagonal", np.diag(Gs).copy()), ("xstar", np.abs(Gs @ xh))]:
        dv = floored(dv)
        A = Gs / np.sqrt(np.outer(dv, dv))
        lam = float(np.linalg.eigvalsh(A)[-1])
        th, _, y = lanczos_top(lambda v: A @ v, 20, 20, rng, basis=np.zeros((20, 20)))
        val, _, _ = sign_ascent(lambda x: Gs @ x, np.where(y / np.sqrt(dv) >= 0, 1.0, -1.0), 50)
        checks[name] = {"sum_d": float(dv.sum()), "bound": float(dv.sum() * lam),
                        "lanczos_vs_eigh": abs(th - lam) / lam, "rounding": val}
        log(f"   {name:10s}: bound {dv.sum() * lam:.6e} (sum d {dv.sum():.4e}, lambda {lam:.4f}); "
            f"Lanczos vs eigh {abs(th - lam) / lam:.1e}; rounding + ascent {val:.6e}")
    ok = (checks["psd_min_eig"] > -1e-10 and checks["structural_dominance_min_eig"] > -1e-10
          and checks["diag_matches_full_pass"] < 1e-6 and heur <= exact * (1 + 1e-12)
          and all(checks[c]["bound"] >= exact * (1 - 1e-12) and checks[c]["rounding"] <= exact * (1 + 1e-12)
                  and checks[c]["lanczos_vs_eigh"] < 1e-8 for c in ("structural", "diagonal", "xstar")))
    log(f"small: PSD {checks['psd_min_eig']:.1e}, diag(d) - G min eig {checks['structural_dominance_min_eig']:.1e}, "
        f"diag vs full pass {checks['diag_matches_full_pass']:.1e}; all checks {'passed' if ok else 'FAILED'}")
    res["small"] = checks | {"rows": K.tolist(), "dims": L.tolist(), "passed": bool(ok)}
    (outdir / "linf_bounds_small.json").write_text(json.dumps(res, indent=2))
    log(f"saved {outdir / 'linf_bounds_small.json'}")
    raise SystemExit(0 if ok else 1)

# ------------------------------------------------ full mode
mv_raw, _ = make_matvec_lmhead(Wt, hs)
nprod = {"k": 0}


def G(x):
    nprod["k"] += 1
    return mv_raw(np.asarray(x, dtype=np.float32)).astype(np.float64)


xs = np.load(args.signs).astype(np.float64)
gx = G(xs)
lower = {"value": float(xs @ gx), "source": "x* (linf_smooth.py)"}
best_x = xs
res["xstar_value"] = lower["value"]
log(f"x*^T G x* = {lower['value']:.6e}; x*_i (G x*)_i >= 0 on {np.mean(xs * gx >= 0):.4%} of coordinates")

eps = kw_eps(n, args.lanczos, args.delta)
res["lanczos"] = {"steps": args.lanczos, "delta": args.delta, "eps": eps}
log(f"Lanczos upper bounds: {args.lanczos} steps, lambda_max <= theta / (1 - {eps:.4f}) with probability >= {1 - args.delta}")
basis = np.lib.format.open_memmap(outdir / "lanczos_basis.tmp.npy", mode="w+", dtype=np.float32,
                                  shape=(args.lanczos, n))
dvecs = {"structural": d_st, "diagonal": d_dg, "xstar": np.abs(gx)}
certs = []


def certify(name, dv):
    global best_x
    dv = floored(dv)
    s_inv = 1 / np.sqrt(dv)
    t = time.time()
    log(f"2. certificate {name}: sum d = {dv.sum():.6e}")
    th, track, y = lanczos_top(lambda v: s_inv * G(s_inv * v), n, args.lanczos, rng, basis=basis)
    bound = float(dv.sum() * th / (1 - eps))
    if name == "structural":
        bound = min(bound, float(dv.sum()))
    rec = {"name": name, "sum_d": float(dv.sum()), "theta": th, "bound": bound, "track": track,
           "minutes": (time.time() - t) / 60}
    log(f"   {name}: theta = {th:.6e}, L_inf <= {bound:.6e}")
    val, x, steps = sign_ascent(G, np.where(s_inv * y >= 0, 1.0, -1.0), args.iters)
    rec["rounding"] = {"value": val, "steps": steps, "converged": steps < args.iters}
    log(f"3. rounding of the {name} Ritz vector + sign ascent: {val:.6e} after {steps} steps")
    if val > lower["value"]:
        lower.update(value=val, source=f"rounding of the {name} certificate")
        best_x = x
    certs.append(rec)
    return dv, s_inv * y


try:
    gen_vecs = {}                                         # name -> (d, z), z = D^-1/2 y with G z = theta D z
    for name in args.certs.split(","):
        gen_vecs[name] = certify(name, dvecs[name])

    if args.updates:
        best = min(certs, key=lambda c: c["bound"])["name"]
        dv, z = gen_vecs[best]
        for u in range(1, args.updates + 1):
            f = np.clip(np.sqrt(z * z * dv.sum() / (z * z * dv).sum()), 0.1, 10.0)    # optimum: |z_i| constant
            dv, z = certify(f"{best} (update {u})", dv * f)
finally:
    del basis
    (outdir / "lanczos_basis.tmp.npy").unlink()

upper = min(c["bound"] for c in certs)
res |= {"certificates": certs, "lower_bound": lower, "upper_bound": upper, "products": nprod["k"],
        "minutes": (time.time() - t0) / 60}
log(f"L_inf in [{lower['value']:.6e}, {upper:.6e}] (ratio {upper / lower['value']:.2f}); {nprod['k']} products")
np.save(outdir / "best_signs.npy", best_x.astype(np.int8))
(outdir / "linf_bounds.json").write_text(json.dumps(res, indent=2))
log(f"saved {outdir / 'linf_bounds.json'}")

"""Adam's geometry of lm_head: lambda_max, mu and kappa of G~ = P^-1/2 G P^-1/2, P = diag(sqrt(v'_hat) + eps).

Adam without momentum is steepest descent in |x|_P = sqrt(x^T P x): its step on the quadratic model is
-eta P^-1 g, and in y = P^1/2 x the model's curvature is G~. So kappa~ = lambda_max(G~) / lambda_min(G~) is
Adam's condition number at the same checkpoint and for the same G as kappa_2 (mu_structure.py). P is the
denominator of Adam's next update (direction_curvature.py): v' = b2 v + (1 - b2) g^2, v from the full
checkpoint, g the gradient on these windows.

1. Check: y = P^-1/2 g has y^T G~ y / y^T y = 1 / eta*, eta* the best step along P^-1 g (adam_no_mom in
   direction_curvature.py).
2. Row blocks: lambda_min(G~) <= lambda_min(P_j^-1/2 G_jj P_j^-1/2) (Cauchy interlacing). Rows screened by
   s_j / median(P_j) in float32 (plus the rows flattest for G), the best again in float64, per target-count
   cutoff. For rows identical in W and in P (P also depends on which tokens are targets in these windows), the
   eigenvalues of P_j^-1/2 Gid P_j^-1/2, Gid = (1/N) sum_t p D^2 h h^T, are exact eigenvalues of G~ (as for G in
   mu_structure.py, step 3), with eigenvectors (e_j - e_k) (x) z.
3. lambda_max(G~): k Lanczos steps from a random start. The Rayleigh quotient of the top Ritz vector y is a lower
   bound; lambda_max <= theta / (1 - eps) except with probability <= delta (Kuczynski & Wozniakowski 1992). Compared with Adam's stability thresholds
   at its learning rate (Cohen et al. 2022): 2 / eta without momentum, (2 + 2 b1) / ((1 - b1) eta) with it, for
   Adam on this quadratic with the other parameters fixed (lm_head has its own Adam; the hidden matrices use Muon).
   The thresholds are about the Hessian H, so x^T H x / x^T P x at x = P^-1/2 y (exact, prox_hvp.lmhead_quadratic_forms,
   checked by a central difference of the loss) bounds lambda_max(P^-1/2 H P^-1/2) from below.
4. Per cutoff R (rows of tokens seen >= m times as targets): kappa~_R >= lmax~_R / mu~_R, lmax~_R the larger of
   y_R^T G~ y_R / y_R^T y_R (y_R the top Ritz vector restricted to R) and lambda_max(G~_jj) over the --ntop rows
   of R with the largest s_j / median(P_j); next to kappa_2,R (mu_by_frequency.py).
5. eps = 0 (P0 = sqrt(v'_hat)): the same rows, and x^T G x / x^T P0 x at x = P^-1/2 y, without products.

Needs gd_l2/mu/results/mu_structure/stepNNNNNN/{spectrum.npz, summary.json, by_frequency.json} and the
direction_curvature.py JSON for the same checkpoint and windows. Saves y as ritz_vector.npy (154 MB).

  python -m adam.experimental.adam_conditioning --ckpt $W8/model_step000918.safetensors --full full/ckpt_step000918.pt \
      --step 918 --shard $VAL10 --dc_json one_step/results/direction_curvature/step000918_20261125-095324.json
"""
import argparse, json, time
from pathlib import Path

import numpy as np
import scipy.linalg as sla
import torch

from common.load import adam_next_step, load_adam_lmhead, load_model
from common.power_method import kw_eps, lanczos_top
from common.prox_hvp import cache_hidden, lmhead_loss_grad, lmhead_quadratic_forms, make_matvec_lmhead

p = argparse.ArgumentParser()
p.add_argument("--ckpt", required=True, help="weights (.safetensors) at this step")
p.add_argument("--full", required=True, help="full checkpoint (.pt) at the same step, with the optimizer states")
p.add_argument("--step", type=int, required=True)
p.add_argument("--shard", required=True)
p.add_argument("--dc_json", required=True, help="direction_curvature.py result at this step (for the check)")
p.add_argument("--S", type=int, default=4096)
p.add_argument("--W", type=int, default=128)
p.add_argument("--chunk", type=int, default=1024, help="tokens per chunk")
p.add_argument("--cutoffs", type=int, nargs="+", default=[0, 1, 10, 100, 1000], help="0: all rows")
p.add_argument("--nsel", type=int, default=2048, help="rows screened in float32 for all rows (cutoff 0)")
p.add_argument("--per", type=int, default=256, help="rows screened in float32 for each other cutoff")
p.add_argument("--ntop", type=int, default=16,
               help="rows per cutoff recomputed in float64, and sharpest rows per cutoff for lambda_max")
p.add_argument("--batch", type=int, default=256, help="rows per screening batch (lower it if GPU memory runs out)")
p.add_argument("--lanczos", type=int, default=80, help="Lanczos steps (one product each)")
p.add_argument("--delta", type=float, default=1e-3, help="failure probability of the Lanczos upper bound")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--mu_dir", default="gd_l2/mu/results/mu_structure", help="mu_structure.py / mu_by_frequency.py output")
p.add_argument("--out", default="adam/results/adam_conditioning")
args = p.parse_args()

t0 = time.time()
log = lambda msg: print(f"[{time.time() - t0:6.0f} s] {msg}", flush=True)
rng = np.random.default_rng(args.seed)


def load_shard(path):
    header = np.fromfile(path, dtype=np.int32, count=256)
    assert header[0] == 20240520 and header[1] == 1, "not a valid shard"
    return np.fromfile(path, dtype=np.uint16, count=int(header[2]), offset=256 * 4)


# ------------------------------------------------ setup (same windows as run_power.py)
mu_dir = Path(args.mu_dir) / f"step{args.step:06d}"
spec = np.load(mu_dir / "spectrum.npz")
s_np, freq = spec["s"], spec["freq"]
mus = json.loads((mu_dir / "summary.json").read_text())
byf = json.loads((mu_dir / "by_frequency.json").read_text())
dc = json.loads(Path(args.dc_json).read_text())
for cfg in (mus["config"], byf["config"], dc["config"]):
    for key in ("step", "S", "W"):
        assert cfg[key] == getattr(args, key), f"an input has {key} = {cfg[key]}"
    for key in ("ckpt", "shard"):
        assert Path(cfg[key]).resolve() == Path(getattr(args, key)).resolve(), f"an input has another {key}"
kappa2 = {c["min_count"]: c["kappa_lower_bound"] for c in byf["cutoffs"]} | {0: mus["kappa_lower_bound"]}
assert all(m in kappa2 for m in args.cutoffs), f"by_frequency.json lacks some of the cutoffs {args.cutoffs}"
eta_star = next(r["eta"] for r in dc["rows"] if r["direction"] == "adam_no_mom" and r["step"] == "best")
torch.backends.cuda.matmul.allow_tf32 = False
torch.set_float32_matmul_precision("highest")

attn_blocksize = int(64 * ((args.step / 1530 * (1792 - 64) + 64) // 64))
tokens = load_shard(args.shard)
starts = np.linspace(0, len(tokens) - args.S - 1, args.W).astype(int)
windows = [torch.from_numpy(tokens[s : s + args.S].astype(np.int64)).cuda() for s in starts]
targets = [torch.from_numpy(tokens[s + 1 : s + args.S + 1].astype(np.int64)).cuda() for s in starts]
model = load_model(args.ckpt, bf16_embeddings=True)
model.requires_grad_(False)
Wt = model.lm_head.weight.detach().float().clone()
hs = cache_hidden(model, windows, attn_blocksize)
del model, windows
torch.cuda.empty_cache()
V, d = Wt.shape
n, N = V * d, args.W * args.S
assert (np.bincount(torch.cat(targets).cpu().numpy(), minlength=V) == freq).all(), "spectrum.npz is from other windows"

adam = load_adam_lmhead(args.full, args.step, Wt)
b1, b2, eps_adam, lr, t_adam = adam["beta1"], adam["beta2"], adam["eps"], adam["lr"], adam["t"]
_, g = lmhead_loss_grad(Wt, hs, targets, args.chunk, want_grad=True)
_, P0t = adam_next_step(adam, g)                          # sqrt(v'_hat): the denominator with eps = 0
Pt = P0t + eps_adam
assert bool((P0t > 0).all()), "v' has zero entries: eps = 0 is undefined"
g_np = g.reshape(-1).double().cpu().numpy()
P = Pt.reshape(-1).double().cpu().numpy()
P0 = P0t.reshape(-1).double().cpu().numpy()
del adam, g, Pt, P0t
torch.cuda.empty_cache()
s_inv = 1 / np.sqrt(P)
eps_dom = (P0 < eps_adam).reshape(V, d).mean(1)                 # per row, share of coordinates with sqrt(v') < eps
log(f"setup; Adam t = {t_adam:.0f}, lr {lr:g}, b1 {b1}, eps {eps_adam:g}; P in "
    f"[{P.min():.3e}, {P.max():.3e}]; coordinates with sqrt(v'_hat) < eps: {(P0 < eps_adam).mean():.2%}")

mv_raw, _ = make_matvec_lmhead(Wt, hs)
nprod = {"k": 0}


def Gtilde_op(y):
    """G~ y = P^-1/2 G P^-1/2 y."""
    nprod["k"] += 1
    return s_inv * mv_raw((s_inv * y).astype(np.float32)).astype(np.float64)


res = {"config": vars(args) | {"n": n, "N": N},
       "adam": {"lr": lr, "betas": [b1, b2], "eps": eps_adam, "t": t_adam},
       "P": {"min": float(P.min()), "max": float(P.max()), "eps_dominated_share": float((P0 < eps_adam).mean())}}

# ------------------------------------------------ 1. check against direction_curvature.py
yg = np.sqrt(P) * (g_np / P)                              # y = P^1/2 x for the direction x = P^-1 g
rq_g = float(yg @ Gtilde_op(yg) / (yg @ yg))
check = abs(rq_g * eta_star - 1)
log(f"1. Rayleigh quotient at P^-1/2 g: {rq_g:.6e}; 1 / eta*(adam_no_mom) = {1 / eta_star:.6e}; "
    f"relative difference {check:.1e}")
assert check < 1e-4, "G~ does not reproduce direction_curvature.py"
res["check_direction_curvature"] = {"rayleigh_quotient": rq_g, "one_over_eta_star": 1 / eta_star,
                                    "relative_difference": check}

# ------------------------------------------------ 2. row blocks
Hall = torch.cat(hs).cuda()
chunks = [(a, min(a + args.chunk, N)) for a in range(0, N, args.chunk)]
lse_all = torch.empty(N, device="cuda")
for a, b in chunks:
    lse_all[a:b] = torch.logsumexp(30 * torch.tanh(Hall[a:b] @ Wt.T / 30), dim=1)

Prow, P0row = P.reshape(V, d), P0.reshape(V, d)
# identical rows of W can still differ in P: the gradient has the term -h_t for each window position where that
# token is the target. So rows are grouped by W, P and P0 (P0 for the exact eps = 0 eigenvalue); the others are
# ordinary rows for the row-block bound.
_, inv, cnt = np.unique(Wt.cpu().numpy(), axis=0, return_inverse=True, return_counts=True)
inv = inv.ravel()
groups = []
for grp in (np.flatnonzero(inv == k) for k in np.flatnonzero(cnt > 1)):
    _, sub, scnt = np.unique(np.hstack([Prow[grp], P0row[grp]]), axis=0, return_inverse=True, return_counts=True)
    sub = sub.ravel()
    groups += [grp[sub == k] for k in np.flatnonzero(scnt > 1)]
    if (scnt == 1).any():
        own = grp[scnt[sub] == 1]
        log(f"2. {len(own)} of {len(grp)} identical rows of W have their own P (target counts {freq[own].tolist()}): "
            "treated as ordinary rows")
identical = np.zeros(V, dtype=bool)
for grp in groups:
    identical[grp] = True

proxy = s_np / np.median(Prow, axis=1)
order = [j for j in np.argsort(proxy, kind="stable") if not identical[j]]
cand = list(dict.fromkeys([r["row"] for r in mus["best_rows"]] + order[: args.nsel]))
order_gd = [j for j in np.argsort(s_np, kind="stable") if not identical[j]]
for m in args.cutoffs:
    cand += [j for j in order_gd if freq[j] >= m][: args.ntop]
    if m:
        cand += [j for j in order if freq[j] >= m][: args.per]
cand = np.array(list(dict.fromkeys(cand)))


def blocks(rows, weight, dtype):
    """(1/N) sum_t w_tj h_t h_t^T for each row j, w = p (1 - p) D^2 (weight "G") or p D^2 (weight "Gid")."""
    rows_t = torch.from_numpy(np.asarray(rows)).cuda()
    out = torch.zeros(len(rows), d, d, dtype=torch.float64, device="cuda")
    for a, b in chunks:
        H = Hall[a:b]
        T = torch.tanh(H @ Wt[rows_t].T / 30)
        Pb = torch.exp(30 * T - lse_all[a:b, None])
        w = Pb * (1 - T * T) ** 2 * ((1 - Pb) if weight == "G" else 1)
        Hc, wc = H.to(dtype), w.to(dtype)
        out += torch.matmul((wc.T[:, :, None] * Hc[None]).transpose(1, 2), Hc).double()
    return (out / N).cpu().numpy()


def scaled_min(B, Pj):
    """Smallest eigenvalue of diag(Pj)^-1/2 B diag(Pj)^-1/2 and its unit eigenvector."""
    si = 1 / np.sqrt(Pj)
    ev, vec = sla.eigh(B * np.outer(si, si), subset_by_index=[0, 0])
    return float(ev[0]), vec[:, 0]


lam32 = np.zeros(len(cand))
for b0 in range(0, len(cand), args.batch):
    rows = cand[b0 : b0 + args.batch]
    B = blocks(rows, "G", torch.float32)
    for i, j in enumerate(rows):
        lam32[b0 + i] = scaled_min(B[i], Prow[j])[0]
    log(f"2. float32 screen {b0 + len(rows)}/{len(cand)} rows, running min {lam32[: b0 + len(rows)].min():.4e}")
screen = dict(zip(cand.tolist(), lam32.tolist()))

best = {}
for m in args.cutoffs:
    R = [j for j in cand if freq[j] >= m]
    best[m] = sorted(R, key=lambda j: screen[j])[: args.ntop]
top = sorted({j for m in args.cutoffs for j in best[m]})
B64 = blocks(top, "G", torch.float64)
rows64 = {}
for i, j in enumerate(top):
    lam, z = scaled_min(B64[i], Prow[j])
    lam0 = scaled_min(B64[i], P0row[j])[0]
    lam_g = float(sla.eigh(B64[i], eigvals_only=True, subset_by_index=[0, 0])[0])
    assert lam > 0, f"row {j}: block not positive definite"
    rows64[j] = {"row": int(j), "targets": int(freq[j]), "mu_adam": lam, "mu_adam_eps0": lam0, "mu_gd": lam_g,
                 "float32_screen": screen[j], "median_P": float(np.median(Prow[j])),
                 "median_sqrt_v": float(np.median(P0row[j])),
                 "eps_dominated_share": float(eps_dom[j]), "_z": z}
flat = min(rows64.values(), key=lambda r: r["mu_adam"])
sharp = {m: [j for j in order[::-1] if freq[j] >= m][: args.ntop] for m in args.cutoffs}
sharp_rows = sorted({j for m in args.cutoffs for j in sharp[m]})
Bs = blocks(sharp_rows, "G", torch.float32)
lam_sharp = {}
for i, j in enumerate(sharp_rows):
    si = 1 / np.sqrt(Prow[j])
    lam_sharp[j] = float(sla.eigh(Bs[i] * np.outer(si, si), eigvals_only=True, subset_by_index=[d - 1, d - 1])[0])
del Bs
log(f"2. sharpest of {len(sharp_rows)} candidate rows: lambda_max(G~_jj) = {max(lam_sharp.values()):.4e}")
log(f"2. float64 blocks of {len(top)} rows; flattest row {flat['row']} (targets {flat['targets']}): "
    f"mu~ <= {flat['mu_adam']:.4e} (eps = 0: {flat['mu_adam_eps0']:.4e}); its mu_2 block {flat['mu_gd']:.4e}")

ident = []
for grp in groups:
    j, k = int(grp[0]), int(grp[1])
    Gid = blocks([j], "Gid", torch.float64)[0]
    lam, z = scaled_min(Gid, Prow[j])
    lam0 = scaled_min(Gid, P0row[j])[0]
    x = np.zeros(n)
    x[j * d : (j + 1) * d], x[k * d : (k + 1) * d] = z / np.sqrt(2), -z / np.sqrt(2)
    Gx = Gtilde_op(x)
    rq = float(x @ Gx)
    ident.append({"size": len(grp), "rows": [j, k], "eigenvalue": lam, "multiplicity": len(grp) - 1,
                  "eigenvalue_eps0": lam0, "product_rayleigh_quotient": rq,
                  "relative_residual": float(np.linalg.norm(Gx - lam * x) / lam)})
    log(f"2. identical group of {len(grp)} rows: exact eigenvalue of G~ {lam:.4e} (x {len(grp) - 1}), "
        f"product's Rayleigh quotient {rq:.4e}, relative residual {ident[-1]['relative_residual']:.1e}")
    assert abs(rq - lam) <= 1e-3 * lam, "identical-row eigenvector not reproduced by the product"
Hall = lse_all = None     # frees the GPU copies; blocks() is not called after this
torch.cuda.empty_cache()

diag_check = []
for j in (flat["row"], int(max(top, key=lambda j: freq[j]))):
    l = int(np.argmax(np.abs(rows64[j]["_z"])))
    e = np.zeros(n)
    e[j * d + l] = 1.0
    prod = float(Gtilde_op(e)[j * d + l])
    ref = float(B64[top.index(j)][l, l] / Prow[j, l])
    diag_check.append({"row": int(j), "coord": l, "product": prod, "closed_form": ref,
                       "relative_difference": abs(prod - ref) / ref})
    log(f"2. G~ entry ({j}, {l}): product {prod:.6e}, closed form {ref:.6e}, relative difference {abs(prod - ref) / ref:.1e}")
del B64

# ------------------------------------------------ 3. lambda_max(G~)
eps_kw = kw_eps(n, args.lanczos, args.delta)
outdir = Path(args.out) / f"step{args.step:06d}"
outdir.mkdir(parents=True, exist_ok=True)
rows_out = [{k: v for k, v in r.items() if k != "_z"} for r in rows64.values()]
res |= {"rows": rows_out, "identical_groups": ident, "diag_check": diag_check}
(outdir / "adam_conditioning.json").write_text(json.dumps(res | {"partial": "before Lanczos"}, indent=2))
log(f"3. Lanczos, {args.lanczos} steps: lambda_max <= theta / (1 - {eps_kw:.4f}) with probability >= {1 - args.delta}")
basis = np.lib.format.open_memmap(outdir / "lanczos_basis.tmp.npy", mode="w+", dtype=np.float32,
                                  shape=(args.lanczos, n))
try:
    th, track, y = lanczos_top(Gtilde_op, n, args.lanczos, rng, basis=basis, log=log)
finally:
    del basis
    (outdir / "lanczos_basis.tmp.npy").unlink()
y /= np.linalg.norm(y)
np.save(outdir / "ritz_vector.npy", y.astype(np.float32))
Gy = Gtilde_op(y)
rq_y = float(y @ Gy)
resid = float(np.linalg.norm(Gy - rq_y * y) / rq_y)
upper = th / (1 - eps_kw)
# the cooldown ends at lr = 0 (step 1530), where any curvature is stable
eos = {"no_momentum": 2 / lr, "momentum": (2 + 2 * b1) / ((1 - b1) * lr)} if lr > 0 else None
eos_msg = f"{eos['no_momentum']:.0f} (no momentum), {eos['momentum']:.0f} (b1 = {b1})" if eos else "none (lr = 0)"
log(f"3. lambda_max(G~) in [{rq_y:.6e}, {upper:.6e}] (theta {th:.6e}); Ritz vector relative residual {resid:.1e}; "
    f"Adam stability thresholds at lr {lr:g}: {eos_msg}")
above_check = th >= rq_g * (1 - 1e-6)
if not above_check:
    log(f"   warning: theta is below the check vector's Rayleigh quotient {rq_g:.6e}; Lanczos has not converged")
x = s_inv * y                                             # the same direction in W; x^T P x = 1
Gx = np.sqrt(P) * Gy
rq0 = float(x @ Gx / (x @ (P0 * x)))
X = torch.from_numpy(x.reshape(V, d).astype(np.float32)).cuda()
gn_x, hq_x = lmhead_quadratic_forms(Wt, hs, targets, X, args.chunk)
# loss change of about 1e-6: larger steps move a few logits by O(1) (7% error at 1e-4), smaller ones hit float32 rounding
hstep = (2e-6 / gn_x) ** 0.5
Lp, Lm, L0 = (lmhead_loss_grad(Wt + c * hstep * X, hs, targets, args.chunk)[0] for c in (1, -1, 0))
fd = (Lp - 2 * L0 + Lm) / hstep ** 2
hess = {"gauss_newton_pass": gn_x, "gauss_newton_vs_product": abs(gn_x - rq_y) / rq_y, "hessian": hq_x,
        "hessian_central_difference": fd, "step": hstep, "central_difference_vs_exact": abs(fd - hq_x) / abs(hq_x),
        "hessian_eps0": hq_x / float(x @ (P0 * x))}
log(f"3. Hessian at the same direction: x^T H x / x^T P x = {hq_x:.6e} (Gauss-Newton part {gn_x:.6e}, vs the product "
    f"{hess['gauss_newton_vs_product']:.1e}); central difference {fd:.6e} (relative {hess['central_difference_vs_exact']:.1e})")
del X
mass = {}
yrow = (y * y).reshape(V, d).sum(1)
for lab, lo, hi in [("0", 0, 1), ("1-9", 1, 10), ("10-99", 10, 100), ("100-999", 100, 1000), (">=1000", 1000, None)]:
    sel = (freq >= lo) if hi is None else (freq >= lo) & (freq < hi)
    mass[lab] = float(yrow[sel].sum())
log(f"3. eps = 0: x^T G x / x^T P0 x = {rq0:.6e} at the same direction; Ritz vector mass by target count: "
    + ", ".join(f"{k} {v:.3f}" for k, v in mass.items()))

# ------------------------------------------------ 4. per-cutoff table
table = []
print(f"\n{'tokens seen >= m':>16} {'rows':>7} {'mu~ <=':>11} {'(row, count)':>15} {'mu_2 row':>11} "
      f"{'lmax~ >=':>10} {'kappa~ >=':>11} {'kappa_2 >=':>11} {'mu~ eps=0':>11}")
for m in args.cutoffs:
    Rm = freq >= m
    b = min((rows64[j] for j in best[m]), key=lambda r: r["mu_adam"])
    mu, source = b["mu_adam"], "row block"
    js = max(sharp[m], key=lambda j: lam_sharp[j])
    if m == 0:
        lmx_ritz = rq_y
        if ident and min(r["eigenvalue"] for r in ident) < mu:
            mu, source = min(r["eigenvalue"] for r in ident), "identical rows (exact eigenvalue)"
    else:
        yR = (y.reshape(V, d) * Rm[:, None]).ravel()
        lmx_ritz = float(yR @ Gtilde_op(yR) / (yR @ yR))
    lmx = max(lmx_ritz, lam_sharp[js])
    rec = {"min_count": m, "rows": int(Rm.sum()), "mu_adam_upper_bound": mu, "mu_source": source,
           "flattest_row": b["row"], "its_count": b["targets"], "its_mu_adam": b["mu_adam"], "its_mu_gd": b["mu_gd"],
           "its_mu_adam_eps0": b["mu_adam_eps0"], "lambda_max_adam_lower_bound": lmx,
           "lambda_max_restricted_ritz": lmx_ritz, "sharpest_row": int(js), "its_lambda_max": lam_sharp[js],
           "kappa_adam_lower_bound": lmx / mu, "kappa_2_lower_bound": kappa2[m]}
    table.append(rec)
    lab = f"({b['row']}, {b['targets']})"
    print(f"{m:>16} {int(Rm.sum()):>7} {mu:11.3e} {lab:>15} {b['mu_gd']:11.3e} {lmx:10.3e} "
          f"{lmx / mu:11.3e} {kappa2[m]:11.3e} {b['mu_adam_eps0']:11.3e}", flush=True)

res.pop("partial", None)
res |= {"lanczos": {"steps": args.lanczos, "delta": args.delta, "eps": eps_kw, "theta": th, "upper_bound": upper,
                    "track": track, "above_check_vector": bool(above_check), "ritz_rayleigh_quotient": rq_y, "ritz_relative_residual": resid,
                    "ritz_mass_by_target_count": mass},
        "eos_thresholds": eos, "eps0_rayleigh_quotient": rq0, "hessian_at_ritz_direction": hess, "cutoffs": table, "products": nprod["k"],
        "minutes": (time.time() - t0) / 60}
(outdir / "adam_conditioning.json").write_text(json.dumps(res, indent=2))
log(f"saved {outdir / 'adam_conditioning.json'}; {nprod['k']} products")

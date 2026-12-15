"""mu_inf of lm_head from row blocks: upper bounds on min of x^T G x over |x|_inf = 1, the strong-convexity
constant of G in the l_inf norm (kappa_inf = L_inf / mu_inf governs steepest descent in l_inf as kappa_2 does GD).

For positive definite G, mu_inf = 1 / max_i (G^-1)_ii: with i the index of the largest (G^-1)_ii, the minimizer
of x^T G x with x_i = 1 is x = G^-1 e_i / (G^-1)_ii, and |x_j| <= sqrt((G^-1)_jj / (G^-1)_ii) <= 1 (Cauchy-Schwarz),
so it lies in the cube; every other face's minimum is at least 1 / (G^-1)_jj. Restricting x to row j gives this
for the 768 x 768 block G_jj, an upper bound on mu_inf; mu_inf(row) >= lambda_min(G_jj) since |x|_inf <= |x|_2.
Values are exact up to float64 rounding of x^T G x ("resolution" = 768 lambda_max(G_jj) eps).
Rows: the flattest by lambda_min(G_jj) (mu_structure.py summary.json), and per target-count cutoff the --per
rows with the smallest s_j = (1/N) sum_t p(1 - p) D^2 (as mu_by_frequency.py). kappa_inf_R >= L_inf_R / mu_inf_R,
with L_inf_R at least x*_R^T G x*_R (the best sign vector restricted to the rows R; one product per cutoff).
Two diagonal entries of the closed-form G_jj are checked against the Gauss-Newton product.

  --mode small  the closed form against enumeration of all active sets on random 8 x 8 matrices (no model)
  --mode full   needs gd_l2/mu/results/mu_structure/stepNNNNNN/{spectrum.npz, summary.json, by_frequency.json} and
                linf_bounds.py's linf_bounds.json and best_signs.npy for the same checkpoint and windows

  python -m sign_linf.muinf_rows --mode full --ckpt $W8/model_step000918.safetensors --step 918 --shard $VAL10
"""
import argparse, itertools, json, time
from pathlib import Path

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--mode", required=True, choices=["small", "full"])
p.add_argument("--ckpt")
p.add_argument("--step", type=int)
p.add_argument("--shard")
p.add_argument("--S", type=int, default=4096)
p.add_argument("--W", type=int, default=128)
p.add_argument("--chunk", type=int, default=1024, help="tokens per chunk")
p.add_argument("--per", type=int, default=16, help="candidate rows per cutoff")
p.add_argument("--cutoffs", type=int, nargs="+", default=[0, 1, 10, 100, 1000], help="0: all rows")
p.add_argument("--mu_dir", default="gd_l2/mu/results/mu_structure", help="mu_structure.py / mu_by_frequency.py output")
p.add_argument("--linf_dir", default="sign_linf/results/linf_bounds", help="linf_bounds.py output")
args = p.parse_args()

t0 = time.time()
log = lambda msg: print(f"[{time.time() - t0:6.0f} s] {msg}", flush=True)


def row_muinf(G):
    """min{x^T G x : |x|_inf = 1} = 1 / max_i (G^-1)_ii for positive definite G (module docstring)."""
    ev, U = np.linalg.eigh(G)
    assert ev[0] > 0, "the block is not positive definite"
    Ginv = (U / ev) @ U.T
    i = int(np.argmax(np.diag(Ginv)))
    x = Ginv[:, i] / Ginv[i, i]
    return {"mu_inf": float(1 / Ginv[i, i]), "coord": i, "lambda_min": float(ev[0]),
            "minimizer_inf_norm": float(np.abs(x).max()), "minimizer_value": float(x @ G @ x),
            "resolution": float(G.shape[0] * ev[-1] * np.finfo(float).eps)}


def enum_muinf(G):
    """Reference for small G: every face of the cube, every active set (free / +1 / -1), KKT points only."""
    m = G.shape[0]
    best = np.inf
    for i in range(m):
        others = [j for j in range(m) if j != i]
        for pat in itertools.product((0, 1, -1), repeat=m - 1):
            x = np.zeros(m)
            x[i] = 1.0
            free = [j for j, s in zip(others, pat) if s == 0]
            for j, s in zip(others, pat):
                if s:
                    x[j] = s
            if free:
                fixed = [j for j in range(m) if j not in free]
                try:
                    x[free] = np.linalg.solve(G[np.ix_(free, free)], -G[np.ix_(free, fixed)] @ x[fixed])
                except np.linalg.LinAlgError:
                    continue
                if np.abs(x[free]).max() > 1 + 1e-12:
                    continue
            best = min(best, float(x @ G @ x))
    return best


if args.mode == "small":
    rng = np.random.default_rng(0)
    worst, ok = 0.0, True
    for trial in range(20):
        r = int(rng.integers(1, 9))
        A = rng.standard_normal((8, r)) * np.exp(rng.standard_normal(r) * 2)
        G = A @ A.T + np.diag(rng.random(8)) * 10.0 ** rng.integers(-12, 0)
        got, ref = row_muinf(G), enum_muinf(G)
        diff = got["mu_inf"] - ref
        if ref > 1e3 * got["resolution"]:                  # well resolved in float64: compare relatively
            worst = max(worst, abs(diff) / ref)
        # within 1e-6 relative, or within what float64 resolves for this G: some of these matrices have condition
        # numbers near 1e11, where both computations differ from the exact value by ~1e-6 depending on the BLAS
        ok &= abs(diff) <= max(1e-6 * ref, 10 * got["resolution"])
        ok &= got["mu_inf"] >= got["lambda_min"] - 10 * got["resolution"]
        ok &= got["minimizer_inf_norm"] <= 1 + 1e-9
    log(f"small: 20 random 8 x 8 PSD matrices, largest relative difference to enumeration where float64 "
        f"resolves the value {worst:.1e}; minimizer inside the cube: {'passed' if ok else 'FAILED'}")
    raise SystemExit(0 if ok else 1)

# ------------------------------------------------ full mode
import torch
from common.load import load_model
from common.prox_hvp import cache_hidden, make_matvec_lmhead


def load_shard(path):
    header = np.fromfile(path, dtype=np.int32, count=256)
    assert header[0] == 20240520 and header[1] == 1, "not a valid shard"
    return np.fromfile(path, dtype=np.uint16, count=int(header[2]), offset=256 * 4)


mu_dir = Path(args.mu_dir) / f"step{args.step:06d}"
lin_dir = Path(args.linf_dir) / f"step{args.step:06d}"
spec = np.load(mu_dir / "spectrum.npz")
s_np, freq = spec["s"], spec["freq"]
mus = json.loads((mu_dir / "summary.json").read_text())
byf = json.loads((mu_dir / "by_frequency.json").read_text())
lin = json.loads((lin_dir / "linf_bounds.json").read_text())
for key in ("step", "S", "W"):
    assert lin["config"][key] == getattr(args, key), f"linf_bounds.json has {key} = {lin['config'][key]}"
for key in ("ckpt", "shard"):
    assert Path(lin["config"][key]).resolve() == Path(getattr(args, key)).resolve(), f"linf_bounds.json: other {key}"
kappa2 = {c["min_count"]: c["kappa_lower_bound"] for c in byf["cutoffs"]}
missing = [m for m in args.cutoffs if m and m not in kappa2]
assert not missing, f"by_frequency.json has no cutoffs {missing}"
torch.backends.cuda.matmul.allow_tf32 = False

attn_blocksize = int(64 * ((args.step / 1530 * (1792 - 64) + 64) // 64))
tokens = load_shard(args.shard)
starts = np.linspace(0, len(tokens) - args.S - 1, args.W).astype(int)
windows = [torch.from_numpy(tokens[s : s + args.S].astype(np.int64)).cuda() for s in starts]
model = load_model(args.ckpt, bf16_embeddings=True)
model.requires_grad_(False)
Wt = model.lm_head.weight.detach().float()
V, d = Wt.shape
hs = cache_hidden(model, windows, attn_blocksize)
del model, windows
torch.cuda.empty_cache()
N = len(hs) * args.S
targets = np.concatenate([tokens[s + 1 : s + args.S + 1] for s in starts]).astype(np.int64)
assert (np.bincount(targets, minlength=V) == freq).all(), "spectrum.npz is from other windows"

owner, sel = [], []
for ci, m in enumerate(args.cutoffs):
    R = np.nonzero(freq >= m)[0]
    pick = R[np.argsort(s_np[R], kind="stable")[: args.per]].tolist()
    if m == 0:
        pick = [r["row"] for r in mus["best_rows"]] + [j for j in pick if j not in [r["row"] for r in mus["best_rows"]]]
    sel += pick
    owner += [ci] * len(pick)
uniq = sorted(set(sel))
pos = {j: k for k, j in enumerate(uniq)}
sel_t = torch.tensor(uniq, device="cuda")
Gsel = torch.zeros(len(uniq), d, d, dtype=torch.float64, device="cuda")
with torch.no_grad():
    for h_cpu in hs:
        for c0 in range(0, args.S, args.chunk):
            H = h_cpu[c0 : c0 + args.chunk].cuda()
            T = torch.tanh(H @ Wt.T / 30)
            P = torch.softmax(30 * T, dim=1)
            w = (P[:, sel_t] * (1 - P[:, sel_t]) * (1 - T[:, sel_t] ** 2) ** 2).double()
            Hd = H.double()
            Gsel += (w.T.unsqueeze(-1) * Hd.unsqueeze(0)).transpose(1, 2) @ Hd
            del T, P, w
Gsel = (Gsel / N).cpu().numpy()
log(f"row blocks of {len(uniq)} rows")

rows = {}
for j in uniq:
    r = row_muinf(Gsel[pos[j]])
    assert r["mu_inf"] >= r["lambda_min"] - 10 * r["resolution"], f"row {j}: mu_inf below lambda_min"
    assert r["minimizer_inf_norm"] <= 1 + 1e-9, f"row {j}: minimizer outside the cube"
    rows[j] = r | {"row": int(j), "targets": int(freq[j])}
log(f"mu_inf of {len(rows)} row blocks; largest |minimizer|_inf {max(r['minimizer_inf_norm'] for r in rows.values()):.12f}")

mv, n = make_matvec_lmhead(Wt, hs)
diag_check = []
for j in (min(rows.values(), key=lambda r: r["mu_inf"])["row"], max(uniq, key=lambda j: freq[j])):
    e = np.zeros(n, dtype=np.float32)
    e[j * d + rows[j]["coord"]] = 1.0
    gjj = float(mv(e)[j * d + rows[j]["coord"]])
    ref = float(Gsel[pos[j]][rows[j]["coord"], rows[j]["coord"]])
    diag_check.append({"row": int(j), "coord": rows[j]["coord"], "product": gjj, "closed_form": ref,
                       "relative_difference": abs(gjj - ref) / ref})
    log(f"G entry ({j}, {rows[j]['coord']}): product {gjj:.6e}, closed form {ref:.6e}, relative difference "
        f"{abs(gjj - ref) / ref:.1e}")
xb = np.load(lin_dir / "best_signs.npy").astype(np.float32).reshape(V, d)
L_lower = lin["lower_bound"]["value"]
out = []
print(f"\n{'tokens seen >= m':>16} {'rows':>7} {'mu_inf <=':>11} {'(row, count)':>15} {'mu_2 row':>11} "
      f"{'L_inf >=':>10} {'kappa_inf >=':>13} {'kappa_2 >=':>11}")
for ci, m in enumerate(args.cutoffs):
    R = freq >= m
    cand = [rows[j] for j, o in zip(sel, owner) if o == ci]
    b = min(cand, key=lambda r: r["mu_inf"])
    if m == 0:
        Lr, k2 = L_lower, mus["kappa_lower_bound"]
    else:
        x = xb * R[:, None]
        Lr = float(x.ravel().astype(np.float64) @ mv(x.ravel()))
        k2 = kappa2[m]
    rec = {"min_count": m, "rows": int(R.sum()), "mu_inf_upper_bound": b["mu_inf"], "flattest_row": b["row"],
           "its_count": b["targets"], "its_lambda_min": b["lambda_min"], "linf_lower_bound": Lr,
           "kappa_inf_lower_bound": Lr / b["mu_inf"], "kappa_2_lower_bound": k2}
    out.append(rec)
    lab = f"({b['row']}, {b['targets']})"
    print(f"{m:>16} {int(R.sum()):>7} {b['mu_inf']:11.3e} {lab:>15} {b['lambda_min']:11.3e} {Lr:10.3e} "
          f"{Lr / b['mu_inf']:13.3e} {k2:11.3e}", flush=True)

res = {"config": vars(args), "cutoffs": out, "diag_check": diag_check, "rows": list(rows.values()),
       "seconds": time.time() - t0}
(lin_dir / "muinf_rows.json").write_text(json.dumps(res, indent=2))
log(f"saved {lin_dir / 'muinf_rows.json'}")

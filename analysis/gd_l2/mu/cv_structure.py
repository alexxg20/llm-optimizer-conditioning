"""L and mu of one weight matrix of the last block (default: attention c_v of layer 11), with cached inputs.

Each G v runs only the last block, the final norm and lm_head (make_matvec_last_block), on the same
windows as run_power.py.

  1. checks: the cached operator against the full-model operator on --check_windows short windows,
     symmetry, and float32 against float64 (the float32 product error sets the noise floor)
  2. L = lambda_max by the power method
  3. structure (c_v only): a change of head h's rows of W_v moves the attention output through
     z_t = sum_s A_ts xhat_s (xhat = normalised attention input), so a direction a b^T with b along a
     low-variance axis of z is flat. Second-moment matrices of z per head, and Rayleigh quotients of G
     along a b^T for the bottom and top axis of each head, with Rayleigh-Ritz on them (upper bounds on mu)
  4. Lanczos with full reorthogonalization for the smallest eigenvalues, an explicit residual of the
     result, and a comparison with the float32 noise floor

  python -m gd_l2.mu.cv_structure --ckpt $W8/model_step001530.safetensors --step 1530 --shard $VAL10
"""
import argparse, json, re, time
from pathlib import Path

import numpy as np
import torch
from scipy.linalg import eigh_tridiagonal

from common.gpt_model import norm
from common.load import load_model
from common.power_method import power_iteration
from common.prox_hvp import block_mask, cache_last_block, make_matvec_last_block, make_matvec_windows

p = argparse.ArgumentParser()
p.add_argument("--ckpt", required=True)
p.add_argument("--step", type=int, required=True)
p.add_argument("--shard", required=True)
p.add_argument("--param", default="attn.c_v.weight", help="parameter of the last block, relative to it")
p.add_argument("--S", type=int, default=4096)
p.add_argument("--W", type=int, default=128)
p.add_argument("--set", type=int, default=0, help="window set, as in run_power.py --K (0 = the usual batch)")
p.add_argument("--K", type=int, default=0, help="number of disjoint window sets (run_power.py --K); 0 = set 0 only")
p.add_argument("--check_windows", type=int, default=2)
p.add_argument("--check_S", type=int, default=1024, help="window length for the full-model check (memory)")
p.add_argument("--power_tol", type=float, default=1e-3)
p.add_argument("--kmax", type=int, default=600, help="maximum Lanczos steps (one product each)")
p.add_argument("--check_every", type=int, default=25, help="Lanczos steps between Ritz checks")
p.add_argument("--ritz_tol", type=float, default=0.05, help="stop when the smallest Ritz residual < ritz_tol * theta")
p.add_argument("--skip_lanczos", action="store_true")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out", default="gd_l2/mu/results/last_block")
args = p.parse_args()


def load_shard(path):
    header = np.fromfile(path, dtype=np.int32, count=256)
    assert header[0] == 20240520 and header[1] == 1, "not a valid shard"
    return np.fromfile(path, dtype=np.uint16, count=int(header[2]), offset=256 * 4)


t0 = time.time()
log = lambda msg: print(f"[{time.time() - t0:6.0f} s] {msg}", flush=True)
rng = np.random.default_rng(args.seed)
unit = lambda x: x / np.linalg.norm(x)

# ------------------------------------------------ setup (same windows as run_power.py)
attn_blocksize = int(64 * ((args.step / 1530 * (1792 - 64) + 64) // 64))
tokens = load_shard(args.shard)
starts = np.linspace(0, len(tokens) - args.S - 1, args.W).astype(int)
if args.K > 0:                                    # disjoint set `set` of K, exactly as run_power.py --K
    assert 0 <= args.set < args.K, "--set must be in 0..K-1"
    spacing = (len(tokens) - args.S - 1) / (args.W - 1)
    assert spacing / args.K >= args.S, "sets would overlap: use a smaller --K"
    starts = starts + int(round(args.set * spacing / args.K))
    if args.set > 0:
        starts = starts[:-1]                      # the last window would run past the shard
else:
    assert args.set == 0, "--set > 0 needs --K"
assert np.all(np.diff(starts) >= args.S) and starts[-1] + args.S < len(tokens)
windows = [torch.from_numpy(tokens[s : s + args.S].astype(np.int64)).cuda() for s in starts]
model = load_model(args.ckpt, bf16_embeddings=True)
model.requires_grad_(False)
layer = len(model.transformer.h) - 1
full_name = f"transformer.h.{layer}.{args.param}"
W_ref = dict(model.named_parameters())[full_name].detach()
cache = cache_last_block(model, windows, attn_blocksize)
mv_count = {"k": 0, "sec": 0.0}
mv_raw, n = make_matvec_last_block(model, [args.param], windows, cache, attn_blocksize)


def mv(x):
    t = time.time()
    y = mv_raw(x)
    mv_count["k"] += 1
    mv_count["sec"] += time.time() - t
    return y


log(f"block {full_name}: shape {tuple(W_ref.shape)}, n = {n:,}; {len(windows)} windows x {args.S} tokens cached")
summary = {"param": full_name, "n": n, "config": vars(args)}

# ------------------------------------------------ 1. checks on short windows
cw = [w[: args.check_S] for w in windows[: args.check_windows]]
cc = cache_last_block(model, cw, attn_blocksize)
mv_c, _ = make_matvec_last_block(model, [args.param], cw, cc, attn_blocksize)
mv_full, _ = make_matvec_windows(model, {full_name: W_ref}, cw, attn_blocksize)
mv_64, _ = make_matvec_last_block(model, [args.param], cw, cc, attn_blocksize, dtype=torch.float64)
u, v = unit(rng.standard_normal(n)), unit(rng.standard_normal(n))
Gv_c, Gu_c, Gv_full, Gv_64 = mv_c(v), mv_c(u), mv_full(v.astype(np.float32)).astype(np.float64), mv_64(v)
chk = {"cached_vs_full": float(np.linalg.norm(Gv_c - Gv_full) / np.linalg.norm(Gv_full)),
       "symmetry": float(abs(u @ Gv_c - v @ Gu_c) / abs(u @ Gv_c)),
       "float32_vs_float64": float(np.linalg.norm(Gv_c - Gv_64) / np.linalg.norm(Gv_64))}
del mv_full, mv_64, cc
torch.cuda.empty_cache()
t = time.time()
mv(v)
sec = time.time() - t
chk["seconds_per_product"] = sec
summary["checks"] = chk
log(f"1. cached vs full model {chk['cached_vs_full']:.2e}, symmetry {chk['symmetry']:.2e}, "
    f"float32 vs float64 {chk['float32_vs_float64']:.2e}; {sec:.1f} s per product on all windows "
    f"(Lanczos at most {args.kmax} products = {args.kmax * sec / 3600:.1f} h)")

# ------------------------------------------------ 2. L by the power method
hist, v_top = power_iteration(mv, n, tol=args.power_tol, seed=args.seed)
L = hist["lambda"][-1]
floor = chk["float32_vs_float64"] * L
summary["L"] = {"lambda_max": L, "iterations": len(hist["lambda"]), "rel_resid": hist["rel_resid"][-1]}
log(f"2. L = {L:.6g} after {len(hist['lambda'])} products; float32 noise floor ~ {floor:.2e}")

# ------------------------------------------------ 3. structure of c_v: attention-averaged inputs per head
ritz = None
if args.param == "attn.c_v.weight":
    blk = model.transformer.h[-1]
    att = blk.attn
    H, hd, d = att.n_head, W_ref.shape[0] // att.n_head, W_ref.shape[1]
    Cz = torch.zeros(H, d, d, dtype=torch.float64, device="cuda")
    Cx = torch.zeros(d, d, dtype=torch.float64, device="cuda")
    with torch.no_grad():
        for i, (w, (x, vi, x0)) in enumerate(zip(windows, cache)):
            x, vi, x0 = x.cuda(), vi.cuda(), x0.cuda()
            mask = block_mask(w, attn_blocksize)
            xa = norm(blk.lambdas[0] * x + blk.lambdas[1] * x0)                   # attention input (1, S, d)
            q = norm(att.c_q(xa).view(1, -1, H, hd))
            k = norm(att.c_k(xa).view(1, -1, H, hd))
            qh, kh = att.rotary(q).transpose(1, 2), att.rotary(k).transpose(1, 2)
            A = torch.softmax(((qh @ kh.transpose(-2, -1)) / hd ** 0.5).masked_fill(~mask, float("-inf")), dim=-1)
            z = (A @ xa[:, None]).double()[0]                                       # (H, S, d)
            Cz += z.transpose(1, 2) @ z
            Cx += xa[0].double().T @ xa[0].double()
            if i == 0:                                                              # the helper reproduces the block
                vv = att.c_v(xa).view(1, -1, H, hd)
                vv = (1 - att.lamb) * vv + att.lamb * vi.view_as(vv)
                y = att.c_proj((A @ vv.transpose(1, 2)).transpose(1, 2).reshape_as(xa))
                ref = att(xa, vi, mask)
                summary["helper_check"] = float((y - ref).norm() / ref.norm())
            del A, z
    Nt = len(windows) * args.S
    Cz, Cx = (Cz / Nt).cpu().numpy(), (Cx / Nt).cpu().numpy()
    evx = np.linalg.eigvalsh(Cx)
    heads, X, GX = [], [], []
    for h in range(H):
        e, U = np.linalg.eigh(Cz[h])
        a = unit(rng.standard_normal(hd))
        rec = {"head": h, "eig_min": float(e[0]), "eig_max": float(e[-1]), "top_fraction": float(e[-1] / e.sum())}
        for tag, b in [("bottom", U[:, 0]), ("top", U[:, -1])]:
            M = np.zeros((W_ref.shape[0], d))
            M[h * hd : (h + 1) * hd] = np.outer(a, b)
            xvec = M.ravel()
            g = mv(xvec)
            X.append(xvec)
            GX.append(g)
            rec[f"rq_{tag}"] = float(xvec @ g)
        heads.append(rec)
        print(f"   head {h}: second moment of z in [{e[0]:.3e}, {e[-1]:.3e}], top axis {rec['top_fraction']:.1%} "
              f"of the trace; G along a b^T: bottom axis {rec['rq_bottom']:.3e}, top axis {rec['rq_top']:.3e}", flush=True)
    X, GX = np.array(X), np.array(GX)
    ritz = np.linalg.eigvalsh(0.5 * (X @ GX.T + GX @ X.T))
    best = X[int(np.argmin([r for h_ in heads for r in (h_["rq_bottom"], h_["rq_top"])]))]
    summary["structure"] = {"input_eig_min": float(evx[0]), "input_eig_max": float(evx[-1]), "heads": heads,
                            "ritz": ritz.tolist(), "mu_upper_bound": float(ritz[0])}
    log(f"3. helper check {summary['helper_check']:.1e}; input second moment in [{evx[0]:.3e}, {evx[-1]:.3e}]; "
        f"Rayleigh-Ritz on {len(X)} directions: mu <= {ritz[0]:.4e} (mu/L <= {ritz[0] / L:.2e})")

# ------------------------------------------------ 4. Lanczos, full reorthogonalization
if not args.skip_lanczos:
    v0 = unit(rng.standard_normal(n)) + (best if ritz is not None else 0)
    Q = np.zeros((args.kmax + 1, n))
    Q[0] = unit(v0)
    al, be, track = [], [], []
    tl = time.time()
    for j in range(args.kmax):
        w = mv(Q[j])
        a = Q[j] @ w
        w -= a * Q[j] + (be[-1] * Q[j - 1] if j else 0)
        for _ in range(2):
            w -= Q[: j + 1].T @ (Q[: j + 1] @ w)
        b = float(np.linalg.norm(w))
        al.append(a)
        be.append(b)
        Q[j + 1] = w / b
        if (j + 1) % args.check_every == 0 or j + 1 == args.kmax:
            th, S_ = eigh_tridiagonal(np.array(al), np.array(be[:-1]), select="i", select_range=(0, min(3, j)))
            res = np.abs(b * S_[-1])                                   # ||G y - theta y|| for each Ritz pair
            track.append({"k": j + 1, "theta": th.tolist(), "residual": res.tolist()})
            print(f"   Lanczos {j + 1:4d}: theta_1 = {th[0]:.4e} (residual {res[0]:.1e}), theta_2 = "
                  f"{th[1] if len(th) > 1 else float('nan'):.4e}  ({(time.time() - tl) / 60:.0f} min)", flush=True)
            if res[0] < args.ritz_tol * th[0]:
                break
    y = unit(Q[: j + 1].T @ S_[:, 0])
    Gy = mv(y)
    theta = float(y @ Gy)
    resid = float(np.linalg.norm(Gy - theta * y))
    verdict = ("above the float32 noise floor: mu is about theta" if theta > 10 * floor
               else "within 10x of the float32 noise floor: needs float64 products (cluster)")
    summary["lanczos"] = {"steps": j + 1, "theta": theta, "residual": resid, "noise_floor": floor,
                          "mu_over_L": theta / L, "verdict": verdict, "track": track}
    log(f"4. Lanczos after {j + 1} steps: smallest Ritz value {theta:.4e}, residual {resid:.1e}, "
        f"mu/L ~ {theta / L:.2e}; {verdict}")
    ritz_vec = y.astype(np.float32)

tag = re.sub(r"[^A-Za-z0-9]+", "-", args.param.replace(".weight", "")).strip("-")
outdir = Path(args.out) / (f"step{args.step:06d}_L{layer}_{tag}" + (f"_set{args.set}of{args.K}" if args.K > 0 else ""))
outdir.mkdir(parents=True, exist_ok=True)
if not args.skip_lanczos:
    np.save(outdir / "ritz_vector.npy", ritz_vec)
summary["products"] = mv_count["k"]
summary["seconds"] = time.time() - t0
(outdir / "summary.json").write_text(json.dumps(summary, indent=2))
log(f"saved {outdir / 'summary.json'} ({mv_count['k']} products, {mv_count['sec'] / 60:.0f} min in products)")

"""L_op of the unembedding (lm_head, V x d = 50,304 x 768, r = 768), which this run trains with Adam, not Muon: what
would Muon's geometry give there, against gradient descent and sign descent (Adam without averaging), on the same
block, windows and gradient? Products from cached hidden states (common.prox_hvp.make_matvec_lmhead). In order, each
saved to <out>/stepNNNNNN_lm-head/lmhead.json and skipped on a rerun:
  0. checks of the product: symmetry, and <X, G X> against common.prox_hvp.lmhead_quadratic_forms (separate code)
  1. lambda_max (power method; --init: warm start from an eigenvector of gd_l2/L/run_power.py)
  2. gradient g of the mean loss (central differences) and the best one-step decrease of the quadratic model along
     g, sign(g) and polar(g), (g^T s)^2 / (2 s^T G s): 3 products
  3. polar ascent from the top eigenvector, polar(g) and --random random starts: the lower bound on L_op
  4. rigorous upper bound L_op <= tr(A_c), from G <= I (x) A_c (muon_op/lmhead_bound.py), one pass over the tokens
  5. certificate on M = I (x) A_c as in muon_op/certificate.py: --lanczos_steps Lanczos steps on M^-1/2 G M^-1/2 and
     Kuczynski-Wozniakowski, L_op <= rho_M tr(A_c) with probability >= 1 - --kw_delta
  6. comparison: guaranteed decrease ||g||^2 / (2 L) in each geometry's dual norm (GD: Frobenius and lambda_max;
     sign: l1 and L_inf; Muon: nuclear and L_op), over the brackets, and the best one-step decreases of step 2.
     L_inf comes from --linf LO HI, else sign_linf/results/linf_bounds/stepNNNNNN/linf_bounds.json.
This compares one step on the quadratic model at one checkpoint, not training runs.

  python -m muon_op.lmhead --ckpt $W8/model_step000918.safetensors --step 918 --shard $VAL10 \
      --linf 4963.94 26931.56 --linf_rigorous 28973.87
  python -m muon_op.lmhead --ckpt $W8/model_step001530.safetensors --step 1530 --shard $VAL10 \
      --linf 6328 26892 --linf_rigorous 29480
"""
import json
import time
from pathlib import Path

import numpy as np
import torch

from common.power_method import kw_eps, lanczos_top, polar, polar_ascent, power_iteration
from muon_op.context import (CountedProduct, base_parser, check, exact_float32, finish, log, read_json, read_windows,
                             write_json)
from muon_op.lmhead_bound import diag_kron_whitened_op, identity_model, lmhead_factors, model_parts
from muon_op.polar_ascent import ascent_record


class LmHead:
    """lm_head's weights, the cached final hidden states of the windows, the product G x and the result record."""

    def __init__(self, args, record_name="lmhead.json", record_dir=None):
        from common.load import load_model
        from common.prox_hvp import cache_hidden, make_matvec_lmhead
        exact_float32()
        windows, self.targets, attn_blocksize = read_windows(args.shard, args.step, args.S, args.W)
        model = load_model(args.ckpt, bf16_embeddings=True)
        model.requires_grad_(False)
        self.Wt = model.lm_head.weight.detach().float()        # stored in bf16 by the checkpoint: float() is exact
        self.m, self.n = self.Wt.shape
        self.hs = cache_hidden(model, windows, attn_blocksize)
        del model
        torch.cuda.empty_cache()
        log(f"lm_head {self.m} x {self.n} (n = {self.m * self.n:,}, r = {min(self.m, self.n)}); {len(self.hs)} windows "
            f"x {args.S} tokens cached")
        self.outdir = Path(args.out) / f"step{args.step:06d}_lm-head"
        self.outdir.mkdir(parents=True, exist_ok=True)
        rdir = Path(record_dir) if record_dir else self.outdir                 # experimental records go elsewhere
        rdir.mkdir(parents=True, exist_ok=True)
        self.fjson = rdir / record_name
        self.rec = read_json(self.fjson) | {"config": vars(args), "shape": [int(self.m), int(self.n)]}
        raw = make_matvec_lmhead(self.Wt, self.hs)[0]
        self.mv = CountedProduct(lambda x: raw(np.asarray(x, dtype=np.float32)).astype(np.float64))

    def save(self):
        write_json(self.fjson, self.rec)


def check_product(lm, args):
    """Step 0: the product is symmetric and agrees with lmhead_quadratic_forms, which forms <X, G X> from the logits."""
    from common.prox_hvp import lmhead_quadratic_forms
    rec, (m, n) = lm.rec, (lm.m, lm.n)
    if "product_checks" not in rec:
        U_, V_ = np.random.default_rng([args.seed, 7]).standard_normal((2, m, n))
        GU, GV = lm.mv(U_.reshape(-1)), lm.mv(V_.reshape(-1))
        uGu, vGu, uGv = float(U_.reshape(-1) @ GU), float(V_.reshape(-1) @ GU), float(U_.reshape(-1) @ GV)
        q_u = lmhead_quadratic_forms(lm.Wt, lm.hs, lm.targets, torch.from_numpy(U_.astype(np.float32)).cuda(),
                                     args.chunk)[0]
        rec["product_checks"] = {"symmetry": abs(vGu - uGv) / abs(uGv), "quadratic_form_vs_separate_code":
                                 abs(uGu - q_u) / abs(q_u), "uGu": uGu, "uGu_separate": q_u}
        lm.save()
    pc = rec["product_checks"]
    rec["checks"] = [check("lm_head: product symmetric", pc["symmetry"] < 1e-5,
                           f"relative asymmetry {pc['symmetry']:.1e}"),
                     check("lm_head: <X, G X> = lmhead_quadratic_forms", pc["quadratic_form_vs_separate_code"] < 1e-5,
                           f"{pc['uGu']:.8e} vs {pc['uGu_separate']:.8e}")]


def top_eigenvector(lm, args):
    """Step 1: lambda_max and its eigenvector, checked against the gd_l2/L sweep when the windows are the same."""
    rec, nn = lm.rec, lm.m * lm.n
    if "power" in rec and (lm.outdir / "top_eigvec.npy").exists():
        v = np.load(lm.outdir / "top_eigvec.npy").astype(np.float64)
    else:
        log("lm_head: 1. top eigenvector of G (power method)")
        v0 = np.load(args.init).astype(np.float32).reshape(-1) if args.init else None
        hist, v = power_iteration(lambda x: lm.mv(x).astype(np.float32), nn, iters=100, tol=args.power_tol,
                                  seed=args.seed, v0=v0)
        np.save(lm.outdir / "top_eigvec.npy", v.astype(np.float32))
        rec["power"] = {"lambda_max": hist["lambda"][-1], "iterations": len(hist["lambda"]),
                        "rel_resid": hist["rel_resid"][-1], "init": args.init}
        lm.save()
    lmax = rec["power"]["lambda_max"]
    log(f"lm_head: lambda_max = {lmax:.6e}; so {lmax:.6e} <= L_op <= {min(lm.m, lm.n) * lmax:.6e}")
    sweep = sorted(Path("gd_l2/L/results/checkpoints").glob(f"step{args.step:06d}_lm-head_*.json"))
    if sweep and (args.S, args.W) == (4096, 128):                       # the sweep's windows
        ref = json.loads(sweep[-1].read_text())["config"]["lambda_max"]
        rec["checks"].append(check("lm_head: lambda_max = gd_l2/L sweep", abs(lmax - ref) <= 2e-3 * ref,
                                   f"{lmax:.6e} vs {ref:.6e} ({sweep[-1].name})"))
    return v, lmax


def gradient_steps(lm, args):
    """Step 2: the gradient and the best one-step decreases along g, sign(g) and polar(g)."""
    from common.prox_hvp import lmhead_loss_grad
    rec = lm.rec
    if "gradient" in rec and (lm.outdir / "grad.npy").exists():
        g = np.load(lm.outdir / "grad.npy").astype(np.float64)
    else:
        log("lm_head: 2. gradient on all windows")
        loss, gt = lmhead_loss_grad(lm.Wt, lm.hs, lm.targets, args.chunk, want_grad=True)
        g = gt.double().cpu().numpy()
        ng = float(np.linalg.norm(g))
        u = torch.from_numpy((g / ng).astype(np.float32)).cuda()
        h0 = 3e-3 / ng
        fds = []
        for h in (h0, h0 / 4):
            lp = lmhead_loss_grad(lm.Wt + h * u, lm.hs, lm.targets, args.chunk)[0]
            lm_ = lmhead_loss_grad(lm.Wt - h * u, lm.hs, lm.targets, args.chunk)[0]
            fds.append((lp - lm_) / (2 * h))
        sv = np.linalg.svd(g, compute_uv=False)
        dirs = {"gd": g, "sign": np.sign(g), "muon": polar(g)}
        dual = {"gd": ng ** 2, "sign": float(np.abs(g).sum()) ** 2, "muon": float(sv.sum()) ** 2}
        curv = {k: float(D.reshape(-1) @ lm.mv(D.reshape(-1))) for k, D in dirs.items()}
        # gd: (g^T g)^2 / (2 g^T G g); sign: (g^T sign g)^2 / (2 ...) = ||g||_1^2 / (2 ...); muon: ||g||_*^2 / (2 ...)
        rec["gradient"] = {"loss": loss, "fro": ng, "l1": float(np.abs(g).sum()), "nuclear": float(sv.sum()),
                           "op": float(sv[0]), "stable_rank": ng ** 2 / sv[0] ** 2,
                           "fd": fds, "fd_rel_errors": [abs(f - ng) / ng for f in fds],
                           "phi_n": dual["sign"] / ng ** 2, "phi_r": dual["muon"] / ng ** 2,
                           "curvature": curv, "dual_sq": dual,
                           "best_decrease": {k: dual[k] ** 2 / (2 * curv[k]) if k == "gd" else dual[k] / (2 * curv[k])
                                             for k in dirs}}
        np.save(lm.outdir / "grad.npy", g.astype(np.float32))
        lm.save()
    gr = rec["gradient"]
    rec["checks"].append(check("lm_head: gradient vs central difference", min(gr["fd_rel_errors"]) <= 1e-2,
                               "relative errors " + ", ".join(f"{e:.1e}" for e in gr["fd_rel_errors"])))
    log(f"lm_head: loss {gr['loss']:.6f}; |g|_F {gr['fro']:.4e}, |g|_1 {gr['l1']:.4e}, |g|_* {gr['nuclear']:.4e}; "
        f"phi n = {gr['phi_n']:.4e}, phi r = {gr['phi_r']:.4e}")
    return g


def lower_bound(lm, args, v, g, lmax):
    """Step 3: polar ascent from the top eigenvector, polar(g) and random starts."""
    rec, (m, n) = lm.rec, (lm.m, lm.n)
    rec.setdefault("runs", {})
    rng = np.random.default_rng([args.seed, 11])
    starts = {"top eigenvector": v.reshape(m, n), "polar(g)": polar(g)}
    starts |= {f"random {i}": rng.standard_normal((m, n)) for i in range(args.random)}
    for sname, Q0 in starts.items():
        if sname in rec["runs"]:
            continue
        log(f"lm_head: 3. polar ascent from {sname}")
        ts = time.time()
        res = polar_ascent(lm.mv, Q0, (m, n), iters=args.iters, tol=args.tol, log=log)
        best_before = max((r_["value"] for r_ in rec["runs"].values()), default=-np.inf)
        rec["runs"][sname] = ascent_record(res, args.tol, (time.time() - ts) / 60)
        if res["value"] > best_before:
            np.save(lm.outdir / "best_Q.npy", res["Q"].astype(np.float32))
            rec["best_start"] = sname
        lm.save()
        log(f"   {sname}: {res['values'][0]:.6e} -> {res['value']:.6e} in {res['products']} products, "
            f"gap {res['gap']:.1e}")
    lower = max(r_["value"] for r_ in rec["runs"].values())
    drop = max(r_["max_rel_drop"] for r_ in rec["runs"].values())
    rec["checks"] += [check("lm_head: eigenvector start >= lambda_max",
                            rec["runs"]["top eigenvector"]["start_value"] >= lmax * (1 - 1e-4),
                            f"{rec['runs']['top eigenvector']['start_value']:.6e} vs {lmax:.6e}"),
                      check("lm_head: polar ascent never decreases (beyond float32 rounding)", drop < 1e-5,
                            f"largest relative drop {drop:.1e}")]
    log(f"lm_head: L_op >= {lower:.6e} = {lower / lmax:.3f} lambda_max (best start '{rec['best_start']}')")
    return lower


def factors(lm, args):
    """The factors of lmhead_bound.lmhead_factors, cached in factors.npz (one pass over the tokens)."""
    ffac = lm.outdir / "factors.npz"
    if ffac.exists():
        return dict(np.load(ffac))
    log("lm_head: 4. factors A, A_c, b (one pass over the tokens)")
    fac = lmhead_factors(lm.Wt, lm.hs, args.chunk)
    np.savez(ffac, A=fac["A"], Ac=fac["Ac"], b=fac["b"], N=fac["N"], c_mean=fac["c_mean"])
    return fac


def rigorous_upper(lm, fac, lower, lmax):
    """Step 4: L_op <= tr(A_c)."""
    rec = lm.rec
    upper0 = float(np.trace(fac["Ac"]))
    rec["rigorous_upper"] = {"trace_Ac": upper0, "trace_A": float(np.trace(fac["A"])), "c_mean": float(fac["c_mean"]),
                             "lambda_max_Ac": float(np.linalg.eigvalsh(fac["Ac"])[-1])}
    lm.save()
    rec["checks"] += [check("lm_head: lambda_max <= lambda_max(A_c) (from G <= I (x) A_c)",
                            lmax <= rec["rigorous_upper"]["lambda_max_Ac"] * (1 + 1e-5),
                            f"{lmax:.6e} vs {rec['rigorous_upper']['lambda_max_Ac']:.6e}"),
                      check("lm_head: lower <= tr(A_c)", lower <= upper0 * (1 + 1e-5), f"{lower:.6e} vs {upper0:.6e}")]
    log(f"lm_head: L_op <= tr(A_c) = {upper0:.6e} = {upper0 / lmax:.2f} lambda_max (rigorous; mean c_t "
        f"{float(fac['c_mean']):.3f}, tr A = {np.trace(fac['A']):.4e})")
    return upper0


def certificate(lm, args, fac, lower, upper0):
    """Step 5: rho_M <= theta / (1 - eps) for M = I (x) A_c, so L_op <= rho_M L_op(M) with probability >= 1 - delta."""
    rec, (m, n), nn = lm.rec, (lm.m, lm.n), lm.m * lm.n
    bd, Ad = identity_model(fac)
    Qb = np.load(lm.outdir / "best_Q.npy").astype(np.float64)
    if "final" not in rec:
        sb, Am, Lm = model_parts(bd, Ad)
        op = diag_kron_whitened_op(lm.mv, sb, Am, (m, n))
        Y = (Qb / sb[:, None]) @ np.linalg.inv(Am)          # M^1/2 Q: <Y, op Y> / <Y, Y> = exact / model
        ry = float(Y.reshape(-1) @ op(Y.reshape(-1))) / float(np.sum(Y * Y))
        k = args.lanczos_steps
        log(f"lm_head: 5. {k} Lanczos steps on the whitened operator of M = I (x) A_c")
        ts = time.time()
        th, track, _ = lanczos_top(op, nn, k, np.random.default_rng([args.seed, 999]), log=log)
        eps = kw_eps(nn, k, args.kw_delta)
        rec["final"] = {"model": "identity", "steps": k, "theta": th, "track": track, "kw_eps": eps,
                        "kw_delta": args.kw_delta, "c_upper": th / (1 - eps), "model_L_op": Lm,
                        "upper": th / (1 - eps) * Lm, "whitening_rayleigh": ry,
                        "exact_over_model": lower / float(np.sum((bd[:, None] * Qb) * (Qb @ Ad))),
                        "minutes": (time.time() - ts) / 60}
        lm.save()
    fin = rec["final"]
    upper_p = min(fin["upper"], upper0)
    rec["checks"] += [check("lm_head: whitened operator at the best Q = exact / model there",
                            abs(fin["whitening_rayleigh"] - fin["exact_over_model"]) <= 1e-4 * fin["exact_over_model"],
                            f"{fin['whitening_rayleigh']:.8e} vs {fin['exact_over_model']:.8e}"),
                      check("lm_head: rho upper bound >= rho at the best Q", fin["c_upper"] >= fin["exact_over_model"],
                            f"{fin['c_upper']:.6e} vs {fin['exact_over_model']:.6e}"),
                      check("lm_head: probabilistic upper >= lower", upper_p >= lower, f"{upper_p:.6e} vs {lower:.6e}")]
    log(f"lm_head: {lower:.4e} <= L_op <= {upper_p:.4e} (probability >= {1 - args.kw_delta:g}; rho <= "
        f"{fin['c_upper']:.4e}); rigorous L_op <= {upper0:.4e}")
    return upper_p


def linf_bracket(args):
    """(lower, upper, rigorous upper, source) of L_inf at this step: --linf, else the sign_linf results."""
    if args.linf:
        return (*args.linf, args.linf_rigorous or args.linf[1], "--linf")
    fl = Path("sign_linf/results/linf_bounds") / f"step{args.step:06d}" / "linf_bounds.json"
    assert fl.exists(), f"no L_inf bracket for step {args.step}: pass --linf LO HI (no {fl})"
    jl = json.loads(fl.read_text())
    return jl["lower_bound"]["value"], jl["upper_bound"], jl["structural_bound"], str(fl)


def compare(lm, args, lmax, lower, upper_p, upper0):
    """Step 6: guaranteed and best one-step decreases of GD, sign descent and Muon on this block and gradient."""
    rec, gr = lm.rec, lm.rec["gradient"]
    lin_lo, lin_hi, lin_rig, lin_src = linf_bracket(args)
    brk = {"gd": (lmax, lmax, lmax), "sign": (lin_lo, lin_hi, lin_rig), "muon": (lower, upper_p, upper0)}
    dual = gr["dual_sq"]
    gd_g = dual["gd"] / (2 * lmax)
    cmp_ = {}
    for k_, (lo, hi, rig) in brk.items():
        cmp_[k_] = {"L_lower": lo, "L_upper": hi, "L_upper_rigorous": rig, "dual_sq": dual[k_],
                    "guaranteed": [dual[k_] / (2 * hi), dual[k_] / (2 * lo)],
                    "guaranteed_rigorous_low": dual[k_] / (2 * rig),
                    "guaranteed_over_gd": [dual[k_] / (2 * hi) / gd_g, dual[k_] / (2 * lo) / gd_g],
                    "best_decrease": gr["best_decrease"][k_],
                    "best_over_gd": gr["best_decrease"][k_] / gr["best_decrease"]["gd"]}
    ms, sg = cmp_["muon"], cmp_["sign"]
    ratio_g = [ms["guaranteed"][0] / sg["guaranteed"][1], ms["guaranteed"][1] / sg["guaranteed"][0]]
    ratio_b = ms["best_decrease"] / sg["best_decrease"]
    if ratio_g[1] < 1:
        verdict = "Muon's guaranteed decrease is below sign descent's for every value in both brackets"
    elif ratio_g[0] > 1:
        verdict = "Muon's guaranteed decrease is above sign descent's for every value in both brackets"
    else:
        verdict = "the brackets overlap: the guarantees do not decide between Muon and sign descent"
    rec["comparison"] = {"linf_source": lin_src, "methods": cmp_, "muon_over_sign_guaranteed": ratio_g,
                         "muon_over_sign_best": ratio_b, "verdict_guaranteed": verdict}
    print(f"\nlm_head, step {args.step}: one step on the quadratic model, same block, same gradient "
          f"(L_inf from {lin_src})")
    print(f"{'method':<22} {'norm':<10} {'constant L':>24} {'L / lambda_max':>17} {'dual^2 / |g|_F^2':>17} "
          f"{'guaranteed / GD':>17} {'best step / GD':>15}")
    names = {"gd": ("GD", "l2"), "sign": ("sign descent (Adam)", "l_inf"), "muon": ("Muon", "operator")}
    for k_, c_ in cmp_.items():
        Ls = f"{c_['L_lower']:.4e}" if k_ == "gd" else f"[{c_['L_lower']:.4e}, {c_['L_upper']:.4e}]"
        Lr = "1" if k_ == "gd" else f"{c_['L_lower'] / lmax:.1f} - {c_['L_upper'] / lmax:.1f}"
        gg = "1" if k_ == "gd" else f"{c_['guaranteed_over_gd'][0]:.3g} - {c_['guaranteed_over_gd'][1]:.3g}"
        print(f"{names[k_][0]:<22} {names[k_][1]:<10} {Ls:>24} {Lr:>17} {c_['dual_sq'] / dual['gd']:17.4g} "
              f"{gg:>17} {c_['best_over_gd']:15.3g}")
    print(f"Muon / sign descent: guaranteed decrease {ratio_g[0]:.3g} - {ratio_g[1]:.3g}, best step {ratio_b:.3g}")
    print(f"-> {verdict}")
    print(f"(upper ends of L hold with probability >= {1 - args.kw_delta:g}; rigorous: L_op <= {upper0:.4e}, "
          f"L_inf <= {lin_rig:.4e})")


def lmhead_parser(description):
    p = base_parser(description)
    p.add_argument("--random", type=int, default=2, help="random starts of polar ascent")
    p.add_argument("--iters", type=int, default=30, help="maximum polar steps per start (one product each)")
    p.add_argument("--tol", type=float, default=1e-4, help="stop a start when its gap is below this")
    p.add_argument("--power_tol", type=float, default=1e-3, help="power method tolerance (relative residual)")
    p.add_argument("--init", default=None, help="warm start of the power method (an *_eigvec.npy of run_power.py)")
    p.add_argument("--lanczos_steps", type=int, default=60, help="Lanczos steps of the final certificate")
    p.add_argument("--kw_delta", type=float, default=1e-3, help="failure probability of the KW bound")
    p.add_argument("--chunk", type=int, default=1024, help="tokens per chunk in the passes over the hidden states")
    return p


def main():
    p = lmhead_parser("L_op of the unembedding, and the one-step comparison of GD, sign descent and Muon")
    p.add_argument("--linf", type=float, nargs=2, default=None, metavar=("LO", "HI"),
                   help="bracket on L_inf of lm_head at this step (default: from sign_linf/results/linf_bounds)")
    p.add_argument("--linf_rigorous", type=float, default=None, help="rigorous upper bound on L_inf, if HI is not")
    args = p.parse_args()
    lm = LmHead(args)
    check_product(lm, args)
    v, lmax = top_eigenvector(lm, args)
    g = gradient_steps(lm, args)
    lower = lower_bound(lm, args, v, g, lmax)
    fac = factors(lm, args)
    upper0 = rigorous_upper(lm, fac, lower, lmax)
    upper_p = certificate(lm, args, fac, lower, upper0)
    compare(lm, args, lmax, lower, upper_p, upper0)
    lm.rec |= {"lower": lower, "upper": upper_p, "upper_rigorous": upper0, "lambda_max": lmax,
               "products": lm.rec.get("products", 0) + lm.mv.k,
               "product_minutes": lm.rec.get("product_minutes", 0) + lm.mv.sec / 60, "done": True}
    lm.save()
    finish()


if __name__ == "__main__":
    main()

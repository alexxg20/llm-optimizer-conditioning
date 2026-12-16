"""Phase 1: lower bounds on L_op = max <D, G D> over ||D||_op <= 1 by polar ascent, for each matrix of a block.

Muon's step (without momentum, exact polar factor) is -eta s polar(g), s = max(1, m/n)^1/2, so its norm is the
operator norm ||D||_op = sigma_max(D) and L_op is the smoothness constant in it. The ball is not an ellipsoid, so
L_op is not an eigenvalue: lambda_max(G) <= L_op <= min(m, n) lambda_max(G), and we bracket it. Per matrix:
  1. top eigenvector of G (float32 power method), saved as top_eigvec.npy
  2. gradient g of the loss on these windows (checked by central differences on 4 windows), and the best one-step
     decreases of the quadratic model along g (gradient descent) and along polar(g) (Muon)
  3. polar ascent Q <- polar(G Q) (common.power_method.polar_ascent: <Q, G Q> never decreases) from the top
     eigenvector, from polar(g) and from --random random starts, until the gap (||G Q||_* - <Q, G Q>) / <Q, G Q>
     is below --tol or after --iters steps. Every iterate is a lower bound; the best Q is saved as best_Q.npy.
Results: full.json per matrix. Products are float32 (relative error ~1e-6), so drops below ~1e-6 are rounding.

  python -m muon_op.polar_ascent --ckpt $W8/model_step001530.safetensors --step 1530 --shard $VAL10 [--layer 5]
"""
import time

import numpy as np
import torch

from common.power_method import polar, polar_ascent, power_iteration
from muon_op.context import (Block, CountedProduct, block_parser, check, finish, log, read_json, tag_of,
                             write_json)
from muon_op.losses import fd_check, loss_grad


def ascent_record(res, tol, minutes, keep_values=True):
    """The JSON record of one polar-ascent run (also used by Phase 2 and the unembedding)."""
    rec = {"value": res["value"], "start_value": res["values"][0], "products": res["products"], "gap": res["gap"],
           "converged": bool(res["gap"] < tol), "max_rel_drop": res["max_rel_drop"]}
    if keep_values:
        rec["values"] = res["values"]
    return rec | {"minutes": minutes}


def lower_bound(block, args, pi, name):
    """Steps 1-3 for one matrix; returns its finished record."""
    m, n = block.shape(name)
    nn, r, tag = m * n, min(m, n), tag_of(name)
    outdir = block.result_dir(name)
    fjson = outdir / "full.json"
    rec = read_json(fjson)
    if rec.get("done"):
        log(f"{name}: done before ({fjson}), skipped")
        return rec
    rec |= {"config": vars(args), "param": f"transformer.h.{block.layer}.{name}", "shape": [m, n]}
    rec.setdefault("runs", {})
    mv = CountedProduct(block.make_mv([name])[0], len(block.windows), report_first=True)

    # 1. top eigenvector
    if "power" in rec and (outdir / "top_eigvec.npy").exists():
        v = np.load(outdir / "top_eigvec.npy").astype(np.float64)
    else:
        log(f"{name} ({m} x {n}): 1. top eigenvector of G (power method)")
        hist, v = power_iteration(mv, nn, iters=100, tol=args.power_tol, seed=args.seed)
        np.save(outdir / "top_eigvec.npy", v.astype(np.float32))
        rec["power"] = {"lambda_max": hist["lambda"][-1], "iterations": len(hist["lambda"]),
                        "rel_resid": hist["rel_resid"][-1]}
        write_json(fjson, rec)
    lmax = rec["power"]["lambda_max"]
    log(f"{name}: lambda_max = {lmax:.6e}; so {lmax:.6e} <= L_op <= {r * lmax:.6e} (r = {r})")

    # 2. gradient and the one-step numbers of gradient descent
    if "gradient" in rec and (outdir / "grad.npy").exists():
        g = np.load(outdir / "grad.npy").astype(np.float64)
    else:
        log(f"{name}: 2. gradient on all windows, checked by a central difference on 4")
        loss, g = loss_grad(block, name, block.params[name].detach(), range(len(block.windows)), True)
        fd_chk = fd_check(block, name, tag)
        gGg = float(g.reshape(-1) @ mv(g.reshape(-1)))
        sv = np.linalg.svd(g, compute_uv=False)
        f2 = float(sv @ sv)
        rec["gradient"] = {"loss": loss, "fro": f2 ** 0.5, "nuclear": float(sv.sum()), "op": float(sv[0]),
                           "stable_rank": f2 / sv[0] ** 2, "fd_check": fd_chk,
                           "gd_curvature_along_g": gGg / f2, "gd_best_decrease": f2 ** 2 / (2 * gGg),
                           "gd_guaranteed_decrease": f2 / (2 * lmax)}
        np.save(outdir / "grad.npy", g.astype(np.float32))
        write_json(fjson, rec)
    gr = rec["gradient"]
    log(f"{name}: loss {gr['loss']:.6f}; |g|_F {gr['fro']:.4e}, |g|_* {gr['nuclear']:.4e}, |g|_op {gr['op']:.4e}; "
        f"GD: curvature along g {gr['gd_curvature_along_g']:.4e}, best decrease {gr['gd_best_decrease']:.4e}")

    # 3. polar ascent from each start
    rng = np.random.default_rng([args.seed, pi])
    starts = {"top eigenvector": v.reshape(m, n), "polar(g)": polar(g)}
    starts |= {f"random {i}": rng.standard_normal((m, n)) for i in range(args.random)}
    for sname, Q0 in starts.items():
        if sname in rec["runs"]:
            continue
        log(f"{name}: 3. polar ascent from {sname}")
        ts = time.time()
        res = polar_ascent(mv, Q0, (m, n), iters=args.iters, tol=args.tol, log=log)
        best_before = max((r_["value"] for r_ in rec["runs"].values()), default=-np.inf)
        rec["runs"][sname] = ascent_record(res, args.tol, (time.time() - ts) / 60)
        if res["value"] > best_before:
            np.save(outdir / "best_Q.npy", res["Q"].astype(np.float32))
            rec["best_start"] = sname
        write_json(fjson, rec)
        log(f"   {sname}: {res['values'][0]:.6e} -> {res['value']:.6e} in {res['products']} products, "
            f"gap {res['gap']:.1e}")

    # the bound, Muon's one-step numbers and the checks
    vals = {k: r_["value"] for k, r_ in rec["runs"].items()}
    lower = max(vals.values())
    q_g = rec["runs"]["polar(g)"]["start_value"]                              # <polar(g), G polar(g)>
    rec["muon_step"] = {"curvature_along_polar_g": q_g, "best_decrease": gr["nuclear"] ** 2 / (2 * q_g),
                        "guaranteed_decrease_at_most": gr["nuclear"] ** 2 / (2 * lower)}
    rec |= {"lower": lower, "lower_over_lambda_max": lower / lmax, "trivial_upper": r * lmax,
            "agreeing_starts": int(sum(x >= lower * (1 - 1e-3) for x in vals.values())), "starts": len(vals)}
    drop = max(r_["max_rel_drop"] for r_ in rec["runs"].values())
    ev_start = rec["runs"]["top eigenvector"]["start_value"]
    rec["checks"] = [
        check(f"{tag}: eigenvector start >= lambda_max", ev_start >= lmax * (1 - 1e-4),
              f"{ev_start:.6e} vs {lmax:.6e}"),
        check(f"{tag}: lower <= r lambda_max", lower <= r * lmax, f"{lower:.6e} vs {r * lmax:.6e}"),
        check(f"{tag}: polar ascent never decreases (beyond float32 rounding)", drop < 1e-5,
              f"largest relative drop {drop:.1e}")]
    rec |= {"products": rec.get("products", 0) + mv.k,
            "product_minutes": rec.get("product_minutes", 0) + mv.sec / 60, "done": True}
    write_json(fjson, rec)
    log(f"{name}: L_op >= {lower:.6e} = {lower / lmax:.4f} lambda_max (best start '{rec['best_start']}', "
        f"{rec['agreeing_starts']}/{len(vals)} starts within 0.1%); Muon: curvature along polar(g) {q_g:.4e}, "
        f"best decrease {rec['muon_step']['best_decrease']:.4e}")
    return rec


def print_table(table):
    print(f"\n{'matrix':<20} {'shape':>11} {'lambda_max':>11} {'L_op >=':>11} {'/lam_max':>9} {'agree':>6} "
          f"{'q(polar g)':>11} {'GD best':>10} {'Muon best':>10} {'products':>8}")
    for rec in table:
        gr, ms = rec["gradient"], rec["muon_step"]
        print(f"{rec['param'].split('.', 3)[-1]:<20} {'x'.join(map(str, rec['shape'])):>11} "
              f"{rec['power']['lambda_max']:11.4e} {rec['lower']:11.4e} {rec['lower_over_lambda_max']:9.4f} "
              f"{rec['agreeing_starts']:>3}/{rec['starts']:<2} {ms['curvature_along_polar_g']:11.4e} "
              f"{gr['gd_best_decrease']:10.3e} {ms['best_decrease']:10.3e} {rec['products']:>8}")


def main():
    p = block_parser("Phase 1: lower bounds on L_op by polar ascent")
    p.add_argument("--random", type=int, default=2, help="random starts of polar ascent")
    p.add_argument("--iters", type=int, default=30, help="maximum polar steps per start (one product each)")
    p.add_argument("--tol", type=float, default=1e-4, help="stop a start when its gap is below this")
    p.add_argument("--power_tol", type=float, default=1e-3, help="power method tolerance (relative residual)")
    args = p.parse_args()
    block = Block(args)
    table = []
    for pi, name in enumerate(args.params):
        table.append(lower_bound(block, args, pi, name))
        torch.cuda.empty_cache()
    print_table(table)
    finish()


if __name__ == "__main__":
    main()

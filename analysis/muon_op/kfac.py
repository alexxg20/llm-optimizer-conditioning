"""Phase 2 (after Phase 1): the K-FAC model G ~ B (x) A of each matrix, and how well it fits the exact G.

K-FAC keeps only the t = t' terms of E[g^ g^^T] (muon_op/losses.py) and treats delta_t and x_t as independent:
B = mean_t delta_t delta_t^T (m x m, output gradients with targets sampled from the model, --samples per window) and
A = mean_t x_t x_t^T (n x n, the matrix's input). One sampled-target pass gives the factors of all matrices
(A.npy, B.npy) and checks the sampling against Phase 1's exact numbers: (1/S) E[<g^, D>^2] = <D, G D> at Phase 1's
top eigenvector, best Q and gradient. Then per matrix:
  - K-FAC's lambda_max and L_op = sum_i lambda_i(B) lambda_i(A) (common.power_method.kron_opnorm_max) against the
    exact ones, K-FAC's quadratic form at Phase 1's vectors, |cos| between the top eigenvectors
  - the exact curvature along K-FAC's top eigenvector u_B v_A^T (1 product)
  - polar ascent from K-FAC's maximiser U_B V_A^T, a further start for the lower bound (kfac_Q.npy if it improves)
Results: kfac.json per matrix. The factors are the model of the certificate (Phase 3, muon_op/certificate.py).

  python -m muon_op.kfac --ckpt $W8/model_step001530.safetensors --step 1530 --shard $VAL10 [--layer 5]
"""
import time

import numpy as np
import torch

from common.power_method import kron_maximiser, kron_opnorm_max, polar_ascent
from muon_op.context import (Block, CountedProduct, block_parser, check, finish, log, read_json, require_done, tag_of,
                             write_json)
from muon_op.directions import phase1_probes
from muon_op.losses import sample_pass
from muon_op.polar_ascent import ascent_record


def fit_factors(block, args, need, ph1, recs):
    """One sampled-target pass: A and B of every matrix in `need`, and the Monte Carlo check of the sampling."""
    log(f"kfac: one pass over {len(block.windows)} windows with {args.samples} sampled targets each, for "
        f"{len(need)} matrices")
    ts = time.time()
    dev = block.params[need[0]].device
    A_ = {nm: torch.zeros(block.shape(nm)[1], block.shape(nm)[1], dtype=torch.float64, device=dev) for nm in need}
    B_ = {nm: torch.zeros(block.shape(nm)[0], block.shape(nm)[0], dtype=torch.float64, device=dev) for nm in need}
    probes = {nm: {k: torch.from_numpy(D).to(dev) for k, (D, _) in phase1_probes(block, nm, ph1[nm]).items()}
              for nm in need}
    mc = {nm: {k: [] for k in probes[nm]} for nm in need}

    def consume(nm, xs, dl, s):
        if s == 0:                                                        # the input does not depend on the sample
            A_[nm] += xs.T @ xs
        B_[nm] += dl.T @ dl
        gh = dl.T @ xs                                                    # g^ of this window and sample, m x n
        for k, D in probes[nm].items():
            mc[nm][k].append(float((gh * D).sum()) ** 2 / xs.shape[0])

    ntok = sample_pass(block, need, args.samples, consume, "kfac", args.seed)
    for nm in need:
        d = block.result_dir(nm)
        np.save(d / "A.npy", (A_[nm] / ntok).cpu().numpy().astype(np.float32))
        np.save(d / "B.npy", (B_[nm] / (ntok * args.samples)).cpu().numpy().astype(np.float32))
        truth = phase1_probes(block, nm, ph1[nm])
        recs[nm]["factors"] = {"samples": args.samples, "windows": len(block.windows), "tokens": ntok,
                               "minutes": (time.time() - ts) / 60}
        recs[nm]["mc_check"] = {}
        for k, vals in mc[nm].items():
            vals = np.array(vals)
            est, se, t = float(vals.mean()), float(vals.std(ddof=1) / np.sqrt(len(vals))), truth[k][1]
            recs[nm]["mc_check"][k] = {"truth": t, "mc": est, "se": se, "ratio": est / t, "z": (est - t) / se}
        write_json(d / "kfac.json", recs[nm])
    A_.clear()  # free the tensors; `del` would unbind a name the nested function reads
    B_.clear()
    torch.cuda.empty_cache()
    log(f"kfac: factors saved ({(time.time() - ts) / 60:.1f} min)")


def assess(block, args, name, rec, r1):
    """The K-FAC model of one matrix against the exact G, and polar ascent from its maximiser."""
    m, n = block.shape(name)
    tag, d = tag_of(name), block.result_dir(name)
    fk = d / "kfac.json"
    lmax, lower1 = r1["power"]["lambda_max"], r1["lower"]
    log(f"{name} ({m} x {n}): K-FAC model against the exact G")
    for k, c in rec["mc_check"].items():
        rec.setdefault("checks", {})[f"mc {k}"] = check(
            f"{tag}: sampled-target estimate of <D, G D> at the {k} (unbiased for the exact G)",
            abs(c["z"]) <= 4, f"{c['mc']:.4e} +- {c['se']:.1e} vs exact {c['truth']:.4e} (ratio {c['ratio']:.3f}, "
                              f"{c['z']:+.1f} standard errors)")

    A = np.load(d / "A.npy").astype(np.float64)
    B = np.load(d / "B.npy").astype(np.float64)
    lA, VA = np.linalg.eigh(A)
    lB, UB = np.linalg.eigh(B)
    lA, VA, lB, UB = lA[::-1], VA[:, ::-1], lB[::-1], UB[:, ::-1]                 # decreasing
    kf_lmax, kf_lop = float(lB[0] * lA[0]), kron_opnorm_max(lB, lA)
    quad = lambda D: float(np.sum((B @ D) * (D @ A)))                            # <D, (B (x) A) D> = tr(B D A D^T)
    probes = phase1_probes(block, name, r1)
    atv = {k: {"exact": t, "kfac": quad(D), "kfac_over_exact": quad(D) / t} for k, (D, t) in probes.items()}
    v = probes["top eigenvector"][0]
    rec["model"] = {"lambda_max_A": float(lA[0]), "lambda_max_B": float(lB[0]),
                    "stable_rank_A": float(lA.sum() / lA[0]), "stable_rank_B": float(lB.sum() / lB[0]),
                    "kfac_lambda_max": kf_lmax, "kfac_lambda_max_over_exact": kf_lmax / lmax,
                    "kfac_L_op": kf_lop, "kfac_L_op_over_lambda_max": kf_lop / kf_lmax,
                    "exact_L_op_lower_over_lambda_max": lower1 / lmax,
                    "cos_top_eigvec": float(abs(UB[:, 0] @ v @ VA[:, 0])), "at_phase1_vectors": atv}
    write_json(fk, rec)
    log(f"   K-FAC lambda_max {kf_lmax:.4e} (exact {lmax:.4e}, ratio {kf_lmax / lmax:.3f}); K-FAC L_op {kf_lop:.4e} "
        f"= {kf_lop / kf_lmax:.3f} x its lambda_max (exact: L_op >= {lower1 / lmax:.3f} lambda_max)")
    log("   K-FAC / exact <D, G D>: " + ", ".join(f"{k} {c['kfac_over_exact']:.3f}" for k, c in atv.items())
        + f"; |cos| between the top eigenvectors {rec['model']['cos_top_eigvec']:.3f}")

    if "runs" in rec and "kfac" in rec["runs"]:
        log("   polar ascent from U_B V_A^T done before, skipped")
    else:
        mv = CountedProduct(block.make_mv([name])[0])
        ts = time.time()
        u1 = np.outer(UB[:, 0], VA[:, 0])
        q1 = float(u1.reshape(-1) @ mv(u1.reshape(-1)))
        rec["kfac_top_direction"] = {"exact_curvature": q1, "over_lambda_max": q1 / lmax}
        log(f"   exact curvature along K-FAC's top eigenvector u_B v_A^T: {q1:.4e} = {q1 / lmax:.3f} lambda_max")
        log(f"{name}: polar ascent from U_B V_A^T (K-FAC's maximiser)")
        res = polar_ascent(mv, kron_maximiser(B, A), (m, n), iters=args.iters, tol=args.tol, log=log)
        rec["runs"] = {"kfac": ascent_record(res, args.tol, (time.time() - ts) / 60)}
        rec["products"] = mv.k
        if res["value"] > lower1:
            np.save(d / "kfac_Q.npy", res["Q"].astype(np.float32))
        write_json(fk, rec)
        log(f"   U_B V_A^T: {res['values'][0]:.6e} -> {res['value']:.6e} in {res['products']} products, "
            f"gap {res['gap']:.1e}")
        torch.cuda.empty_cache()
    run = rec["runs"]["kfac"]
    rec["checks"]["drop"] = check(f"{tag}: polar ascent never decreases (beyond float32 rounding)",
                                  run["max_rel_drop"] < 1e-5, f"largest relative drop {run['max_rel_drop']:.1e}")
    rec["lower"] = max(lower1, run["value"])
    rec["improves_phase1"] = bool(run["value"] > lower1 * (1 + 1e-6))
    rec["done"] = True
    write_json(fk, rec)
    log(f"{name}: from U_B V_A^T {run['start_value']:.4e} (K-FAC predicts {kf_lop:.4e}) -> {run['value']:.4e}; "
        f"Phase 1 L_op >= {lower1:.4e}; now L_op >= {rec['lower']:.4e} = {rec['lower'] / lmax:.4f} lambda_max"
        + (" (new best, saved kfac_Q.npy)" if rec["improves_phase1"] else ""))


def print_table(block, args, ph1, recs):
    print(f"\n{'matrix':<20} {'lambda_max':>11} {'KFAC/exact':>10} {'L_op>=Ph1':>11} {'KFAC L_op':>11} "
          f"{'KFAC Lop/lam':>12} {'exact Lop/lam':>13} {'cos top':>8} {'KFAC start':>11} {'KFAC end':>11} "
          f"{'mc best Q':>10}")
    for name in args.params:
        rec, r1 = recs[name], ph1[name]
        mo, run = rec["model"], rec["runs"]["kfac"]
        print(f"{name:<20} {r1['power']['lambda_max']:11.4e} {mo['kfac_lambda_max_over_exact']:10.3f} "
              f"{r1['lower']:11.4e} {mo['kfac_L_op']:11.4e} {mo['kfac_L_op_over_lambda_max']:12.3f} "
              f"{rec['lower'] / r1['power']['lambda_max']:13.3f} "
              f"{mo['cos_top_eigvec']:8.3f} {run['start_value']:11.4e} {run['value']:11.4e} "
              f"{rec['mc_check']['best Q']['ratio']:10.3f}")


def main():
    p = block_parser("Phase 2: K-FAC factors and their fit to the exact G")
    p.add_argument("--samples", type=int, default=4, help="sampled targets per window")
    p.add_argument("--iters", type=int, default=30, help="maximum polar steps from K-FAC's maximiser")
    p.add_argument("--tol", type=float, default=1e-4, help="stop polar ascent when its gap is below this")
    args = p.parse_args()
    block = Block(args)
    ph1 = {nm: require_done(block.result_dir(nm) / "full.json", "muon_op.polar_ascent") for nm in args.params}
    recs = {nm: read_json(block.result_dir(nm) / "kfac.json") for nm in args.params}
    need = [nm for nm in args.params if not ("factors" in recs[nm] and (block.result_dir(nm) / "A.npy").exists()
                                             and (block.result_dir(nm) / "B.npy").exists())]
    if need:
        fit_factors(block, args, need, ph1, recs)
    for name in args.params:
        assess(block, args, name, recs[name], ph1[name])
    print_table(block, args, ph1, recs)
    finish()


if __name__ == "__main__":
    main()

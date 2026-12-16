"""EXPERIMENTAL, not used in the report. Phase 2b (after muon_op.kfac): refit B, A as the nearest Kronecker product of
the exact G, min ||G - B (x) A||_F (Van Loan & Pitsianis), without forming G.

(B, A) is the top singular pair of the rearrangement R(G), found by power iteration
    B <- R(A) / ||A||_F^2,   A <- R^T(B) / ||B||_F^2,   R(A) = mean_w (1/S) E[g^ A g^^T],   R^T(B) = ... E[g^^T B g^]
(for rank one G = vec(X) vec(X)^T: R(A) = X A X^T), one sampled-target pass per iteration, starting from K-FAC.
Two unbiased estimators from the sampled-target gradients (muon_op/losses.py):
  window: g^ A g^^T per window and sample; keeps the cross-token terms (needed for c_k, c_v: the key and value of
          token t are read by every later token)
  token:  sum_t (x_t^T A x_t) delta_t delta_t^T; exact where the output at t only reaches the loss at t (c_q,
          attn.c_proj, c_fc, mlp.c_proj of the last block: there the cross terms have mean zero), lower variance
Unlike K-FAC it keeps the dependence between delta_t and x_t. Both updates preserve PSD-ness. The targets are the same
in every pass, so this is power iteration on one fixed Monte Carlo estimate of G. Then K-FAC and the refit against the
exact G at every direction whose <D, G D> is known (2 new products per matrix), and a preview of Phase 3: the floor
on the certificate each pair can give, per damping. Results: nkp.json, A_nkp.npy, B_nkp.npy.

  python -m muon_op.experimental.nkp_refit --ckpt $W8/model_step001530.safetensors --step 1530 --shard $VAL10
"""
import time

import numpy as np
import torch

from common.power_method import kron_maximiser, kron_opnorm_max
from muon_op.context import Block, block_parser, check, finish, log, read_json, require_done, tag_of, write_json
from muon_op.directions import phase1_probes
from muon_op.losses import sample_pass

LOCAL_LAST_BLOCK = {"attn.c_q.weight", "attn.c_proj.weight", "mlp.c_fc.weight", "mlp.c_proj.weight"}
PREVIEW_DAMPINGS = [0.0, 1e-4, 1e-3, 1e-2, 1e-1]


def estimator_of(block, args, name):
    """'token' for the matrices of the last block whose output at t reaches the loss only through t, else 'window'."""
    if args.nkp_estimator != "auto":
        return args.nkp_estimator
    return "token" if block.last and name in LOCAL_LAST_BLOCK else "window"


def add_sampling_args(p):
    p.add_argument("--samples", type=int, default=4, help="sampled targets per window (as for K-FAC)")
    p.add_argument("--nkp_samples", type=int, default=None, help="sampled targets per window (default --samples)")
    p.add_argument("--nkp_estimator", choices=["auto", "token", "window"], default="auto",
                   help="auto: token for c_q, attn.c_proj, c_fc, mlp.c_proj of the last block; window otherwise")
    return p


def fit(block, args, recs):
    """Power iteration on the rearranged G, one sampled pass per iteration, for every matrix not yet fitted."""
    samples = args.nkp_samples or args.samples
    dev = block.params[args.params[0]].device
    to_t = lambda a: torch.from_numpy(np.asarray(a, dtype=np.float64)).to(dev)
    cur = {}
    for nm in args.params:
        e = block.exp_dir(nm)
        resume = bool(recs[nm].get("iterations")) and (e / "A_nkp.npy").exists()   # resume, else start from K-FAC
        d, src = (e, "_nkp") if resume else (block.result_dir(nm), "")
        cur[nm] = (to_t(np.load(d / f"B{src}.npy")), to_t(np.load(d / f"A{src}.npy")))
        recs[nm].setdefault("iterations", [])
        recs[nm] |= {"estimator": estimator_of(block, args, nm), "samples": samples}
    need = [nm for nm in args.params if not recs[nm].get("fit_done")]
    if need:
        log(f"nkp: power iteration on the rearranged G for {len(need)} matrices, {samples} sampled targets per "
            f"window ({', '.join(f'{tag_of(nm)} {estimator_of(block, args, nm)}' for nm in need)})")
    while need:
        RA = {nm: torch.zeros_like(cur[nm][0]) for nm in need}
        RtB = {nm: torch.zeros_like(cur[nm][1]) for nm in need}

        def consume(nm, xs, dl, s):
            B, A = cur[nm]
            if estimator_of(block, args, nm) == "token":
                w = ((xs @ A) * xs).sum(1)                                    # x_t^T A x_t
                u = ((dl @ B) * dl).sum(1)                                    # delta_t^T B delta_t
                RA[nm] += (dl * w[:, None]).T @ dl
                RtB[nm] += (xs * u[:, None]).T @ xs
            else:
                gh = dl.T @ xs
                RA[nm] += gh @ A @ gh.T
                RtB[nm] += gh.T @ B @ gh

        ts = time.time()
        ntok = sample_pass(block, need, samples, consume, f"nkp pass {len(recs[need[0]]['iterations']) + 1}",
                           args.seed)
        for nm in list(need):
            B, A = cur[nm]
            RA_, RtB_ = RA[nm] / (ntok * samples), RtB[nm] / (ntok * samples)  # mean over windows, samples, tokens/S
            # singular value estimate <B, R(A)> / (||B|| ||A||) = <B (x) A, G> / ||B (x) A||; the new directions are
            # R(A) and R^T(B), normalised, each factor carrying sqrt(sigma) (updating both from the old pair without
            # this makes the scale alternate between two values from pass to pass)
            sig = float((B * RA_).sum() / (torch.linalg.norm(B) * torch.linalg.norm(A)))
            Bn, An = (RA_ + RA_.T) / 2, (RtB_ + RtB_.T) / 2
            Bn, An = Bn * (sig ** 0.5 / torch.linalg.norm(Bn)), An * (sig ** 0.5 / torch.linalg.norm(An))
            nB, nA, nB0, nA0 = [float(torch.linalg.norm(t_)) for t_ in (Bn, An, B, A)]
            inner = float((Bn * B).sum() * (An * A).sum())
            change = max(nB ** 2 * nA ** 2 + nB0 ** 2 * nA0 ** 2 - 2 * inner, 0.0) ** 0.5 / (nB * nA)
            lam = float(torch.linalg.eigvalsh(Bn)[-1] * torch.linalg.eigvalsh(An)[-1])
            recs[nm]["iterations"].append({"change": change, "sigma": sig, "lambda_max_model": lam,
                                           "minutes": (time.time() - ts) / 60})
            cur[nm] = (Bn, An)
            d = block.exp_dir(nm)
            np.save(d / "B_nkp.npy", Bn.cpu().numpy())
            np.save(d / "A_nkp.npy", An.cpu().numpy())
            k = len(recs[nm]["iterations"])
            if change < args.nkp_tol or k >= args.nkp_iters:
                recs[nm] |= {"fit_done": True, "converged": bool(change < args.nkp_tol)}
                need.remove(nm)
            write_json(d / "nkp.json", recs[nm])
            log(f"   {nm}: iteration {k}: change of B (x) A {change:.2e}, ||B (x) A||_F {nB * nA:.4e}, "
                f"lambda_max {lam:.4e}" + ("  (converged)" if change < args.nkp_tol else
                                           "  (out of iterations)" if k >= args.nkp_iters else ""))
        del RA, RtB
        torch.cuda.empty_cache()


def assess(B, A, probes, lmax, lower1):
    """A factor pair against the exact G: lambda_max, top eigenvector, model / exact at known directions, model L_op;
    and the Phase 3 preview: certificate >= max_D (exact / model) x model L_op, per damping."""
    lA, VA = np.linalg.eigh(A)
    lB, UB = np.linalg.eigh(B)
    lA, VA, lB, UB = lA[::-1], VA[:, ::-1], lB[::-1], UB[:, ::-1]
    out = {"lambda_max": float(lB[0] * lA[0]), "lambda_max_over_exact": float(lB[0] * lA[0] / lmax),
           "L_op": kron_opnorm_max(lB, lA), "min_eig_A_rel": float(lA[-1] / lA[0]),
           "min_eig_B_rel": float(lB[-1] / lB[0]), "stable_rank_A": float(lA.sum() / lA[0]),
           "stable_rank_B": float(lB.sum() / lB[0]),
           "cos_top_eigvec": float(abs(UB[:, 0] @ probes["top eigenvector"][0] @ VA[:, 0]))}
    out["L_op_over_lambda_max"] = out["L_op"] / out["lambda_max"]
    out["model_over_exact"] = {k: float(np.sum((B @ D) * (D @ A)) / t) for k, (D, t) in probes.items()}
    prev = {}
    for dmp in PREVIEW_DAMPINGS:
        Bd, Ad = B + dmp * lB[0] * np.eye(len(B)), A + dmp * lA[0] * np.eye(len(A))
        c_lo = max(t / float(np.sum((Bd @ D) * (D @ Ad))) for D, t in probes.values())
        Lm = kron_opnorm_max(lB + dmp * lB[0], lA + dmp * lA[0])
        prev[f"{dmp:g}"] = {"c_at_least": c_lo, "model_L_op": Lm, "certificate_at_least": c_lo * Lm,
                            "over_lower": c_lo * Lm / lower1}
    out["certificate_preview"] = prev
    best = min(prev, key=lambda k_: prev[k_]["certificate_at_least"])
    out["best_preview"] = {"damping": float(best), **prev[best]}
    return out, UB, VA


def compare(block, args, name, rec, r1, k1):
    """K-FAC and the refit of one matrix against the exact G (2 products: the refit's own top directions)."""
    m, n = block.shape(name)
    tag, d, e = tag_of(name), block.result_dir(name), block.exp_dir(name)
    fn = e / "nkp.json"
    lmax, lower1 = r1["power"]["lambda_max"], r1["lower"]
    probes = phase1_probes(block, name, r1)
    Bk, Ak = np.load(d / "B.npy").astype(np.float64), np.load(d / "A.npy").astype(np.float64)
    _, UBk, VAk = assess(Bk, Ak, probes, lmax, lower1)
    probes["K-FAC maximiser"] = (kron_maximiser(Bk, Ak), k1["runs"]["kfac"]["start_value"])
    probes["K-FAC top eigenvector"] = (np.outer(UBk[:, 0], VAk[:, 0]), k1["kfac_top_direction"]["exact_curvature"])
    Bn, An = np.load(e / "B_nkp.npy"), np.load(e / "A_nkp.npy")
    _, UB_ = np.linalg.eigh(Bn)
    _, VA_ = np.linalg.eigh(An)
    mv = None
    for key in ("refit top eigenvector", "refit maximiser"):
        if key not in rec.get("exact", {}):
            if mv is None:
                mv = block.make_mv([name])[0]
            D = np.outer(UB_[:, -1], VA_[:, -1]) if key == "refit top eigenvector" else kron_maximiser(Bn, An)
            rec.setdefault("exact", {})[key] = float(D.reshape(-1) @ mv(D.reshape(-1)))
            write_json(fn, rec)
    mv = None
    torch.cuda.empty_cache()
    probes["refit top eigenvector"] = (np.outer(UB_[:, -1], VA_[:, -1]), rec["exact"]["refit top eigenvector"])
    probes["refit maximiser"] = (kron_maximiser(Bn, An), rec["exact"]["refit maximiser"])
    rec["kfac"], _, _ = assess(Bk, Ak, probes, lmax, lower1)
    rec["refit"], _, _ = assess(Bn, An, probes, lmax, lower1)
    rec["exact_known"] = {k: t for k, (D, t) in probes.items()}
    mins = [float(np.linalg.eigvalsh(Bn)[0] / np.linalg.eigvalsh(Bn)[-1]),
            float(np.linalg.eigvalsh(An)[0] / np.linalg.eigvalsh(An)[-1])]
    rec["checks"] = {"psd": check(f"{tag}: refit B and A are PSD", min(mins) > -1e-6,
                                  f"smallest eigenvalue / largest: B {mins[0]:.1e}, A {mins[1]:.1e}"),
                     "fit": check(f"{tag}: refit iteration converged (change < {args.nkp_tol:g})",
                                  rec.get("converged", False),
                                  f"last change {rec['iterations'][-1]['change']:.1e} after "
                                  f"{len(rec['iterations'])} iterations")}
    rec["done"] = True
    write_json(fn, rec)
    kq, nq = rec["kfac"], rec["refit"]
    log(f"{name} ({m} x {n}), {rec['estimator']} estimator, {len(rec['iterations'])} iterations")
    log(f"   lambda_max / exact: K-FAC {kq['lambda_max_over_exact']:.3f}, refit {nq['lambda_max_over_exact']:.3f}; "
        f"|cos| top eigenvectors: K-FAC {kq['cos_top_eigvec']:.3f}, refit {nq['cos_top_eigvec']:.3f}")
    log("   model / exact <D, G D>:  " + "; ".join(
        f"{k} {kq['model_over_exact'][k]:.3f} -> {nq['model_over_exact'][k]:.3f}" for k in probes))
    for lab, q in (("K-FAC", kq), ("refit", nq)):
        log(f"   Phase 3 preview, {lab}: certificate >= " + ", ".join(
            f"{v['over_lower']:.2f} (damp {k})" for k, v in q["certificate_preview"].items()) + "  x lower bound")


def main():
    p = add_sampling_args(block_parser("EXPERIMENTAL Phase 2b: nearest Kronecker product of the exact G"))
    p.add_argument("--nkp_iters", type=int, default=15, help="maximum power iterations (one sampled pass each)")
    p.add_argument("--nkp_tol", type=float, default=1e-3, help="stop when B (x) A changes less than this (relative)")
    args = p.parse_args()
    block = Block(args)
    ph1 = {nm: require_done(block.result_dir(nm) / "full.json", "muon_op.polar_ascent") for nm in args.params}
    kf = {nm: require_done(block.result_dir(nm) / "kfac.json", "muon_op.kfac") for nm in args.params}
    recs = {nm: read_json(block.exp_dir(nm) / "nkp.json") for nm in args.params}
    fit(block, args, recs)
    for name in args.params:
        compare(block, args, name, recs[name], ph1[name], kf[name])
    print(f"\n{'matrix':<20} {'est':>6} {'it':>3} {'lam/exact':>15} {'cos top':>13} {'best Q m/e':>13} "
          f"{'Lop/lam model':>15} {'exact':>6} {'certificate >= x lower':>24}")
    for name in args.params:
        rec, r1 = recs[name], ph1[name]
        kq, nq = rec["kfac"], rec["refit"]
        print(f"{name:<20} {rec['estimator']:>6} {len(rec['iterations']):>3} "
              f"{kq['lambda_max_over_exact']:6.3f} -> {nq['lambda_max_over_exact']:6.3f} "
              f"{kq['cos_top_eigvec']:5.3f} -> {nq['cos_top_eigvec']:5.3f} "
              f"{kq['model_over_exact']['best Q']:5.3f} -> {nq['model_over_exact']['best Q']:5.3f} "
              f"{kq['L_op_over_lambda_max']:6.3f} -> {nq['L_op_over_lambda_max']:6.3f} "
              f"{r1['lower'] / r1['power']['lambda_max']:6.3f} "
              f"{kq['best_preview']['over_lower']:7.2f} -> {nq['best_preview']['over_lower']:7.2f} "
              f"(d {nq['best_preview']['damping']:g})")
    print("(each pair: K-FAC -> refit; certificate >= x lower: smallest over the dampings, a floor for Phase 3)")
    finish()


if __name__ == "__main__":
    main()

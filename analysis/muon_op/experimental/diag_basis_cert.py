"""EXPERIMENTAL, not used in the report. Phase 3b (after cert_auto.py): a tighter certificate from the models diagonal
in the eigenbasis u_i v_j^T of the factors chosen there (diag_basis.py). For every such model
    L_op <= rho(W) L_op(M),   rho(W) = lambda_max(M^-1/2 G M^-1/2),   L_op(M) = maximum weight matching of W.
The damped Kronecker product of Phase 3 is the member K_d = (lam_B + d max lam_B)(lam_A + d max lam_A)^T. The new
members blend in E_ij = <u_i v_j^T, G u_i v_j^T>, G's curvature along each basis direction (which K_d gets wrong where
the Kronecker product misses the spread-out part of G), estimated in one sampled-target pass (E_diag.npy):
    W = E^t K_d^(1 - t);  t = 0 is Phase 3 (its scouts are reused: same seeds, same model).
Per matrix:
  1. scout: --scout_steps Lanczos steps at each t in --blend and d in {1, 3} x Phase 3's damping, then up to 4 moves
     by sqrt(10) in d (or +0.25 in t) while the best is on the edge of what was tried
  2. if the best scout beats Phase 3's best scout by more than --min_gain: --lanczos_steps Lanczos steps and
     Kuczynski-Wozniakowski at the best (t, d); otherwise Phase 3's certificate stands
  3. polar ascent from the new model's maximiser U P V^T (P: the matching), a further start for the lower bound
The reported upper bound is the smaller of Phase 3's and 3b's (both hold with probability >= 1 - 2 --kw_delta).
Results: cert2.json. It lowered the upper bound of five of the six layer-11 matrices by 19-32%.

  python -m muon_op.experimental.diag_basis_cert --ckpt $W8/model_step001530.safetensors --step 1530 --shard $VAL10
"""
import time

import numpy as np
import torch

from common.power_method import kw_eps, lanczos_top, polar_ascent
from muon_op.certificate import add_certificate_args
from muon_op.context import (Block, CountedProduct, block_parser, check, finish, log, read_json, require_done, tag_of,
                             write_json)
from muon_op.damping import eig_psd
from muon_op.directions import known_directions
from muon_op.experimental.diag_basis import diag_basis_maximiser, diag_basis_opnorm_max, diag_basis_whitened_op
from muon_op.experimental.nkp_refit import add_sampling_args, estimator_of
from muon_op.losses import sample_pass
from muon_op.polar_ascent import ascent_record

sig1 = lambda x: float(f"{x:.1g}")                              # one significant digit


def basis_of(block, name, c1):
    """Eigenvalues and eigenvectors (ascending) of the factor pair that cert_auto.py used."""
    d = block.result_dir(name)
    if c1["factors"] == "refit":
        B, A = np.load(block.exp_dir(name) / "B_nkp.npy"), np.load(block.exp_dir(name) / "A_nkp.npy")
    else:
        B, A = np.load(d / "B.npy").astype(np.float64), np.load(d / "A.npy").astype(np.float64)
    return eig_psd(B), eig_psd(A)


def curvature_pass(block, args, need, cert1, recs):
    """E_ij for every matrix in `need`, one sampled-target pass."""
    samples = args.nkp_samples or args.samples
    log(f"cert2: curvature of G along each basis direction u_i v_j^T, one pass, {samples} sampled targets per window "
        f"({', '.join(f'{tag_of(nm)} {estimator_of(block, args, nm)}' for nm in need)})")
    dev = block.params[need[0]].device
    bases = {}
    for nm in need:
        (_, U_), (_, V_) = basis_of(block, nm, cert1[nm])
        bases[nm] = (torch.from_numpy(U_).to(dev), torch.from_numpy(V_).to(dev))
    E_ = {nm: torch.zeros(block.shape(nm), dtype=torch.float64, device=dev) for nm in need}

    def consume(nm, xs, dl, s):
        U_, V_ = bases[nm]
        a, b = dl @ U_, xs @ V_                                           # u_i^T delta_t, v_j^T x_t
        if estimator_of(block, args, nm) == "token":
            E_[nm] += (a * a).T @ (b * b)
        else:
            gt = a.T @ b                                                  # U^T g^ V of this window and sample
            E_[nm] += gt * gt

    ts = time.time()
    ntok = sample_pass(block, need, samples, consume, "diag pass", args.seed)
    for nm in need:
        np.save(block.exp_dir(nm) / "E_diag.npy", (E_[nm] / (ntok * samples)).cpu().numpy())
        recs[nm] |= {"estimator": estimator_of(block, args, nm), "samples": samples, "basis": cert1[nm]["factors"],
                     "diag_pass_minutes": (time.time() - ts) / 60}
        write_json(block.exp_dir(nm) / "cert2.json", recs[nm])
    E_.clear()  # free the tensors; `del` would unbind a name the nested function reads
    bases.clear()
    torch.cuda.empty_cache()
    log(f"cert2: diagonals saved ({(time.time() - ts) / 60:.1f} min)")


def certify2(block, args, pi, name, c1, rec):
    m, n = block.shape(name)
    N, tag, d, e = m * n, tag_of(name), block.result_dir(name), block.exp_dir(name)
    r1 = require_done(d / "full.json", "muon_op.polar_ascent")
    fc = e / "cert2.json"
    base = rec.get("products", 0)
    lmax, lower1, upper1, d3 = c1["lambda_max"], c1["lower"], c1["upper"], c1["damping"]
    if rec.get("done"):
        log(f"{name}: done before ({fc}), skipped")
        return rec
    G = CountedProduct(None)

    def save():
        rec["products"] = base + G.k
        write_json(fc, rec)

    def ensure_product():
        if G.matvec is None:
            G.matvec = block.make_mv([name])[0]

    (lb, U), (la, V) = basis_of(block, name, c1)
    E = np.load(e / "E_diag.npy")
    E = np.clip(E, 1e-12 * E.max(), None)
    known = known_directions(block, name, r1)
    coords = {k: (U.T @ D @ V, t_) for k, (D, t_) in known.items()}
    model_at = lambda W, k: float(np.sum(W * coords[k][0] ** 2))

    def weights(t, dmp):
        K = np.outer(lb + dmp * lb.max(), la + dmp * la.max())
        return K if t == 0 else np.exp(t * np.log(E) + (1 - t) * np.log(K))

    rec["model_over_exact_E"] = {k: model_at(E, k) / t_ for k, (_, t_) in coords.items()}
    log(f"{name} ({m} x {n}): {c1['factors']} basis; the diagonal E alone as a model, model / exact: "
        + ", ".join(f"{k} {v:.3f}" for k, v in rec["model_over_exact_E"].items()))

    # 1. scout
    rec.setdefault("scout", {})
    steps_s = min(args.scout_steps, N - 1)
    base3 = min(s_["estimate"] for s_ in c1["scout"].values())

    def scout(t, dmp):
        if t == 0 and f"{dmp:g}" in c1["scout"]:
            return c1["scout"][f"{dmp:g}"]["estimate"]
        key = f"{t:g} {dmp:g}"
        if key in rec["scout"]:
            return rec["scout"][key]["estimate"]
        ensure_product()
        W = weights(t, dmp)
        Lm, _ = diag_basis_opnorm_max(W)
        op = diag_basis_whitened_op(G, U, V, W, (m, n))
        ts = time.time()
        code = int(round((6 - np.log10(dmp)) * 10)) + 1000 * int(round(t * 100))
        th, _, _ = lanczos_top(op, N, steps_s, np.random.default_rng([args.seed, pi, code]), log=lambda s_: None)
        floor = max(t_ / model_at(W, k) for k, (_, t_) in coords.items()) * Lm
        rec["scout"][key] = {"t": t, "damping": dmp, "theta": th, "model_L_op": Lm, "estimate": th * Lm,
                             "over_lower": th * Lm / lower1, "floor_over_lower": floor / lower1,
                             "minutes": (time.time() - ts) / 60}
        save()
        log(f"   scout t {t:g}, damp {dmp:g}: rho ~ {th:.4e}, model L_op {Lm:.4e}, certificate ~ {th * Lm:.4e} "
            f"= {th * Lm / lower1:.3f} x lower (Phase 3's best scout {base3 / lower1:.3f})")
        return th * Lm

    log(f"   Phase 3: damp {d3:g}, upper {upper1:.4e} = {upper1 / lower1:.3f} x lower; scouting t in "
        f"{', '.join(f'{t:g}' for t in args.blend)}")
    est = {(t, sig1(d3 * k)): scout(t, sig1(d3 * k)) for t in args.blend for k in (1, 3)}
    for _ in range(4):
        tb, db = min(est, key=est.get)
        ds = sorted(x for (t_, x) in est if t_ == tb)
        ts_ = sorted({t_ for (t_, _) in est})
        if db == ds[-1] and db < 30:
            nxt = (tb, sig1(db * 10 ** 0.5))
        elif db == ds[0] and db > 1e-6:
            nxt = (tb, sig1(db / 10 ** 0.5))
        elif tb == ts_[-1] and tb < 1:
            nxt = (min(1.0, tb + 0.25), db)
        else:
            break
        est[nxt] = scout(*nxt)
    tb, db = min(est, key=est.get)
    gain = 1 - est[(tb, db)] / base3
    rec |= {"blend": tb, "damping": db, "scout_gain": gain}
    log(f"   best scout t {tb:g}, damp {db:g}: {est[(tb, db)] / lower1:.3f} x lower, {100 * gain:+.1f}% against "
        f"Phase 3's best scout")

    # 2. the certificate, if worth it
    W = weights(tb, db)
    Lm, rc = diag_basis_opnorm_max(W)
    if gain > args.min_gain and "final" not in rec:
        ensure_product()
        op = diag_basis_whitened_op(G, U, V, W, (m, n))
        Dq, tq = known["best Q"]
        Y = U @ ((U.T @ Dq @ V) * np.sqrt(W)) @ V.T                        # M^1/2 D, ||Y||^2 = model(D)
        ry = float(Y.reshape(-1) @ op(Y.reshape(-1))) / float(np.sum(Y * Y))
        rec["whitening_check"] = {"rayleigh": ry, "exact_over_model": tq / float(np.sum(Y * Y))}
        k = min(args.lanczos_steps, N - 1)
        log(f"   t {tb:g}, damp {db:g}: {k} Lanczos steps on the whitened operator, random start")
        ts = time.time()
        th, track, _ = lanczos_top(op, N, k, np.random.default_rng([args.seed, pi, 998]), log=log)
        eps = kw_eps(N, k, args.kw_delta)
        c_up = th / (1 - eps)
        rec["final"] = {"blend": tb, "damping": db, "steps": k, "theta": th, "track": track, "kw_eps": eps,
                        "kw_delta": args.kw_delta, "c_upper": c_up, "model_L_op": Lm, "upper": c_up * Lm,
                        "estimate": th * Lm, "minutes": (time.time() - ts) / 60}
        save()
    elif "final" not in rec:
        log(f"   gain below {100 * args.min_gain:g}%: Phase 3's certificate stands, no final Lanczos")

    # 3. polar ascent from the new model's maximiser
    if not args.no_model_start and "polar" not in rec:
        ensure_product()
        log(f"{name}: polar ascent from the new model's maximiser U P V^T (model L_op {Lm:.4e})")
        ts = time.time()
        res = polar_ascent(G, diag_basis_maximiser(U, V, rc, (m, n)), (m, n), iters=args.iters, tol=args.tol, log=log)
        rec["polar"] = ascent_record(res, args.tol, (time.time() - ts) / 60, keep_values=False)
        if res["value"] > lower1:
            np.save(e / "cert2_Q.npy", res["Q"].astype(np.float32))
        save()
        log(f"   U P V^T: {res['values'][0]:.6e} -> {res['value']:.6e} in {res['products']} products, "
            f"gap {res['gap']:.1e}")
    G.matvec = None
    torch.cuda.empty_cache()

    # results and checks
    lower2 = max(lower1, rec.get("polar", {}).get("value", lower1))
    fin = rec.get("final")
    upper2 = min(upper1, fin["upper"]) if fin else upper1
    chk = {"bracket": check(f"{tag}: Phase 3 and 3b upper bounds >= new lower bound", upper2 >= lower2,
                            f"uppers {upper1:.6e}" + (f", {fin['upper']:.6e}" if fin else "") + f"; lower {lower2:.6e}")}
    if fin:
        wc = rec["whitening_check"]
        c_floor = max(t_ / model_at(W, k) for k, (_, t_) in coords.items())
        chk["whitening"] = check(f"{tag}: whitened operator at the best Q = exact / model there",
                                 abs(wc["rayleigh"] - wc["exact_over_model"]) <= 1e-4 * abs(wc["exact_over_model"]),
                                 f"{wc['rayleigh']:.8e} vs {wc['exact_over_model']:.8e}")
        chk["c"] = check(f"{tag}: rho upper bound >= rho at every known direction", fin["c_upper"] >= c_floor,
                         f"{fin['c_upper']:.6e} vs {c_floor:.6e}")
    if "polar" in rec:
        chk["drop"] = check(f"{tag}: polar ascent never decreases (beyond float32 rounding)",
                            rec["polar"]["max_rel_drop"] < 1e-5,
                            f"largest relative drop {rec['polar']['max_rel_drop']:.1e}")
    gr = r1["gradient"]
    gd_g = gr["gd_guaranteed_decrease"]
    rec |= {"checks": chk, "lower": lower2, "upper": upper2,
            "upper_from": "3b" if fin and fin["upper"] < upper1 else "3",
            "upper_over_lower": upper2 / lower2, "upper_over_lambda_max": upper2 / lmax,
            "probability": 1 - (2 if fin else 1) * args.kw_delta,
            "muon_over_gd_guaranteed": [gr["nuclear"] ** 2 / (2 * upper2) / gd_g,
                                        gr["nuclear"] ** 2 / (2 * lower2) / gd_g], "done": True}
    save()
    log(f"{name}: {lower2:.4e} <= L_op <= {upper2:.4e} (upper / lower {upper2 / lower2:.3f}, Phase 3 "
        f"{upper1 / lower1:.3f}; upper from Phase {rec['upper_from']}, probability >= {rec['probability']:g}); "
        f"Muon / GD guaranteed decrease in [{rec['muon_over_gd_guaranteed'][0]:.1f}, "
        f"{rec['muon_over_gd_guaranteed'][1]:.1f}]")
    return rec


def main():
    p = add_certificate_args(add_sampling_args(block_parser("EXPERIMENTAL Phase 3b: eigenbasis-diagonal certificate")))
    p.add_argument("--blend", type=float, nargs="+", default=[0.25, 0.5],
                   help="blend exponents t of W = E^t K_d^(1-t) to scout (t = 0 is Phase 3)")
    p.add_argument("--min_gain", type=float, default=0.05,
                   help="run the final Lanczos only if the best scout beats Phase 3's best scout by this fraction")
    p.add_argument("--no_model_start", action="store_true",
                   help="skip polar ascent from the new model's maximiser (the new lower-bound start)")
    p.add_argument("--iters", type=int, default=30, help="maximum polar steps from the model's maximiser")
    p.add_argument("--tol", type=float, default=1e-4, help="stop polar ascent when its gap is below this")
    args = p.parse_args()
    block = Block(args)
    cert1 = {nm: require_done(block.exp_dir(nm) / "cert_auto.json", "muon_op.experimental.cert_auto")
             for nm in args.params}
    recs = {nm: read_json(block.exp_dir(nm) / "cert2.json") for nm in args.params}
    need = [nm for nm in args.params if not (block.exp_dir(nm) / "E_diag.npy").exists()]
    if need:
        curvature_pass(block, args, need, cert1, recs)
    table = [(name, certify2(block, args, pi, name, cert1[name], recs[name])) for pi, name in enumerate(args.params)]
    print(f"\n{'matrix':<20} {'t':>5} {'damp':>6} {'scout gain':>10} {'L_op >=':>11} {'L_op <= (3)':>11} "
          f"{'L_op <= (3b)':>12} {'up/low 3 -> 3b':>16} {'Muon/GD guaranteed':>19} {'products':>8}")
    for name, rec in table:
        c1, fin = cert1[name], rec.get("final")
        up3b = f"{fin['upper']:12.4e}" if fin else f"{'-':>12}"
        print(f"{name:<20} {rec['blend']:5g} {rec['damping']:6g} {100 * rec['scout_gain']:9.1f}% {rec['lower']:11.4e} "
              f"{c1['upper']:11.4e} {up3b} {c1['upper'] / c1['lower']:7.3f} -> {rec['upper_over_lower']:6.3f} "
              f"{rec['muon_over_gd_guaranteed'][0]:8.1f} - {rec['muon_over_gd_guaranteed'][1]:6.1f} "
              f"{rec['products']:>8}")
    print(f"(upper: the smaller of Phase 3 and 3b; probability >= {1 - 2 * args.kw_delta:g} where Phase 3b ran its "
          f"final Lanczos, else {1 - args.kw_delta:g}; Kuczynski-Wozniakowski)")
    finish()


if __name__ == "__main__":
    main()

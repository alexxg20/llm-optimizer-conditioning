"""Phase 3 (after Phases 1 and 2): upper bounds on L_op from the damped K-FAC model, with probability >= 1 - delta.

For any positive definite M = B_d (x) A_d, G <= rho_M M with rho_M = lambda_max(M^-1/2 G M^-1/2), so
    L_op = max <D, G D> <= rho_M max <D, M D> = rho_M sum_i lambda_i(B_d) lambda_i(A_d)      (||D||_op <= 1).
The whitened operator costs one product of G per step: D -> B_d^-1/2 G(B_d^-1/2 D A_d^-1/2) A_d^-1/2
(common.power_method.kron_whitened_op). Per matrix:
  1. the damping d (muon_op/damping.py: floors, then a Lanczos scout of --scout_steps steps per damping)
  2. at that damping, --lanczos_steps Lanczos steps from a fresh random start: the top Ritz value theta and the bound
     of Kuczynski and Wozniakowski give rho_M <= theta / (1 - eps) except with probability <= --kw_delta, so
     L_op <= theta / (1 - eps) L_op(M) with that probability
  3. checks (the whitened operator at the best Q reproduces exact / model there; the bound on rho_M is above every
     floor; upper >= lower) and Muon's guaranteed one-step decrease against gradient descent's.
Results: cert.json per matrix. Products are float32 (relative error ~1e-6), negligible against eps.

  python -m muon_op.certificate --ckpt $W8/model_step001530.safetensors --step 1530 --shard $VAL10 [--layer 5]
"""
import time

import numpy as np
import torch

from common.power_method import kron_opnorm_max, kron_whitened_op, kw_eps, lanczos_top
from muon_op.context import (Block, CountedProduct, block_parser, check, finish, log, read_json, require_done, tag_of,
                             write_json)
from muon_op.damping import GRID, choose_damping, damped, eig_psd, floor_of
from muon_op.directions import known_directions


def kfac_factors(block, name):
    """K-FAC's B and A (Phase 2)."""
    d = block.result_dir(name)
    return np.load(d / "B.npy").astype(np.float64), np.load(d / "A.npy").astype(np.float64)


def certify(block, args, pi, name, load_factors, out_name, choice, out_dir=None):
    """The certificate of one matrix, saved as out_name. load_factors(name) returns {pair name: (B, A)}; choice is
    one of those names, or "auto" for the pair with the smaller floor (muon_op/experimental/cert_auto.py).
    out_dir: folder of out_name (default: the report's result_dir). Returns the finished record."""
    m, n = block.shape(name)
    N, tag, d = m * n, tag_of(name), block.result_dir(name)
    fc = (out_dir or d) / out_name
    rec = read_json(fc)
    base = rec.get("products", 0)
    if rec.get("done"):
        log(f"{name}: done before ({fc}), skipped")
        return rec
    r1 = require_done(d / "full.json", "muon_op.polar_ascent")
    lmax = r1["power"]["lambda_max"]
    lower1 = max(r1["lower"], require_done(d / "kfac.json", "muon_op.kfac")["lower"])   # best lower bound so far
    factor_sets = load_factors(name)
    assert choice == "auto" or choice in factor_sets, f"{name}: no {choice} factors"
    G = CountedProduct(None)                                    # the product is created only if a step needs it

    def save():
        rec["products"] = base + G.k
        write_json(fc, rec)

    def ensure_product():
        if G.matvec is None:
            G.matvec = block.make_mv([name])[0]

    # 1. the factor pair and its damping
    known = known_directions(block, name, r1)
    eigs = {s: (eig_psd(B), eig_psd(A)) for s, (B, A) in factor_sets.items()}
    floors = {s: {x: floor_of(*eigs[s], x, known) for x in GRID} for s in factor_sets}
    best_floor = {s: min(f.values()) for s, f in floors.items()}
    fset = choice if choice != "auto" else min(best_floor, key=best_floor.get)
    rec |= {"factors": fset, "lower": lower1, "lambda_max": lmax,
            "floors": {f"{s} {x:g}": v / lower1 for s, f in floors.items() for x, v in f.items()}}
    log(f"{name} ({m} x {n}): certificate floors (x lower bound), smallest over dampings: "
        + ", ".join(f"{s} {v / lower1:.3f}" for s, v in best_floor.items()) + f"; using {fset}")
    egB, egA = eigs[fset]

    def whitened(dmp):
        """M(dmp)^-1/2 G M(dmp)^-1/2, L_op(M(dmp)) and the damped eigendecompositions."""
        VB, lB = damped(egB, dmp)
        VA, lA = damped(egA, dmp)
        Bm, Am = (VB / np.sqrt(lB)) @ VB.T, (VA / np.sqrt(lA)) @ VA.T
        return kron_whitened_op(G, Bm, Am, (m, n)), kron_opnorm_max(lB, lA), (VB, lB, VA, lA)

    rec.setdefault("scout", {})
    steps_s = min(args.scout_steps, N - 1)

    def scout(dmp):
        key = f"{dmp:g}"
        if key in rec["scout"]:
            return rec["scout"][key]["estimate"]
        ensure_product()
        op, Lm, _ = whitened(dmp)
        ts = time.time()
        seed = [args.seed, pi, int(round((6 - np.log10(dmp)) * 10))]
        th, _, _ = lanczos_top(op, N, steps_s, np.random.default_rng(seed), log=lambda s_: None)
        rec["scout"][key] = {"theta": th, "model_L_op": Lm, "estimate": th * Lm, "over_lower": th * Lm / lower1,
                             "minutes": (time.time() - ts) / 60}
        save()
        log(f"   scout damp {dmp:g}: rho ~ {th:.4e} (after {steps_s} steps), model L_op {Lm:.4e}, "
            f"certificate ~ {th * Lm:.4e} = {th * Lm / lower1:.3f} x lower")
        return th * Lm

    dbest = choose_damping(scout, floors[fset], args.scout_floor, log)
    rec["damping"] = dbest

    # 2. the certificate at that damping
    if "final" not in rec:
        ensure_product()
        op, Lm, (VB, lB, VA, lA) = whitened(dbest)
        # one product: the whitened operator at a known direction reproduces exact / model there
        Dq, tq = known["best Q"]
        Y = (VB * np.sqrt(lB)) @ VB.T @ Dq @ (VA * np.sqrt(lA)) @ VA.T            # M^1/2 D, ||Y||^2 = model(D)
        ry = float(Y.reshape(-1) @ op(Y.reshape(-1))) / float(np.sum(Y * Y))
        rec["whitening_check"] = {"rayleigh": ry, "exact_over_model": tq / float(np.sum(Y * Y))}
        k = min(args.lanczos_steps, N - 1)
        log(f"   damp {dbest:g}: {k} Lanczos steps on the whitened operator, random start")
        ts = time.time()
        th, track, _ = lanczos_top(op, N, k, np.random.default_rng([args.seed, pi, 999]), log=log)
        eps = kw_eps(N, k, args.kw_delta)
        c_up = th / (1 - eps)
        rec["final"] = {"damping": dbest, "steps": k, "theta": th, "track": track, "kw_eps": eps,
                        "kw_delta": args.kw_delta, "c_upper": c_up, "model_L_op": Lm, "upper": c_up * Lm,
                        "estimate": th * Lm, "minutes": (time.time() - ts) / 60}
        save()
    G.matvec = None
    torch.cuda.empty_cache()

    # 3. checks and the comparison with gradient descent
    fin = rec["final"]
    c_floor = floor_of(egB, egA, fin["damping"], known) / fin["model_L_op"]
    wc = rec["whitening_check"]
    rec["checks"] = {
        "whitening": check(f"{tag}: whitened operator at the best Q = exact / model there",
                           abs(wc["rayleigh"] - wc["exact_over_model"]) <= 1e-4 * abs(wc["exact_over_model"]),
                           f"{wc['rayleigh']:.8e} vs {wc['exact_over_model']:.8e}"),
        "c": check(f"{tag}: rho upper bound >= rho at every known direction", fin["c_upper"] >= c_floor,
                   f"{fin['c_upper']:.6e} vs {c_floor:.6e}"),
        "bracket": check(f"{tag}: upper bound >= lower bound", fin["upper"] >= lower1,
                         f"{fin['upper']:.6e} vs {lower1:.6e}")}
    gr = r1["gradient"]
    gd_g = gr["gd_guaranteed_decrease"]                         # ||g||_F^2 / (2 lambda_max)
    muon_g = [gr["nuclear"] ** 2 / (2 * fin["upper"]), gr["nuclear"] ** 2 / (2 * lower1)]   # ||g||_*^2 / (2 L_op)
    rec |= {"upper": fin["upper"], "upper_over_lower": fin["upper"] / lower1,
            "upper_over_lambda_max": fin["upper"] / lmax, "muon_guaranteed_decrease": muon_g,
            "muon_over_gd_guaranteed": [muon_g[0] / gd_g, muon_g[1] / gd_g], "done": True}
    save()
    log(f"{name}: {lower1:.4e} <= L_op <= {fin['upper']:.4e} (upper / lower {fin['upper'] / lower1:.3f}; "
        f"{fset} factors, damp {dbest:g}, rho <= {fin['c_upper']:.4e} = theta {fin['theta']:.4e} / "
        f"(1 - {fin['kw_eps']:.3f}), probability >= {1 - args.kw_delta:g}); Muon / GD guaranteed decrease in "
        f"[{rec['muon_over_gd_guaranteed'][0]:.1f}, {rec['muon_over_gd_guaranteed'][1]:.1f}]")
    return rec


def add_certificate_args(p):
    p.add_argument("--scout_steps", type=int, default=10, help="Lanczos steps per damping in the scout")
    p.add_argument("--scout_floor", type=float, default=3.0,
                   help="scout only dampings whose floor is within this factor of the smallest")
    p.add_argument("--lanczos_steps", type=int, default=60, help="Lanczos steps of the final certificate")
    p.add_argument("--kw_delta", type=float, default=1e-3, help="failure probability of the KW bound")
    return p


def print_table(table, kw_delta):
    print(f"\n{'matrix':<20} {'factors':>7} {'damp':>6} {'lambda_max':>11} {'L_op >=':>11} {'L_op <=':>11} "
          f"{'up/low':>7} {'up/lam':>7} {'Muon/GD guaranteed':>19} {'products':>8}")
    for name, rec in table:
        print(f"{name:<20} {rec['factors']:>7} {rec['damping']:6g} {rec['lambda_max']:11.4e} {rec['lower']:11.4e} "
              f"{rec['upper']:11.4e} {rec['upper_over_lower']:7.3f} {rec['upper_over_lambda_max']:7.3f} "
              f"{rec['muon_over_gd_guaranteed'][0]:8.1f} - {rec['muon_over_gd_guaranteed'][1]:6.1f} "
              f"{rec['products']:>8}")
    print(f"(upper bounds hold with probability >= {1 - kw_delta:g} each, Kuczynski-Wozniakowski)")


def main():
    args = add_certificate_args(block_parser("Phase 3: upper bounds on L_op from the damped K-FAC model")).parse_args()
    block = Block(args)
    table = []
    load = lambda nm: {"kfac": kfac_factors(block, nm)}
    for pi, name in enumerate(args.params):
        table.append((name, certify(block, args, pi, name, load, "cert.json", "kfac")))
    print_table(table, args.kw_delta)
    finish()


if __name__ == "__main__":
    main()

"""Smoothness of Muon for one weight matrix of a block (default the last): L_op = max <D, G D> over ||D||_op <= 1.

Muon's step (without momentum, exact polar factor) is -eta s polar(g), s = max(1, m/n)^1/2, so its norm is
||D||_op = sigma_max(D) and L_op is the smoothness constant in it (L_mu = s^2 L_op in Muon's units). The ball is
not an ellipsoid, so L_op is not an eigenvalue: we bracket it.
  lower bounds: polar power iteration Q <- polar(G Q) (power_method.polar_ascent; f never decreases)
  upper bounds: G <= c kron(B, A) gives L_op <= c sum_i lambda_i(B) lambda_i(A) (power_method.kron_*)
  frame:        lambda_max(G) <= L_op <= min(m, n) lambda_max(G)

--mode synthetic (CPU, no checkpoint): the mathematics on small explicit operators.
  a. flattening: tr(B D A D^T) = x^T kron(B, A) x for x = D.reshape(-1)
  b. pure Kronecker G = kron(B, A): L_op equals the closed form sum lambda_i(B) lambda_i(A), attained at
     U_B V_A^T; no random semi-orthogonal matrix and no polar-ascent run exceeds it
  c. Kronecker + low rank + noise: polar ascent never decreases, lambda_max <= lower <= every certificate;
     the whitened operator without the Kronecker product equals the explicit one
  d. 2 x 2: exact L_op (power_method.exact_opnorm_2x2) against a dense scan of O(2) and polar ascent
  e. m x 1: the ball is the Euclidean one, polar ascent is the power method and must give lambda_max
--mode small: synthetic, then the same on real sub-blocks. For each --params matrix of the last block, on
  --W windows of --S tokens: the top eigenvector of G (float32 power method) picks the --sub rows x columns
  carrying most of its mass; the sub-block of G is built explicitly from float64 products, one per entry; on it
  the bracket (polar ascent from the top eigenvector, U_B V_A^T and --restarts random starts; certificates with
  the nearest Kronecker product at several dampings, and the trivial one), exact L_op of its 2 x 2 corner and
  lambda_max of its first row (1 x n: L_op = lambda_max).
--mode full (Phase 1): synthetic, then lower bounds on L_op of each full --params matrix, on the same windows as
  run_power.py (default 128 x 4096 tokens). Per matrix:
  1. top eigenvector of G (float32 power method; saved as top_eigvec.npy)
  2. gradient g of the loss on these windows (checked by a central difference on 4 windows), and the one-step
     numbers on the quadratic model: GD along g and Muon along polar(g) (Phase 4 does this at step 918)
  3. polar ascent from the top eigenvector, from polar(g) and from --random random starts, until the gap
     (||G Q||_* - <Q, G Q>) / <Q, G Q> < --tol or --iters steps; the best Q is saved as best_Q.npy
  Results go to <out>/stepNNNNNN_L<layer>_<matrix>/full.json after every start; a rerun skips finished matrices and
  starts. Products are float32 (relative error ~1e-6), so drops below ~1e-6 relative are rounding.
--mode kfac (Phase 2, after --mode full): K-FAC factors G ~ kron(B, A), A = mean x x^T of the matrix's input,
  B = mean delta delta^T of the gradients at its output with targets sampled from the model (--samples per
  window), all matrices in one pass (A.npy, B.npy). The same pass checks the sampling against the exact G:
  (1/S) E[<g^, D>^2] = <D, G D> at Phase 1's top eigenvector, best Q and gradient. Then per matrix: K-FAC's
  lambda_max and L_op against the exact ones, K-FAC's quadratic form at Phase 1's vectors, the exact curvature
  along K-FAC's top eigenvector (1 product) and polar ascent from K-FAC's maximiser U_B V_A^T. Results in
  kfac.json; a rerun skips what is done.
--mode nkp (Phase 2b, after --mode kfac): refit B, A as the nearest Kronecker product of the exact G (in Frobenius
  norm), by power iteration on the rearranged G with one sampled pass per iteration, starting from K-FAC: keeps the
  cross-token terms (c_k, c_v) and the dependence between the output curvature and the input, which K-FAC drops.
  Then K-FAC and the refit against the exact G at every direction whose <D, G D> is known (2 new products per
  matrix), and a Phase 3 preview: a floor on the certificate each pair can give, per damping. Results in nkp.json,
  A_nkp.npy, B_nkp.npy; a rerun continues where it stopped.
--mode cert (Phase 3, after kfac, and nkp if available): upper bounds. G <= c (B_d (x) A_d) gives
  L_op <= c sum_i lambda_i(B_d) lambda_i(A_d) for damped factors B_d = B + d lambda_max(B) I (A_d likewise), with
  c = lambda_max of G whitened by B_d (x) A_d. Per matrix: the factor pair with the lower floor (no products), a
  short Lanczos scout over dampings, then --lanczos_steps Lanczos steps at the best damping and the
  Kuczynski-Wozniakowski bound c <= theta / (1 - eps) (probability >= 1 - --kw_delta). Results in cert.json.
--mode cert2 (Phase 3b, after cert): a tighter certificate from models diagonal in the eigenbasis u_i v_j^T of
  Phase 3's factors, W = E^t K_d^(1 - t): K_d is Phase 3's damped Kronecker product (t = 0), E_ij the curvature of
  G along u_i v_j^T from one sampled-target pass (E_diag.npy). The model's L_op is the maximum weight matching of
  W, exactly (synthetic test f). Per matrix: a Lanczos scout over (t, d), the final Lanczos + KW only if the scout
  beats Phase 3's by more than --min_gain, and polar ascent from the new model's maximiser (lower bound). Reports
  the smaller of the two upper bounds (probability >= 1 - 2 --kw_delta). Results in cert2.json.

  python -m muon_op.opnorm_bounds --mode synthetic
  python -m muon_op.opnorm_bounds --mode small --ckpt $W8/model_step001530.safetensors --step 1530 --shard $VAL10
  python -m muon_op.opnorm_bounds --mode full  --ckpt $W8/model_step001530.safetensors --step 1530 --shard $VAL10
  python -m muon_op.opnorm_bounds --mode full  --ckpt ... --step 1530 --shard $VAL10 --recheck_grad   # only the gradient check
  python -m muon_op.opnorm_bounds --mode kfac  --ckpt $W8/model_step001530.safetensors --step 1530 --shard $VAL10
  python -m muon_op.opnorm_bounds --mode nkp   --ckpt $W8/model_step001530.safetensors --step 1530 --shard $VAL10
  python -m muon_op.opnorm_bounds --mode cert  --ckpt $W8/model_step001530.safetensors --step 1530 --shard $VAL10
  python -m muon_op.opnorm_bounds --mode cert2 --ckpt $W8/model_step001530.safetensors --step 1530 --shard $VAL10

--mode lmhead: the same question for the unembedding (lm_head, V x d = 50,304 x 768, r = 768), which this run trains
  with Adam, not Muon: what would Muon's geometry give there, against GD and sign descent (Adam without averaging) on
  the same block and the same gradient? On the windows of run_power.py, from cached hidden states
  (prox_hvp.make_matvec_lmhead). In order, each saved to <out>/stepNNNNNN_lm-head/lmhead.json and skipped on a rerun:
  0. checks of the product: symmetry, and <X, G X> against prox_hvp.lmhead_quadratic_forms (separate code)
  1. lambda_max (power method; --init: warm start from an eigenvector of gd_l2/L/run_power.py)
  2. gradient g of the mean loss (central-difference check) and the best one-step decrease along g, sign(g) and
     polar(g) on the quadratic model, (g^T s)^2 / (2 s^T G s): 3 products
  3. polar ascent from the top eigenvector, polar(g) and --random random starts: lower bound on L_op
  4. rigorous upper bound, no eigensolver: u^T H_t u <= min(max_k p_tk, 1/2) ||u||^2 (H_t <= diag(p_t); and
     Popoviciu: Var_p(u) <= (max u - min u)^2 / 4 <= 1/2 for a unit u), and the soft cap's slope is <= 1, so
     G <= I (x) A_c with A_c = mean_t c_t h_t h_t^T, c_t = min(max_k p_tk, 1/2) max_k (1 - T_tk^2)^2, and
     L_op <= L_op(I (x) A_c) = tr(A_c). One pass over the tokens (also b and A of step 5).
  5. certificate as in --mode cert: Lanczos scout over the models I (x) A_c and (diag(b) + d max b I) (x) (A + d
     lambda_max(A) I), b_k = mean_t p_tk (1 - T_tk^2)^2, A = mean_t h_t h_t^T, then --lanczos_steps steps at the best
     and Kuczynski-Wozniakowski: L_op <= c L_op(M) with probability >= 1 - --kw_delta
  6. comparison: guaranteed decrease ||g||^2 / (2 L) in each geometry's dual norm (GD: Frobenius and lambda_max;
     sign: l1 and L_inf; Muon: nuclear and L_op), over the brackets, and the best one-step decreases of step 2.
     L_inf comes from --linf LO HI, else sign_linf/results/linf_bounds/stepNNNNNN/linf_bounds.json.
  This compares one step on the quadratic model at one checkpoint, not training runs.
  python -m muon_op.opnorm_bounds --mode lmhead --ckpt $W8/model_step000918.safetensors --step 918 --shard $VAL10
  python -m muon_op.opnorm_bounds --mode lmhead --ckpt $W8/model_step001530.safetensors --step 1530 --shard $VAL10 \
      --linf 6328 26892 --linf_rigorous 29480
  python -m muon_op.opnorm_bounds --mode lmhead_check     # only the CPU tests of steps 4 and 5, on small explicit G

--layer L (default -1, the last block): the matrices of block L. For the last block the products run only that
  block and lm_head, from cached inputs. For an earlier block every product runs block L, all later blocks (with
  the U-net skip connections) and lm_head, and the earlier blocks are recomputed per window without gradients
  (prox_hvp.tail_context / tail_body / make_matvec_tail / tail_loss_backward). The logits are formed 1024 tokens
  at a time and the later blocks are checkpointed (recomputed in the backward pass): keeping all of them and the
  full 4096 x 50304 logits needed > 9 GiB for L = 5 and ran out of memory on Gnoto's 9.3 GiB GPU. About 3-4x the
  cost per product of the last block for L = 5; the first product logs its time and peak GPU memory.
  No matrix of an earlier block is local on tokens, so --nkp_estimator auto uses the window estimator for all;
  --mode small (float64) is available only for the last block.
  python -m muon_op.opnorm_bounds --mode full  --layer 5 --ckpt $W8/model_step001530.safetensors --step 1530 --shard $VAL10
"""
import argparse, json, re, sys, time
from pathlib import Path

import numpy as np

from common.power_method import (diag_basis_maximiser, diag_basis_opnorm_max, diag_basis_whitened_op, exact_opnorm_2x2,
                          kron_certificate_dense, kron_maximiser, kron_opnorm_max, kron_whitened_op, inv_sqrt_psd,
                          kw_eps, lanczos_top, nearest_kronecker, polar, polar_ascent)

p = argparse.ArgumentParser()
p.add_argument("--mode", choices=["synthetic", "small", "full", "kfac", "nkp", "cert", "cert2", "lmhead", "lmhead_check"],
               default="synthetic")
p.add_argument("--ckpt", help="weights (.safetensors), --mode small / full")
p.add_argument("--step", type=int)
p.add_argument("--shard")
p.add_argument("--params", nargs="+", default=None,
               help="matrices of block --layer, relative to it (default: small c_q, c_fc, c_proj; full all six)")
p.add_argument("--S", type=int, default=None, help="tokens per window (default: small 1024, full 4096)")
p.add_argument("--W", type=int, default=None, help="windows (default: small 4, full 128)")
p.add_argument("--sub", type=int, nargs=2, default=[16, 12], help="small: rows x columns of the explicit sub-block")
p.add_argument("--restarts", type=int, default=50, help="small: random starts of polar ascent")
p.add_argument("--random", type=int, default=2, help="full: random starts of polar ascent")
p.add_argument("--iters", type=int, default=30, help="full: maximum polar steps per start (one product each)")
p.add_argument("--tol", type=float, default=1e-4, help="full: stop a start when its gap is below this")
p.add_argument("--power_tol", type=float, default=1e-3, help="full: power method tolerance (relative residual)")
p.add_argument("--recheck_grad", action="store_true",
               help="full: only redo the gradient's finite-difference check of matrices that already have a gradient")
p.add_argument("--samples", type=int, default=4, help="kfac: sampled targets per window")
p.add_argument("--nkp_iters", type=int, default=15, help="nkp: maximum power iterations (one sampled pass each)")
p.add_argument("--nkp_tol", type=float, default=1e-3, help="nkp: stop when B (x) A changes less than this (relative)")
p.add_argument("--nkp_samples", type=int, default=None, help="nkp: sampled targets per window (default --samples)")
p.add_argument("--nkp_estimator", choices=["auto", "token", "window"], default="auto",
               help="nkp: auto = token for c_q, attn.c_proj, c_fc, mlp.c_proj of the last block; window for c_k, c_v "
                    "and for every matrix of earlier blocks")
p.add_argument("--cert_factors", choices=["auto", "kfac", "refit"], default="auto",
               help="cert: factor pair (auto: the one with the lower floor, results in cert.json; kfac or refit: results in cert_kfac.json or cert_refit.json, so cert.json is kept)")
p.add_argument("--scout_steps", type=int, default=10, help="cert: Lanczos steps per damping in the scout")
p.add_argument("--scout_floor", type=float, default=3.0,
               help="cert: scout only dampings whose floor is within this factor of the smallest")
p.add_argument("--lanczos_steps", type=int, default=60, help="cert: Lanczos steps of the final certificate")
p.add_argument("--kw_delta", type=float, default=1e-3, help="cert: failure probability of the KW bound")
p.add_argument("--blend", type=float, nargs="+", default=[0.25, 0.5],
               help="cert2: blend exponents t of W = E^t K_d^(1-t) to scout (t = 0 is Phase 3)")
p.add_argument("--min_gain", type=float, default=0.05,
               help="cert2: run the final Lanczos only if the best scout beats Phase 3's best scout by this fraction")
p.add_argument("--no_model_start", action="store_true",
               help="cert2: skip polar ascent from the new model's maximiser (the new lower-bound start)")
p.add_argument("--layer", type=int, default=-1,
               help="block whose matrices are analysed (default -1: the last, 11); results in ..._L<layer>_...")
p.add_argument("--init", default=None, help="lmhead: warm start of the power method (an *_eigvec.npy of run_power.py)")
p.add_argument("--linf", type=float, nargs=2, default=None, metavar=("LO", "HI"),
               help="lmhead: bracket on L_inf of lm_head at this step (default: from sign_linf/results/linf_bounds)")
p.add_argument("--linf_rigorous", type=float, default=None, help="lmhead: rigorous upper bound on L_inf, if HI is not")
p.add_argument("--lm_dampings", type=float, nargs="+", default=[1.0, 0.1, 0.01, 0.001],
               help="lmhead: dampings d of the model (diag(b) + d max b I) (x) (A + d lambda_max(A) I) to scout")
p.add_argument("--chunk", type=int, default=1024, help="lmhead: tokens per chunk in the passes over the hidden states")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out", default="muon_op/results/opnorm")
args = p.parse_args()
FULL = args.mode in ("full", "kfac", "nkp", "cert", "cert2", "lmhead")
args.S = args.S or (4096 if FULL else 1024)
args.W = args.W or (128 if FULL else 4)
args.params = args.params or (["attn.c_q.weight", "attn.c_k.weight", "attn.c_v.weight", "attn.c_proj.weight",
                               "mlp.c_fc.weight", "mlp.c_proj.weight"] if FULL
                              else ["attn.c_q.weight", "mlp.c_fc.weight", "mlp.c_proj.weight"])

t0 = time.time()
log = lambda msg: print(f"[{time.time() - t0:6.0f} s] {msg}", flush=True)
rng = np.random.default_rng(args.seed)
failures = []


def check(name, passed, detail):
    log(f"   {'PASS' if passed else 'FAIL'}  {name}: {detail}")
    if not passed:
        failures.append(name)
    return {"name": name, "passed": bool(passed), "detail": detail}


def rand_psd(k, spread=1e3, rank=None):
    """Random PSD k x k with eigenvalues log-spaced over `spread` (rank < k: zero eigenvalues)."""
    Q, _ = np.linalg.qr(rng.standard_normal((k, k)))
    lam = np.logspace(0, -np.log10(spread), k)
    if rank is not None:
        lam[rank:] = 0
    return (Q * lam) @ Q.T


def analyse(Gm, m, n, restarts, label):
    """The bracket on an explicit (m n) x (m n) PSD operator: lower bounds by polar ascent, upper bounds by
    certificates, and the consistency checks between them."""
    Gm = (Gm + Gm.T) / 2
    Gop = lambda x: Gm @ x
    lam, vec = np.linalg.eigh(Gm)
    lmax, r = float(lam[-1]), min(m, n)
    B, A, kerr = nearest_kronecker(Gm, m, n)
    starts = {"top eigenvector": vec[:, -1].reshape(m, n), "U_B V_A^T": kron_maximiser(B, A)}
    starts |= {f"random {i}": rng.standard_normal((m, n)) for i in range(restarts)}
    runs = {}
    for name, Q0 in starts.items():
        res = polar_ascent(Gop, Q0, (m, n), iters=2000, tol=1e-10)
        runs[name] = {"value": res["value"], "products": res["products"], "gap": res["gap"],
                      "max_rel_drop": res["max_rel_drop"]}
    vals = np.array([r_["value"] for r_ in runs.values()])
    lower = float(vals.max())
    best_start = max(runs, key=lambda k: runs[k]["value"])
    # distinct local maxima (values within 1e-6 relative count as one)
    levels = []
    for v in sorted(vals, reverse=True):
        if not levels or v < levels[-1][0] * (1 - 1e-6):
            levels.append([v, 0])
        levels[-1][1] += 1
    certs = {"identity (trivial r lambda_max)": {"c": lmax, "kron_max": float(r), "upper_bound": r * lmax}}
    for damp in (0.0, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0):
        try:
            certs[f"nearest Kronecker, damp {damp:g}"] = kron_certificate_dense(Gm, B, A, damp)
        except AssertionError:
            certs[f"nearest Kronecker, damp {damp:g}"] = {"c": None, "kron_max": None, "upper_bound": None,
                                                          "note": "singular factor"}
    ubs = {k: c["upper_bound"] for k, c in certs.items() if c["upper_bound"] is not None}
    upper = min(ubs.values())
    log(f"{label}: lambda_max {lmax:.6e}; L_op in [{lower:.6e}, {upper:.6e}] (ratio {upper / lower:.4f}); "
        f"nearest Kronecker error {kerr:.3f}; best start '{best_start}'; "
        f"{sum(1 for v in vals if v >= lower * (1 - 1e-6))}/{len(vals)} starts reach it; "
        f"{len(levels)} distinct local maxima")
    for k, c in certs.items():
        if c["upper_bound"] is not None:
            log(f"   certificate {k:<34}: c {c['c']:.4e} x {c['kron_max']:.4e} = {c['upper_bound']:.6e}")
    chk = [check(f"{label}: polar ascent never decreases", max(r_["max_rel_drop"] for r_ in runs.values()) < 1e-10,
                 f"largest relative drop {max(r_['max_rel_drop'] for r_ in runs.values()):.1e}"),
           check(f"{label}: all runs at a fixed point", max(r_["gap"] for r_ in runs.values()) < 1e-8,
                 f"largest gap {max(r_['gap'] for r_ in runs.values()):.1e}"),
           check(f"{label}: lambda_max <= lower (eigenvector start)",
                 runs["top eigenvector"]["value"] >= lmax * (1 - 1e-10),
                 f"{runs['top eigenvector']['value']:.6e} vs {lmax:.6e}"),
           check(f"{label}: lower <= every certificate", all(lower <= u * (1 + 1e-10) for u in ubs.values()),
                 f"lower {lower:.6e}, smallest certificate {upper:.6e}")]
    return {"m": m, "n": n, "lambda_max": lmax, "trivial_upper": r * lmax, "lower": lower, "upper": upper,
            "ratio": upper / lower, "best_start": best_start, "nearest_kronecker_error": kerr,
            "local_maxima": [{"value": float(v), "starts": c} for v, c in levels], "runs": runs,
            "certificates": certs, "checks": chk}


def corner_tests(Gm, m, n, label, restarts=50):
    """2 x 2 corner (exact L_op) and first row (1 x n: L_op = lambda_max) of an explicit m x n operator."""
    out = {}
    i2 = [0, 1, n, n + 1]                                     # entries (0,0), (0,1), (1,0), (1,1)
    G4 = Gm[np.ix_(i2, i2)]
    ex, _ = exact_opnorm_2x2(G4)
    pa = max(polar_ascent(lambda x: G4 @ x, rng.standard_normal((2, 2)), (2, 2), iters=2000, tol=1e-12)["value"]
             for _ in range(restarts))
    out["2x2"] = {"exact": ex, "polar_ascent_best": pa,
                  "check": check(f"{label}: 2 x 2 polar ascent reaches the exact L_op",
                                 abs(pa - ex) <= 1e-8 * ex, f"exact {ex:.8e}, polar ascent {pa:.8e}")}
    G1 = Gm[:n, :n]
    lm = float(np.linalg.eigvalsh(G1)[-1])
    v1 = polar_ascent(lambda x: G1 @ x, rng.standard_normal((1, n)), (1, n), iters=5000, tol=1e-12)["value"]
    out["1xn"] = {"lambda_max": lm, "polar_ascent": v1,
                  "check": check(f"{label}: 1 x n polar ascent = lambda_max", abs(v1 - lm) <= 1e-6 * lm,
                                 f"lambda_max {lm:.8e}, polar ascent {v1:.8e}")}
    return out


def synthetic():
    res = {}
    log("a. flattening convention")
    m, n = 5, 3
    D, B, A = rng.standard_normal((m, n)), rand_psd(m), rand_psd(n)
    x = D.reshape(-1)
    lhs, rhs = np.trace(B @ D @ A @ D.T), x @ np.kron(B, A) @ x
    res["a"] = check("tr(B D A D^T) = x^T kron(B, A) x", abs(lhs - rhs) <= 1e-12 * abs(lhs),
                     f"{lhs:.12e} vs {rhs:.12e}")

    log("b. pure Kronecker: closed form")
    res["b"] = {}
    for m, n in ((7, 5), (5, 7)):
        B, A = rand_psd(m, 1e2), rand_psd(n, 1e2)
        Gm = np.kron(B, A)
        closed = kron_opnorm_max(np.linalg.eigvalsh(B), np.linalg.eigvalsh(A))
        Dst = kron_maximiser(B, A)
        at = float(Dst.reshape(-1) @ Gm @ Dst.reshape(-1))
        sampled = max(float(Q.reshape(-1) @ Gm @ Q.reshape(-1))
                      for Q in (polar(rng.standard_normal((m, n))) for _ in range(20000)))
        an = analyse(Gm, m, n, 100, f"b. kron {m}x{n}")
        res["b"][f"{m}x{n}"] = {"closed_form": closed, "at_U_B_V_A": at, "best_of_20000_random": sampled,
                                "analysis": an, "checks": [
            check(f"b. {m}x{n}: value at U_B V_A^T = closed form", abs(at - closed) <= 1e-10 * closed,
                  f"{at:.10e} vs {closed:.10e}"),
            check(f"b. {m}x{n}: 20000 random semi-orthogonal <= closed form", sampled <= closed * (1 + 1e-12),
                  f"best {sampled:.6e} ({sampled / closed:.4f} of it)"),
            check(f"b. {m}x{n}: polar ascent reaches, never exceeds, the closed form",
                  abs(an["lower"] - closed) <= 1e-9 * closed, f"{an['lower']:.10e}"),
            check(f"b. {m}x{n}: nearest Kronecker certificate is exact (c = 1)",
                  abs(an["certificates"]["nearest Kronecker, damp 0"]["upper_bound"] - closed) <= 1e-8 * closed,
                  f"{an['certificates']['nearest Kronecker, damp 0']['upper_bound']:.10e}")]}

    log("c. Kronecker + low rank + noise")
    m, n = 6, 4
    k = m * n
    Lr = rng.standard_normal((k, 3))
    Gm = np.kron(rand_psd(m, 1e2), rand_psd(n, 1e2)) + 0.3 * Lr @ Lr.T / k + 0.01 * rand_psd(k, 1e1)
    an = analyse(Gm, m, n, 200, "c. general 6x4")
    B, A, _ = nearest_kronecker(Gm, m, n)
    Bm, _ = inv_sqrt_psd(B, 1e-3)
    Am, _ = inv_sqrt_psd(A, 1e-3)
    xx = rng.standard_normal(k)
    W = np.kron(Bm, Am)
    e1, e2 = kron_whitened_op(lambda y: Gm @ y, Bm, Am, (m, n))(xx), W @ Gm @ W @ xx
    res["c"] = {"analysis": an, "corners": corner_tests(Gm, m, n, "c. general 6x4"),
                "whitened": check("c. whitened operator = explicit kron form",
                                  np.linalg.norm(e1 - e2) <= 1e-12 * np.linalg.norm(e2),
                                  f"relative difference {np.linalg.norm(e1 - e2) / np.linalg.norm(e2):.1e}")}

    log("d. 2 x 2: exact formula against a scan of O(2) and polar ascent (20 random operators)")
    th = np.linspace(0, 2 * np.pi, 20001)
    c_, s_ = np.cos(th), np.sin(th)
    worst_scan, worst_pa = 0.0, 0.0
    for _ in range(20):
        G4 = rand_psd(4, 1e2)
        ex, _ = exact_opnorm_2x2(G4)
        rot = np.stack([c_, -s_, s_, c_], 1)
        ref = np.stack([c_, s_, s_, -c_], 1)
        scan = max(np.einsum("ij,jk,ik->i", M, G4, M).max() for M in (rot, ref))
        pa = max(polar_ascent(lambda x: G4 @ x, rng.standard_normal((2, 2)), (2, 2), iters=2000, tol=1e-12)["value"]
                 for _ in range(30))
        worst_scan = max(worst_scan, (ex - scan) / ex, (scan - ex) / ex * 1e3)   # scan above exact counts 1000x
        worst_pa = max(worst_pa, abs(pa - ex) / ex)
    res["d"] = [check("d. scan of O(2) matches the exact formula (scan never above)", worst_scan < 1e-6,
                      f"worst relative difference {worst_scan:.1e}"),
                check("d. polar ascent (30 starts) reaches the exact 2 x 2 value", worst_pa < 1e-9,
                      f"worst relative difference {worst_pa:.1e}")]

    log("e. m x 1: Euclidean ball, L_op = lambda_max")
    G6 = rand_psd(6, 1e2)
    v = polar_ascent(lambda x: G6 @ x, rng.standard_normal((6, 1)), (6, 1), iters=5000, tol=1e-12)["value"]
    lm = float(np.linalg.eigvalsh(G6)[-1])
    res["e"] = check("e. 6 x 1: polar ascent = lambda_max", abs(v - lm) <= 1e-8 * lm, f"{v:.10e} vs {lm:.10e}")

    log("f. model diagonal in a Kronecker eigenbasis (Phase 3b): L_op = maximum weight matching")
    orth = lambda k: np.linalg.qr(rng.standard_normal((k, k)))[0]
    worst = 0.0
    for _ in range(20):
        U2, V2, W2 = orth(2), orth(2), rng.random((2, 2)) ** 3
        T = np.kron(U2, V2)
        ex, _ = exact_opnorm_2x2(T @ np.diag(W2.reshape(-1)) @ T.T)
        worst = max(worst, abs(ex - diag_basis_opnorm_max(W2)[0]) / ex)
    res["f"] = [check("f. 2 x 2: matching = exact L_op (20 random models)", worst < 1e-10,
                      f"worst relative difference {worst:.1e}")]
    for m, n in ((5, 3), (3, 5), (4, 4)):
        U, V, W = orth(m), orth(n), rng.random((m, n)) ** 3
        T = np.kron(U, V)
        Gm = T @ np.diag(W.reshape(-1)) @ T.T
        val, rc = diag_basis_opnorm_max(W)
        Dm = diag_basis_maximiser(U, V, rc, (m, n))
        at = float(Dm.reshape(-1) @ Gm @ Dm.reshape(-1))
        sampled = max(float(Q.reshape(-1) @ Gm @ Q.reshape(-1))
                      for Q in (polar(rng.standard_normal((m, n))) for _ in range(20000)))
        pa = max(polar_ascent(lambda x: Gm @ x, rng.standard_normal((m, n)), (m, n), iters=2000, tol=1e-12)["value"]
                 for _ in range(50))
        lb_, la_ = rng.random(m) ** 2, rng.random(n) ** 2
        kr = diag_basis_opnorm_max(np.outer(lb_, la_))[0]
        Mh = T @ np.diag(1 / np.sqrt(W.reshape(-1))) @ T.T
        xx = rng.standard_normal(m * n)
        e1, e2 = diag_basis_whitened_op(lambda y: Gm @ y, U, V, W, (m, n))(xx), Mh @ Gm @ Mh @ xx
        res["f"] += [
            check(f"f. {m}x{n}: value at U P V^T = matching, ||U P V^T||_op = 1",
                  abs(at - val) <= 1e-10 * val and abs(np.linalg.norm(Dm, 2) - 1) < 1e-12, f"{at:.10e} vs {val:.10e}"),
            check(f"f. {m}x{n}: 20000 random semi-orthogonal and 50 polar-ascent runs <= matching",
                  max(sampled, pa) <= val * (1 + 1e-10), f"best random {sampled / val:.4f}, polar ascent {pa / val:.10f} of it"),
            check(f"f. {m}x{n}: W = lam_B lam_A^T gives the Kronecker closed form",
                  abs(kr - kron_opnorm_max(lb_, la_)) <= 1e-12 * kr, f"{kr:.10e}"),
            check(f"f. {m}x{n}: whitened operator = explicit M^-1/2 G M^-1/2",
                  np.linalg.norm(e1 - e2) <= 1e-10 * np.linalg.norm(e2),
                  f"relative difference {np.linalg.norm(e1 - e2) / np.linalg.norm(e2):.1e}")]
    return res


def strip(o):
    """JSON-safe copy (numpy scalars to float)."""
    if isinstance(o, dict):
        return {k: strip(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [strip(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


# ------------------------------------------------ the unembedding (--mode lmhead)
# lm_head maps the final hidden state h_t (d) to logits z_t = 30 tanh(W h_t / 30) (V). For a direction X (V x d),
# J_t X = D_t (X h_t) with D_t = diag(1 - T_t^2), T_t = tanh(W h_t / 30), and <X, G X> = mean_t u_t^T H_t u_t,
# u_t = D_t X h_t, H_t = diag(p_t) - p_t p_t^T. Flattened row-major, J_t = diag(D_t) (x) h_t^T.


def lmhead_factors(Wt, hs, chunk=1024):
    """One pass over the hidden states hs (list of S x d tensors) for lm_head weights Wt (V x d):
    A = mean h h^T; A_c = mean c_t h h^T with c_t = min(max_k p_tk, 1/2) max_k (1 - T_tk^2)^2, so that
    G <= I (x) A_c; b_k = mean p_tk (1 - T_tk^2)^2, the output factor of the product model diag(b) (x) A.
    Runs on Wt's device (CPU in the tests)."""
    import torch
    dev, (V, d) = Wt.device, Wt.shape
    A = torch.zeros(d, d, dtype=torch.float64, device=dev)
    Ac = torch.zeros(d, d, dtype=torch.float64, device=dev)
    b = torch.zeros(V, dtype=torch.float64, device=dev)
    N, c_sum = 0, 0.0
    for h_all in hs:
        for c0 in range(0, len(h_all), chunk):
            H = h_all[c0 : c0 + chunk].to(dev, Wt.dtype)
            T = torch.tanh(H @ Wt.T / 30)
            P = torch.softmax(30 * T, dim=1)
            D2 = (1 - T * T) ** 2
            c = torch.clamp(P.max(1).values, max=0.5) * D2.max(1).values
            H64 = H.double()
            A += H64.T @ H64
            Ac += (H64 * c.double()[:, None]).T @ H64
            b += (P * D2).sum(0, dtype=torch.float64)
            N += len(H)
            c_sum += float(c.double().sum())
            del T, P, D2
    return {"A": (A / N).cpu().numpy(), "Ac": (Ac / N).cpu().numpy(), "b": (b / N).cpu().numpy(), "N": N,
            "c_mean": c_sum / N}


def diag_kron_whitened_op(Gop, sb, Am, shape):
    """x -> M^-1/2 G M^-1/2 x for M = diag(1 / sb^2) (x) Am^-2, i.e. D -> diag(sb) G(diag(sb) D Am) Am."""
    def op(x):
        D = (sb[:, None] * np.asarray(x, dtype=np.float64).reshape(shape)) @ Am
        Y = np.asarray(Gop(D.reshape(-1)), dtype=np.float64).reshape(shape)
        return ((sb[:, None] * Y) @ Am).reshape(-1)
    return op


def lm_models(fac, dampings):
    """The candidate models M = B (x) A for the certificate: name -> (diag of B, A (d x d)); B is diagonal."""
    V = len(fac["b"])
    models = {"identity": (np.ones(V), fac["Ac"])}
    lamA = np.linalg.eigvalsh(fac["A"])[-1]
    for dmp in dampings:
        models[f"diag {dmp:g}"] = (fac["b"] + dmp * fac["b"].max(), fac["A"] + dmp * lamA * np.eye(len(fac["A"])))
    return models


def lm_model_parts(bd, Ad):
    """(sb, Am, L_op(M)) of M = diag(bd) (x) Ad: M^-1/2 = diag(sb) (x) Am, L_op(M) = sum_i lambda_i(B) lambda_i(A)."""
    lam, Vm = np.linalg.eigh((Ad + Ad.T) / 2)
    assert lam.min() > 0 and bd.min() > 0, "singular model"
    return 1 / np.sqrt(bd), (Vm / np.sqrt(lam)) @ Vm.T, kron_opnorm_max(bd, lam)


def lmhead_explicit(W, Hs):
    """Explicit G (V d x V d), float64, for small W (V x d) and hidden states Hs (N x d): the tests' reference."""
    V, d = W.shape
    G = np.zeros((V * d, V * d))
    Hts = []
    for h in Hs:
        T = np.tanh(W @ h / 30)
        p_ = np.exp(30 * T - (30 * T).max())
        p_ /= p_.sum()
        Ht = np.diag(p_) - np.outer(p_, p_)
        J = np.kron(np.diag(1 - T * T), h[None, :])
        G += J.T @ Ht @ J
        Hts.append((p_, Ht))
    return G / len(Hs), Hts


def lmhead_synthetic():
    """CPU tests of steps 4 and 5 of --mode lmhead on small explicit operators."""
    import torch
    res = []
    # the bound on the softmax Hessian, on the cases that make it tight
    worst = 0.0
    cases = [np.array([0.5, 0.5]), np.array([0.9, 0.1]), np.array([1.0, 0.0, 0.0])] + \
            [np.ones(k) / k for k in range(2, 12)] + [rng.dirichlet(np.full(20, a)) for a in (0.01, 0.1, 1, 10) for _ in range(25)]
    for p_ in cases:
        lm = np.linalg.eigvalsh(np.diag(p_) - np.outer(p_, p_))[-1]
        worst = max(worst, lm - min(p_.max(), 0.5))
    res.append(check("lm. lambda_max(diag(p) - p p^T) <= min(max p, 1/2)", worst <= 1e-12,
                     f"largest excess over {len(cases)} distributions {worst:.1e} (two-point (1/2, 1/2): equality)"))
    for (V, d, N, scale) in [(9, 4, 40, 3.0), (6, 6, 30, 20.0), (11, 3, 25, 0.5)]:
        lab = f"lm {V}x{d}"
        W = scale * rng.standard_normal((V, d)) / np.sqrt(d)
        Hs = rng.standard_normal((N, d)) * rng.uniform(0.3, 3, (N, 1))
        G, Hts = lmhead_explicit(W, Hs)
        hs = [torch.from_numpy(Hs[: N // 2]), torch.from_numpy(Hs[N // 2 :])]          # two "windows"
        fac = lmhead_factors(torch.from_numpy(W), hs, chunk=7)
        T = np.tanh(Hs @ W.T / 30)
        P = np.exp(30 * T - (30 * T).max(1, keepdims=True))
        P /= P.sum(1, keepdims=True)
        c = np.minimum(P.max(1), 0.5) * ((1 - T * T) ** 2).max(1)
        ref = {"A": Hs.T @ Hs / N, "Ac": (Hs * c[:, None]).T @ Hs / N, "b": (P * (1 - T * T) ** 2).mean(0)}
        err = max(np.abs(fac[k] - v).max() / np.abs(v).max() for k, v in ref.items())
        res.append(check(f"{lab}: lmhead_factors = explicit formulas (chunks across windows)", err < 1e-12,
                         f"largest relative difference {err:.1e}"))
        Mid = np.kron(np.eye(V), fac["Ac"])
        lmin = float(np.linalg.eigvalsh(Mid - G)[0])
        res.append(check(f"{lab}: G <= I (x) A_c", lmin >= -1e-12 * np.abs(G).max(), f"smallest eigenvalue {lmin:.2e}"))
        Gop = lambda x, G=G: G @ x
        ev, evec = np.linalg.eigh(G)
        lmax = float(ev[-1])
        lower = max(polar_ascent(Gop, Q0, (V, d), iters=500, tol=1e-12)["value"]
                    for Q0 in [evec[:, -1].reshape(V, d)] + [rng.standard_normal((V, d)) for _ in range(40)])
        tr = float(np.trace(fac["Ac"]))
        res.append(check(f"{lab}: lambda_max <= polar ascent <= tr(A_c)", lmax <= lower * (1 + 1e-10) and lower <= tr,
                         f"{lmax:.6e} <= {lower:.6e} <= {tr:.6e}"))
        for mname, (bd, Ad) in lm_models(fac, [1.0, 0.01]).items():
            Ad = Ad + (1e-9 * np.trace(Ad) / d * np.eye(d) if mname == "identity" else 0)
            sb, Am, Lm = lm_model_parts(bd, Ad)
            Wh = np.kron(np.diag(sb), Am)
            e1 = np.stack([diag_kron_whitened_op(Gop, sb, Am, (V, d))(np.eye(V * d)[i]) for i in range(V * d)], 1)
            e2 = Wh @ G @ Wh
            cexact = float(np.linalg.eigvalsh(e2)[-1])
            M = np.kron(np.diag(bd), Ad)
            Dm = kron_maximiser(np.diag(bd), Ad)
            res += [check(f"{lab} {mname}: whitened operator = explicit M^-1/2 G M^-1/2",
                          np.linalg.norm(e1 - e2) <= 1e-10 * np.linalg.norm(e2),
                          f"relative difference {np.linalg.norm(e1 - e2) / np.linalg.norm(e2):.1e}"),
                    check(f"{lab} {mname}: L_op(M) closed form attained and not exceeded by polar ascent on M",
                          abs(Dm.reshape(-1) @ M @ Dm.reshape(-1) - Lm) <= 1e-9 * Lm and
                          polar_ascent(lambda x: M @ x, rng.standard_normal((V, d)), (V, d), iters=300,
                                       tol=1e-12)["value"] <= Lm * (1 + 1e-9),
                          f"{Lm:.6e}"),
                    check(f"{lab} {mname}: certificate c L_op(M) >= lower bound", cexact * Lm >= lower * (1 - 1e-10),
                          f"{cexact * Lm:.6e} (c = {cexact:.4f}) vs {lower:.6e}")]
            if mname == "identity":
                res.append(check(f"{lab}: identity model has c <= 1", cexact <= 1 + 1e-6, f"c = {cexact:.6f}"))
    return res


out_root = Path(args.out)
out_root.mkdir(parents=True, exist_ok=True)
if args.mode in ("lmhead", "lmhead_check"):
    lm_syn = lmhead_synthetic()
    (out_root / "lmhead_synthetic.json").write_text(json.dumps(strip({"results": lm_syn, "failures": list(failures)}),
                                                               indent=2))
    log(f"lmhead tests: {len(failures)} failures; saved {out_root / 'lmhead_synthetic.json'}")
    if args.mode == "lmhead" and failures:
        log("not running on the checkpoint: the tests failed")
        sys.exit(1)
syn = synthetic()
(out_root / "synthetic.json").write_text(json.dumps(strip({"config": vars(args), "results": syn,
                                                           "failures": list(failures)}), indent=2))
log(f"synthetic: {len(failures)} failures; saved {out_root / 'synthetic.json'}")

if args.mode in ("small", "full", "kfac", "nkp", "cert", "cert2"):
    import torch
    import torch.nn.functional as F
    from torch.func import functional_call
    from common.gpt_model import norm
    from common.load import load_model
    from common.power_method import power_iteration
    from common.prox_hvp import (block_mask, cache_last_block, make_matvec_last_block, make_matvec_tail, tail_context,
                                 tail_loss_backward)

    assert args.ckpt and args.step is not None and args.shard, f"--mode {args.mode} needs --ckpt, --step, --shard"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    header = np.fromfile(args.shard, dtype=np.int32, count=256)
    assert header[0] == 20240520 and header[1] == 1, "not a valid shard"
    tokens = np.fromfile(args.shard, dtype=np.uint16, count=int(header[2]), offset=256 * 4)
    attn_blocksize = int(64 * ((args.step / 1530 * (1792 - 64) + 64) // 64))
    starts = np.linspace(0, len(tokens) - args.S - 1, args.W).astype(int)     # same windows as run_power.py
    windows = [torch.from_numpy(tokens[s : s + args.S].astype(np.int64)).cuda() for s in starts]
    targets = [torch.from_numpy(tokens[s + 1 : s + args.S + 1].astype(np.int64)).cuda() for s in starts]
    model = load_model(args.ckpt, bf16_embeddings=True)
    model.requires_grad_(False)
    n_layer = len(model.transformer.h)
    layer = args.layer % n_layer
    LAST = layer == n_layer - 1
    blk, head = model.transformer.h[layer], model.lm_head
    params = dict(blk.named_parameters())
    tag_of = lambda name: re.sub(r"[^A-Za-z0-9]+", "-", name.replace(".weight", "")).strip("-")
    if LAST:
        # the last block: its inputs are cached once, and each product runs only the block and lm_head
        cache = cache_last_block(model, windows, attn_blocksize)
        make_mv = lambda names, dtype=torch.float32: make_matvec_last_block(model, names, windows, cache,
                                                                             attn_blocksize, dtype=dtype)

        def logits_of(p_, i):
            """Soft-capped logits (S x V) of window i with the last block's parameters p_."""
            x, vi, x0 = (t.cuda() for t in cache[i])
            mask = block_mask(windows[i], attn_blocksize)
            return (30 * torch.tanh(head(norm(functional_call(blk, p_, (x, vi, x0, mask)))) / 30))[0]
        log(f"{args.mode}: layer {layer}, {args.W} windows x {args.S} tokens cached")
    else:
        # an earlier block: every matrix reaches later positions through the later attention layers, and the
        # function runs from block `layer` to the logits (tail_body, tail_head), the earlier blocks recomputed per window
        assert args.mode != "small", "--mode small needs float64 products, available only for the last block"

        def make_mv(names, dtype=torch.float32):
            assert dtype == torch.float32, "products below the last block are float32 only"
            return make_matvec_tail(model, layer, names, windows, attn_blocksize)

        # loss_grad and sample_pass use tail_loss_backward: logits in chunks of tokens, later blocks checkpointed
        log(f"{args.mode}: layer {layer} of {n_layer}, {args.W} windows x {args.S} tokens, earlier blocks "
            f"recomputed per window")

    def loss_grad(name, Wmat, idx, want_grad):
        """Mean cross-entropy over the windows idx, as GPT.forward computes it (soft-capped logits), with the matrix
        `name` of block `layer` set to Wmat; with want_grad also its gradient there. G is the Gauss-Newton matrix of
        this same function (make_mv: 1/S per window, mean over windows)."""
        p_ = {name: Wmat.detach().clone().requires_grad_(want_grad)}
        total = 0.0
        for i in idx:
            if not LAST:
                ctx = tail_context(model, layer, windows[i], attn_blocksize)
                total += tail_loss_backward(model, layer, p_, ctx, lambda z, c0, c1: targets[i][c0:c1],
                                            1 / (len(windows[i]) * len(idx)), want_grad)
                continue
            with torch.set_grad_enabled(want_grad):
                z = logits_of(p_, i)
                loss = F.cross_entropy(z.float(), targets[i]) / len(idx)
                if want_grad:
                    loss.backward()
            total += loss.item()
        return total, (p_[name].grad.double().cpu().numpy() if want_grad else None)


    def fd_check(name, tag):
        """Gradient on 4 windows against central differences along its own direction, at step h0 (loss change
        ~3e-3) and h0/4, h0/16. The truncation error of a central difference is O(h^2), so it should shrink ~16x
        per step until float32 rounding takes over; the check passes if the smallest error is below 1%."""
        W0 = params[name].detach()
        _, g4 = loss_grad(name, W0, range(4), True)
        ng = np.linalg.norm(g4)
        u = torch.from_numpy(g4 / ng).to(W0)
        h0 = 3e-3 / ng
        fds, errs = [], []
        for h in (h0, h0 / 4, h0 / 16):
            lp = loss_grad(name, W0 + h * u, range(4), False)[0]
            lm = loss_grad(name, W0 - h * u, range(4), False)[0]
            fds.append((lp - lm) / (2 * h))
            errs.append(abs(fds[-1] - ng) / ng)
        detail = (f"|g4| = {ng:.6e}; central differences at h0 = {h0:.2e}, h0/4, h0/16: "
                  + ", ".join(f"{f:.6e}" for f in fds) + "; relative errors " + ", ".join(f"{e:.1e}" for e in errs))
        chk = check(f"{tag}: gradient vs central difference (4 windows)", min(errs) <= 1e-2, detail)
        return chk | {"g4_norm": ng, "h0": h0, "fd": fds, "rel_errors": errs} if isinstance(chk, dict) else chk

if args.mode == "small":
    k, l = args.sub
    log(f"real sub-blocks of {k} x {l}")
    for name in args.params:
        f0 = len(failures)
        m, n = params[name].shape
        nn = m * n
        mv32, _ = make_mv([name])
        log(f"{name} ({m} x {n}): top eigenvector of G on these windows (float32 power method)")
        hist, v = power_iteration(mv32, nn, iters=80, tol=1e-3, seed=args.seed, min_iters=5)
        V = v.reshape(m, n)
        rows = np.argsort(-(V ** 2).sum(1))[:k]
        cols = np.argsort(-(V ** 2).sum(0))[:l]
        idx = (rows[:, None] * n + cols[None, :]).reshape(-1)
        mv64, _ = make_mv([name], dtype=torch.float64)
        Gs = np.zeros((k * l, k * l))
        ts = time.time()
        for j, i in enumerate(idx):
            e = np.zeros(nn)
            e[i] = 1.0
            Gs[:, j] = mv64(e)[idx]
        log(f"   explicit {k * l} x {k * l} sub-block from {k * l} float64 products ({time.time() - ts:.0f} s)")
        del mv64
        torch.cuda.empty_cache()
        asym = float(np.linalg.norm(Gs - Gs.T) / np.linalg.norm(Gs))
        Gs = (Gs + Gs.T) / 2
        lmin = float(np.linalg.eigvalsh(Gs)[0])
        tag = tag_of(name)
        label = f"{tag} {k}x{l}"
        chk = [check(f"{label}: sub-block symmetric", asym < 1e-10, f"relative asymmetry {asym:.1e}"),
               check(f"{label}: sub-block PSD", lmin > -1e-12 * np.abs(Gs).max(), f"smallest eigenvalue {lmin:.3e}")]
        an = analyse(Gs, k, l, args.restarts, label)
        corners = corner_tests(Gs, k, l, label)
        outdir = out_root / f"step{args.step:06d}_L{layer}_{tag}"
        outdir.mkdir(parents=True, exist_ok=True)
        np.save(outdir / "small_block.npy", Gs)
        rec = {"config": vars(args), "param": f"transformer.h.{layer}.{name}", "shape": [int(m), int(n)],
               "full_lambda_max_small_windows": hist["lambda"][-1], "power_iterations": len(hist["lambda"]),
               "rows": rows.tolist(), "cols": cols.tolist(), "asymmetry": asym, "smallest_eigenvalue": lmin,
               "checks": chk, "analysis": an, "corners": corners, "failures": failures[f0:]}
        (outdir / "small.json").write_text(json.dumps(strip(rec), indent=2))
        log(f"   saved {outdir / 'small.json'}")

if args.mode == "full":
    table = []
    for pi, name in enumerate(args.params):
        m, n = params[name].shape
        nn, r, tag = m * n, min(m, n), tag_of(name)
        outdir = out_root / f"step{args.step:06d}_L{layer}_{tag}"
        outdir.mkdir(parents=True, exist_ok=True)
        fjson = outdir / "full.json"
        rec = json.loads(fjson.read_text()) if fjson.exists() else {}
        if args.recheck_grad:
            if "gradient" in rec:
                log(f"{name}: gradient check again")
                rec["gradient"]["fd_check"] = fd_check(name, tag)
                fjson.write_text(json.dumps(strip(rec), indent=2))
            else:
                log(f"{name}: no gradient yet, skipped")
            if rec.get("done"):
                table.append(rec)
            continue
        if rec.get("done"):
            log(f"{name}: done before ({fjson}), skipped")
            table.append(rec)
            continue
        rec |= {"config": vars(args), "param": f"transformer.h.{layer}.{name}", "shape": [int(m), int(n)]}
        rec.setdefault("runs", {})
        save = lambda: fjson.write_text(json.dumps(strip(rec), indent=2))
        nprod = {"k": 0, "sec": 0.0}
        mv_raw, _ = make_mv([name])

        def mv(x):
            ts = time.time()
            if nprod["k"] == 0:
                torch.cuda.reset_peak_memory_stats()
            y = mv_raw(x)
            nprod["k"] += 1
            nprod["sec"] += time.time() - ts
            if nprod["k"] == 1:
                free, total = torch.cuda.mem_get_info()
                log(f"   first product: {time.time() - ts:.0f} s for {len(windows)} windows; peak GPU memory of this "
                    f"process {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB (reserved "
                    f"{torch.cuda.max_memory_reserved() / 2**30:.1f}), device {(total - free) / 2**30:.1f} of "
                    f"{total / 2**30:.1f} GiB in use")
            return y

        # 1. top eigenvector (run_groups.sh did not keep it)
        if "power" in rec and (outdir / "top_eigvec.npy").exists():
            v = np.load(outdir / "top_eigvec.npy").astype(np.float64)
        else:
            log(f"{name} ({m} x {n}): 1. top eigenvector of G (power method)")
            hist, v = power_iteration(mv, nn, iters=100, tol=args.power_tol, seed=args.seed)
            np.save(outdir / "top_eigvec.npy", v.astype(np.float32))
            rec["power"] = {"lambda_max": hist["lambda"][-1], "iterations": len(hist["lambda"]),
                            "rel_resid": hist["rel_resid"][-1]}
            save()
        lmax = rec["power"]["lambda_max"]
        log(f"{name}: lambda_max = {lmax:.6e}; so {lmax:.6e} <= L_op <= {r * lmax:.6e} (r = {r})")

        # 2. gradient and the one-step numbers of GD
        if "gradient" in rec and (outdir / "grad.npy").exists():
            g = np.load(outdir / "grad.npy").astype(np.float64)
        else:
            log(f"{name}: 2. gradient on all windows, checked by a central difference on 4")
            W0 = params[name].detach()
            loss, g = loss_grad(name, W0, range(len(windows)), True)
            fd_chk = fd_check(name, tag)
            gGg = float(g.reshape(-1) @ mv(g.reshape(-1)))
            sv = np.linalg.svd(g, compute_uv=False)
            f2 = float(sv @ sv)
            rec["gradient"] = {"loss": loss, "fro": f2 ** 0.5, "nuclear": float(sv.sum()), "op": float(sv[0]),
                               "stable_rank": f2 / sv[0] ** 2, "fd_check": fd_chk,
                               "gd_curvature_along_g": gGg / f2, "gd_best_decrease": f2 ** 2 / (2 * gGg),
                               "gd_guaranteed_decrease": f2 / (2 * lmax)}
            np.save(outdir / "grad.npy", g.astype(np.float32))
            save()
        gr = rec["gradient"]
        log(f"{name}: loss {gr['loss']:.6f}; |g|_F {gr['fro']:.4e}, |g|_* {gr['nuclear']:.4e}, |g|_op {gr['op']:.4e}; "
            f"GD: curvature along g {gr['gd_curvature_along_g']:.4e}, best decrease {gr['gd_best_decrease']:.4e}")

        # 3. polar ascent
        rng_p = np.random.default_rng([args.seed, pi])
        starts_ = {"top eigenvector": v.reshape(m, n), "polar(g)": polar(g)}
        starts_ |= {f"random {i}": rng_p.standard_normal((m, n)) for i in range(args.random)}
        for sname, Q0 in starts_.items():
            if sname in rec["runs"]:
                continue
            log(f"{name}: 3. polar ascent from {sname}")
            ts = time.time()
            res = polar_ascent(mv, Q0, (m, n), iters=args.iters, tol=args.tol, log=log)
            best_before = max((r_["value"] for r_ in rec["runs"].values()), default=-np.inf)
            rec["runs"][sname] = {"value": res["value"], "start_value": res["values"][0], "products": res["products"],
                                  "gap": res["gap"], "converged": bool(res["gap"] < args.tol),
                                  "max_rel_drop": res["max_rel_drop"], "values": res["values"],
                                  "minutes": (time.time() - ts) / 60}
            if res["value"] > best_before:
                np.save(outdir / "best_Q.npy", res["Q"].astype(np.float32))
                rec["best_start"] = sname
            save()
            log(f"   {sname}: {res['values'][0]:.6e} -> {res['value']:.6e} in {res['products']} products, "
                f"gap {res['gap']:.1e}")

        vals = {k_: r_["value"] for k_, r_ in rec["runs"].items()}
        lower = max(vals.values())
        q_g = rec["runs"]["polar(g)"]["start_value"]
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
        rec |= {"products": rec.get("products", 0) + nprod["k"],
                "product_minutes": rec.get("product_minutes", 0) + nprod["sec"] / 60, "done": True}
        save()
        log(f"{name}: L_op >= {lower:.6e} = {lower / lmax:.4f} lambda_max (best start '{rec['best_start']}', "
            f"{rec['agreeing_starts']}/{len(vals)} starts within 0.1%); Muon: curvature along polar(g) {q_g:.4e}, "
            f"best decrease {rec['muon_step']['best_decrease']:.4e}")
        table.append(rec)
        del mv_raw
        torch.cuda.empty_cache()

    print(f"\n{'matrix':<20} {'shape':>11} {'lambda_max':>11} {'L_op >=':>11} {'/lam_max':>9} {'agree':>6} "
          f"{'q(polar g)':>11} {'GD best':>10} {'Muon best':>10} {'products':>8}")
    for rec in table:
        gr, ms = rec["gradient"], rec["muon_step"]
        print(f"{rec['param'].split('.', 3)[-1]:<20} {'x'.join(map(str, rec['shape'])):>11} "
              f"{rec['power']['lambda_max']:11.4e} {rec['lower']:11.4e} {rec['lower_over_lambda_max']:9.4f} "
              f"{rec['agreeing_starts']:>3}/{rec['starts']:<2} {ms['curvature_along_polar_g']:11.4e} "
              f"{gr['gd_best_decrease']:10.3e} {ms['best_decrease']:10.3e} {rec['products']:>8}")

if args.mode in ("kfac", "nkp", "cert", "cert2"):
    # G = mean_w (1/S) sum_tau J_tau^T H_tau J_tau with H_tau = diag(p) - p p^T the Hessian of the cross-entropy in
    # the soft-capped logits z. With targets y_tau sampled from softmax(z_tau), independently, the gradient g^ of the
    # SUMMED loss satisfies E[g^ g^^T] = sum_tau J^T H J, so (1/S) E[<g^, D>^2] = <D, G_w D> exactly. For a linear
    # layer y_t = W x_t, g^ = sum_t delta_t x_t^T (delta_t = d loss / d y_t), row-major flattening.
    def phase_dir(name):
        return out_root / f"step{args.step:06d}_L{layer}_{tag_of(name)}"

    ph1 = {}
    for name in args.params:
        f1 = phase_dir(name) / "full.json"
        assert f1.exists() and json.loads(f1.read_text()).get("done"), f"{name}: run --mode full first ({f1})"
        ph1[name] = json.loads(f1.read_text())

    def probes_of(name):
        """Phase 1's vectors with their exact <D, G D>: top eigenvector, best polar-ascent Q, gradient."""
        d, r1 = phase_dir(name), ph1[name]
        m, n = params[name].shape
        v = np.load(d / "top_eigvec.npy").astype(np.float64).reshape(m, n)
        g = np.load(d / "grad.npy").astype(np.float64)
        gr = r1["gradient"]
        return {"top eigenvector": (v / np.linalg.norm(v), r1["power"]["lambda_max"]),
                "best Q": (np.load(d / "best_Q.npy").astype(np.float64), r1["lower"]),
                "gradient": (g, gr["gd_curvature_along_g"] * gr["fro"] ** 2)}

    def sample_pass(need, samples, consume, label):
        """One pass over the windows, `samples` sampled-target backward passes per window, with the same autograd
        path as loss_grad (Phase 1): a fresh forward per sample, a plain loss.backward(), the global RNG; the output
        gradients are read by tensor hooks. consume(nm, xs, dl, s) receives each matrix's input x (S x n) and output
        gradient delta (S x m) in float64. The RNG is reseeded, so every pass draws the same targets.
        Returns the number of tokens (windows x S)."""
        ts = time.time()
        mods = {nm: blk.get_submodule(nm.rsplit(".", 1)[0]) for nm in need}
        p_all = {nm: params[nm].detach().requires_grad_(True) for nm in need}
        torch.manual_seed(args.seed)
        ntok = 0
        sample = lambda z, c0, c1: torch.multinomial(torch.softmax(z, dim=-1), 1).squeeze(1)
        for i in range(len(windows)):
            S = len(windows[i])
            ctx = None if LAST else tail_context(model, layer, windows[i], attn_blocksize)
            for s in range(samples):
                xin, dout = {}, {}

                def fwd_hook(mod, inp, out, nm):
                    xin[nm] = inp[0].detach()
                    out.register_hook(lambda g_, nm=nm: dout.__setitem__(nm, g_.detach()))

                hooks = [mods[nm].register_forward_hook(lambda mod, inp, out, nm=nm: fwd_hook(mod, inp, out, nm))
                         for nm in need]
                try:
                    if LAST:
                        with torch.set_grad_enabled(True):
                            z = logits_of(p_all, i).float()
                            yhat = torch.multinomial(torch.softmax(z.detach(), dim=-1), 1).squeeze(1)
                            loss = F.cross_entropy(z, yhat, reduction="sum")
                            loss.backward()
                            del z, loss
                    else:
                        # targets drawn chunk by chunk: the same distribution, a different order of RNG draws
                        tail_loss_backward(model, layer, p_all, ctx, sample, 1.0, True)
                finally:
                    for h_ in hooks:
                        h_.remove()
                for nm in need:
                    p_all[nm].grad = None
                    consume(nm, xin[nm].reshape(S, -1).double(), dout[nm].reshape(S, -1).double(), s)
                del xin, dout
            ntok += S
            if i == 0:
                log(f"   {label}: first window done ({time.time() - ts:.0f} s)")
            if (i + 1) % 32 == 0:
                log(f"   {label}: {i + 1}/{len(windows)} windows ({time.time() - ts:.0f} s)")
        del p_all
        torch.cuda.empty_cache()
        return ntok

if args.mode == "kfac":
    # Phase 2. K-FAC keeps only the t = t' terms of E[g^ g^^T] and treats delta and x as independent:
    # G ~ B (x) A, B = mean_t delta delta^T (m x m), A = mean_t x x^T (n x n). The same pass checks the sampling
    # against Phase 1's exact numbers through (1/S) E[<g^, D>^2] = <D, G D>.
    recs = {}
    for name in args.params:
        fk = phase_dir(name) / "kfac.json"
        recs[name] = json.loads(fk.read_text()) if fk.exists() else {}

    need = [nm for nm in args.params
            if not ("factors" in recs[nm] and (phase_dir(nm) / "A.npy").exists() and (phase_dir(nm) / "B.npy").exists())]
    if need:
        log(f"kfac: one pass over {len(windows)} windows with {args.samples} sampled targets each, for {len(need)} matrices")
        ts = time.time()
        dev = params[need[0]].device
        A_ = {nm: torch.zeros(params[nm].shape[1], params[nm].shape[1], dtype=torch.float64, device=dev) for nm in need}
        B_ = {nm: torch.zeros(params[nm].shape[0], params[nm].shape[0], dtype=torch.float64, device=dev) for nm in need}
        pr = {nm: {k: torch.from_numpy(D).to(dev) for k, (D, _) in probes_of(nm).items()} for nm in need}
        mc = {nm: {k: [] for k in pr[nm]} for nm in need}

        def consume(nm, xs, dl, s):
            if s == 0:
                A_[nm] += xs.T @ xs
            B_[nm] += dl.T @ dl
            gh = dl.T @ xs                                                    # g^ of this window and sample, m x n
            for k, D in pr[nm].items():
                mc[nm][k].append(float((gh * D).sum()) ** 2 / xs.shape[0])

        ntok = sample_pass(need, args.samples, consume, "kfac")
        for nm in need:
            np.save(phase_dir(nm) / "A.npy", (A_[nm] / ntok).cpu().numpy().astype(np.float32))
            np.save(phase_dir(nm) / "B.npy", (B_[nm] / (ntok * args.samples)).cpu().numpy().astype(np.float32))
            pt = probes_of(nm)
            recs[nm]["factors"] = {"samples": args.samples, "windows": len(windows), "tokens": ntok,
                                   "minutes": (time.time() - ts) / 60}
            recs[nm]["mc_check"] = {}
            for k, vals in mc[nm].items():
                vals = np.array(vals)
                est, se, truth = float(vals.mean()), float(vals.std(ddof=1) / np.sqrt(len(vals))), pt[k][1]
                recs[nm]["mc_check"][k] = {"truth": truth, "mc": est, "se": se, "ratio": est / truth,
                                           "z": (est - truth) / se}
            (phase_dir(nm) / "kfac.json").write_text(json.dumps(strip(recs[nm]), indent=2))
        del A_, B_
        torch.cuda.empty_cache()
        log(f"kfac: factors saved ({(time.time() - ts) / 60:.1f} min)")

    table = []
    for pi, name in enumerate(args.params):
        m, n = params[name].shape
        r, tag, d = min(m, n), tag_of(name), phase_dir(name)
        rec, r1 = recs[name], ph1[name]
        fk = d / "kfac.json"
        save = lambda: fk.write_text(json.dumps(strip(rec), indent=2))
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
        lA, VA, lB, UB = lA[::-1], VA[:, ::-1], lB[::-1], UB[:, ::-1]
        kf_lmax, kf_lop = float(lB[0] * lA[0]), kron_opnorm_max(lB, lA)
        quad = lambda D: float(np.sum((B @ D) * (D @ A)))
        atv = {k: {"exact": t, "kfac": quad(D), "kfac_over_exact": quad(D) / t} for k, (D, t) in probes_of(name).items()}
        v = probes_of(name)["top eigenvector"][0]
        rec["model"] = {"lambda_max_A": float(lA[0]), "lambda_max_B": float(lB[0]),
                        "stable_rank_A": float(lA.sum() / lA[0]), "stable_rank_B": float(lB.sum() / lB[0]),
                        "kfac_lambda_max": kf_lmax, "kfac_lambda_max_over_exact": kf_lmax / lmax,
                        "kfac_L_op": kf_lop, "kfac_L_op_over_lambda_max": kf_lop / kf_lmax,
                        "exact_L_op_lower_over_lambda_max": lower1 / lmax,
                        "cos_top_eigvec": float(abs(UB[:, 0] @ v @ VA[:, 0])), "at_phase1_vectors": atv}
        save()
        log(f"   K-FAC lambda_max {kf_lmax:.4e} (exact {lmax:.4e}, ratio {kf_lmax / lmax:.3f}); K-FAC L_op {kf_lop:.4e} "
            f"= {kf_lop / kf_lmax:.3f} x its lambda_max (exact: L_op >= {lower1 / lmax:.3f} lambda_max)")
        log("   K-FAC / exact <D, G D>: " + ", ".join(f"{k} {c['kfac_over_exact']:.3f}" for k, c in atv.items())
            + f"; |cos| between the top eigenvectors {rec['model']['cos_top_eigvec']:.3f}")

        if "runs" in rec and "kfac" in rec["runs"]:
            log("   polar ascent from U_B V_A^T done before, skipped")
        else:
            mv_raw, _ = make_mv([name])
            nprod = {"k": 0}

            def mv(x_):
                nprod["k"] += 1
                return mv_raw(x_)

            ts = time.time()
            u1 = np.outer(UB[:, 0], VA[:, 0])
            q1 = float(u1.reshape(-1) @ mv(u1.reshape(-1)))
            rec["kfac_top_direction"] = {"exact_curvature": q1, "over_lambda_max": q1 / lmax}
            log(f"   exact curvature along K-FAC's top eigenvector u_B v_A^T: {q1:.4e} = {q1 / lmax:.3f} lambda_max")
            log(f"{name}: polar ascent from U_B V_A^T (K-FAC's maximiser)")
            res = polar_ascent(mv, kron_maximiser(B, A), (m, n), iters=args.iters, tol=args.tol, log=log)
            rec["runs"] = {"kfac": {"value": res["value"], "start_value": res["values"][0], "products": res["products"],
                                    "gap": res["gap"], "converged": bool(res["gap"] < args.tol),
                                    "max_rel_drop": res["max_rel_drop"], "values": res["values"],
                                    "minutes": (time.time() - ts) / 60}}
            rec["products"] = nprod["k"]
            if res["value"] > lower1:
                np.save(d / "kfac_Q.npy", res["Q"].astype(np.float32))
            save()
            log(f"   U_B V_A^T: {res['values'][0]:.6e} -> {res['value']:.6e} in {res['products']} products, "
                f"gap {res['gap']:.1e}")
            del mv_raw
            torch.cuda.empty_cache()
        run = rec["runs"]["kfac"]
        rec["checks"]["drop"] = check(f"{tag}: polar ascent never decreases (beyond float32 rounding)",
                                      run["max_rel_drop"] < 1e-5, f"largest relative drop {run['max_rel_drop']:.1e}")
        rec["lower"] = max(lower1, run["value"])
        rec["improves_phase1"] = bool(run["value"] > lower1 * (1 + 1e-6))
        rec["done"] = True
        save()
        log(f"{name}: from U_B V_A^T {run['start_value']:.4e} (K-FAC predicts {kf_lop:.4e}) -> {run['value']:.4e}; "
            f"Phase 1 L_op >= {lower1:.4e}; now L_op >= {rec['lower']:.4e} = {rec['lower'] / lmax:.4f} lambda_max"
            + (" (new best, saved kfac_Q.npy)" if rec["improves_phase1"] else ""))
        table.append((name, rec, r1))

    print(f"\n{'matrix':<20} {'lambda_max':>11} {'KFAC/exact':>10} {'L_op>=Ph1':>11} {'KFAC L_op':>11} "
          f"{'KFAC Lop/lam':>12} {'exact Lop/lam':>13} {'cos top':>8} {'KFAC start':>11} {'KFAC end':>11} {'mc best Q':>10}")
    for name, rec, r1 in table:
        mo, run = rec["model"], rec["runs"]["kfac"]
        print(f"{name:<20} {r1['power']['lambda_max']:11.4e} {mo['kfac_lambda_max_over_exact']:10.3f} {r1['lower']:11.4e} "
              f"{mo['kfac_L_op']:11.4e} {mo['kfac_L_op_over_lambda_max']:12.3f} {rec['lower'] / r1['power']['lambda_max']:13.3f} "
              f"{mo['cos_top_eigvec']:8.3f} {run['start_value']:11.4e} {run['value']:11.4e} "
              f"{rec['mc_check']['best Q']['ratio']:10.3f}")

if args.mode == "nkp":
    # Phase 2b. The nearest Kronecker product of the exact G, min ||G - B (x) A||_F (Van Loan & Pitsianis), without
    # the dense G: (B, A) is the top singular pair of the rearrangement R(G), found by power iteration
    #   B <- R(A) / ||A||_F^2,  A <- R^T(B) / ||B||_F^2,  R(A) = mean_w (1/S) E[g^ A g^^T],  R^T(B) = ... E[g^^T B g^]
    # (for rank one G = vec(X) vec(X)^T: R(A) = X A X^T). Two unbiased estimators from the sampled-target gradients:
    #   window: g^ A g^^T per window and sample; keeps the cross-token terms (needed for c_k, c_v: the key and value
    #           of token t are read by every later token)
    #   token:  sum_t (x_t^T A x_t) delta_t delta_t^T; exact where the output at t only reaches the loss at t (c_q,
    #           attn.c_proj, c_fc, mlp.c_proj in the last block: there the cross terms have mean zero), lower variance
    # Unlike K-FAC it keeps the dependence between delta_t and x_t. Both updates preserve PSD-ness. The targets are
    # the same in every pass, so this is power iteration on one fixed Monte Carlo estimate of G.
    # Then, for K-FAC's and the refit factors: the same comparisons as Phase 2, and a preview of Phase 3:
    # c = lambda_max of G whitened by B (x) A is at least exact/model at every direction whose exact <D, G D> is
    # known, so the certificate c sum_i lambda_i(B) lambda_i(A) can be no smaller than that, at each damping.
    # local on tokens: the output at t reaches the loss only through position t (last block only)
    LOCAL = {"attn.c_q.weight", "attn.c_proj.weight", "mlp.c_fc.weight", "mlp.c_proj.weight"} if LAST else set()
    est_of = lambda nm: args.nkp_estimator if args.nkp_estimator != "auto" else ("token" if nm in LOCAL else "window")
    samples = args.nkp_samples or args.samples
    kf, recs = {}, {}
    for name in args.params:
        fk = phase_dir(name) / "kfac.json"
        assert fk.exists() and json.loads(fk.read_text()).get("done"), f"{name}: run --mode kfac first ({fk})"
        kf[name] = json.loads(fk.read_text())
        fn = phase_dir(name) / "nkp.json"
        recs[name] = json.loads(fn.read_text()) if fn.exists() else {}

    dev = params[args.params[0]].device
    to_t = lambda a: torch.from_numpy(np.asarray(a, dtype=np.float64)).to(dev)
    cur = {}
    for nm in args.params:
        d = phase_dir(nm)
        src = "_nkp" if recs[nm].get("iterations") and (d / "A_nkp.npy").exists() else ""     # resume, else K-FAC
        cur[nm] = (to_t(np.load(d / f"B{src}.npy")), to_t(np.load(d / f"A{src}.npy")))
        recs[nm].setdefault("iterations", [])
        recs[nm] |= {"estimator": est_of(nm), "samples": samples}
    need = [nm for nm in args.params if not recs[nm].get("fit_done")]
    if need:
        log(f"nkp: power iteration on the rearranged G for {len(need)} matrices, {samples} sampled targets per "
            f"window ({', '.join(f'{tag_of(nm)} {est_of(nm)}' for nm in need)})")
    while need:
        RA = {nm: torch.zeros_like(cur[nm][0]) for nm in need}
        RtB = {nm: torch.zeros_like(cur[nm][1]) for nm in need}

        def consume(nm, xs, dl, s):
            B, A = cur[nm]
            if est_of(nm) == "token":
                w = ((xs @ A) * xs).sum(1)                                    # x_t^T A x_t
                u = ((dl @ B) * dl).sum(1)                                    # delta_t^T B delta_t
                RA[nm] += (dl * w[:, None]).T @ dl
                RtB[nm] += (xs * u[:, None]).T @ xs
            else:
                gh = dl.T @ xs
                RA[nm] += gh @ A @ gh.T
                RtB[nm] += gh.T @ B @ gh

        ts = time.time()
        ntok = sample_pass(need, samples, consume, f"nkp pass {len(recs[need[0]]['iterations']) + 1}")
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
            it = {"change": change, "sigma": sig, "lambda_max_model": lam, "minutes": (time.time() - ts) / 60}
            recs[nm]["iterations"].append(it)
            cur[nm] = (Bn, An)
            d = phase_dir(nm)
            np.save(d / "B_nkp.npy", Bn.cpu().numpy())
            np.save(d / "A_nkp.npy", An.cpu().numpy())
            k = len(recs[nm]["iterations"])
            if change < args.nkp_tol or k >= args.nkp_iters:
                recs[nm] |= {"fit_done": True, "converged": bool(change < args.nkp_tol)}
                need.remove(nm)
            (d / "nkp.json").write_text(json.dumps(strip(recs[nm]), indent=2))
            log(f"   {nm}: iteration {k}: change of B (x) A {change:.2e}, ||B (x) A||_F {nB * nA:.4e}, "
                f"lambda_max {lam:.4e}" + ("  (converged)" if change < args.nkp_tol else
                                           "  (out of iterations)" if k >= args.nkp_iters else ""))
        del RA, RtB
        torch.cuda.empty_cache()

    DAMPS = [0.0, 1e-4, 1e-3, 1e-2, 1e-1]

    def assess(B, A, probes, lmax, lower1):
        """The factor pair against the exact G: lambda_max, top eigenvector, model / exact at known directions,
        model L_op; and the Phase 3 preview: certificate >= max_D (exact / model) x model L_op, per damping."""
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
        for dmp in DAMPS:
            Bd, Ad = B + dmp * lB[0] * np.eye(len(B)), A + dmp * lA[0] * np.eye(len(A))
            c_lo = max(t / float(np.sum((Bd @ D) * (D @ Ad))) for D, t in probes.values())
            Lm = kron_opnorm_max(lB + dmp * lB[0], lA + dmp * lA[0])
            prev[f"{dmp:g}"] = {"c_at_least": c_lo, "model_L_op": Lm, "certificate_at_least": c_lo * Lm,
                                "over_lower": c_lo * Lm / lower1}
        out["certificate_preview"] = prev
        best = min(prev, key=lambda k_: prev[k_]["certificate_at_least"])
        out["best_preview"] = {"damping": float(best), **prev[best]}
        return out, UB, VA

    table = []
    for name in args.params:
        m, n = params[name].shape
        tag, d, rec, r1, k1 = tag_of(name), phase_dir(name), recs[name], ph1[name], kf[name]
        fn = d / "nkp.json"
        lmax, lower1 = r1["power"]["lambda_max"], r1["lower"]
        probes = probes_of(name)
        Bk, Ak = np.load(d / "B.npy").astype(np.float64), np.load(d / "A.npy").astype(np.float64)
        _, UBk, VAk = assess(Bk, Ak, probes, lmax, lower1)
        probes["K-FAC maximiser"] = (kron_maximiser(Bk, Ak), k1["runs"]["kfac"]["start_value"])
        probes["K-FAC top eigenvector"] = (np.outer(UBk[:, 0], VAk[:, 0]), k1["kfac_top_direction"]["exact_curvature"])
        Bn, An = np.load(d / "B_nkp.npy"), np.load(d / "A_nkp.npy")
        lB_, UB_ = np.linalg.eigh(Bn)
        lA_, VA_ = np.linalg.eigh(An)
        mv_raw = None                                       # 2 exact products: the refit's own top directions
        for key in ("refit top eigenvector", "refit maximiser"):
            if key not in rec.get("exact", {}):
                if mv_raw is None:
                    mv_raw, _ = make_mv([name])
                D = np.outer(UB_[:, -1], VA_[:, -1]) if key == "refit top eigenvector" else kron_maximiser(Bn, An)
                rec.setdefault("exact", {})[key] = float(D.reshape(-1) @ mv_raw(D.reshape(-1)))
                fn.write_text(json.dumps(strip(rec), indent=2))
        mv_raw = None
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
        fn.write_text(json.dumps(strip(rec), indent=2))
        kq, nq = rec["kfac"], rec["refit"]
        log(f"{name} ({m} x {n}), {rec['estimator']} estimator, {len(rec['iterations'])} iterations")
        log(f"   lambda_max / exact: K-FAC {kq['lambda_max_over_exact']:.3f}, refit {nq['lambda_max_over_exact']:.3f}; "
            f"|cos| top eigenvectors: K-FAC {kq['cos_top_eigvec']:.3f}, refit {nq['cos_top_eigvec']:.3f}")
        log("   model / exact <D, G D>:  " + "; ".join(
            f"{k} {kq['model_over_exact'][k]:.3f} -> {nq['model_over_exact'][k]:.3f}" for k in probes))
        log(f"   model L_op / its lambda_max: K-FAC {kq['L_op_over_lambda_max']:.3f}, refit "
            f"{nq['L_op_over_lambda_max']:.3f}; exact L_op >= {lower1 / lmax:.3f} lambda_max")
        log(f"   exact curvature at the refit's top eigenvector {rec['exact']['refit top eigenvector'] / lmax:.3f} "
            f"lambda_max, at its maximiser U_B V_A^T {rec['exact']['refit maximiser']:.4e} (L_op >= {lower1:.4e})")
        for lab, q in (("K-FAC", kq), ("refit", nq)):
            log(f"   Phase 3 preview, {lab}: certificate >= " + ", ".join(
                f"{v['over_lower']:.2f} (damp {k})" for k, v in q["certificate_preview"].items()) + "  x lower bound")
        table.append((name, rec, r1))

    print(f"\n{'matrix':<20} {'est':>6} {'it':>3} {'lam/exact':>15} {'cos top':>13} {'best Q m/e':>13} "
          f"{'Lop/lam model':>15} {'exact':>6} {'certificate >= x lower':>24}")
    for name, rec, r1 in table:
        kq, nq = rec["kfac"], rec["refit"]
        print(f"{name:<20} {rec['estimator']:>6} {len(rec['iterations']):>3} "
              f"{kq['lambda_max_over_exact']:6.3f} -> {nq['lambda_max_over_exact']:6.3f} "
              f"{kq['cos_top_eigvec']:5.3f} -> {nq['cos_top_eigvec']:5.3f} "
              f"{kq['model_over_exact']['best Q']:5.3f} -> {nq['model_over_exact']['best Q']:5.3f} "
              f"{kq['L_op_over_lambda_max']:6.3f} -> {nq['L_op_over_lambda_max']:6.3f} {r1['lower'] / r1['power']['lambda_max']:6.3f} "
              f"{kq['best_preview']['over_lower']:7.2f} -> {nq['best_preview']['over_lower']:7.2f} "
              f"(d {nq['best_preview']['damping']:g})")
    print("(each pair: K-FAC -> refit; certificate >= x lower: smallest over the dampings, a floor for Phase 3)")

if args.mode in ("cert", "cert2"):
    # Phase 3. Upper bound on L_op from G <= c (B_d (x) A_d), B_d = B + d lambda_max(B) I, A_d likewise:
    #   L_op = max <D, G D> <= c max <D, (B_d (x) A_d) D> = c sum_i lambda_i(B_d) lambda_i(A_d)   (||D||_op <= 1)
    # with c = lambda_max(W G W), W = (B_d (x) A_d)^-1/2, valid for ANY positive definite B_d, A_d. The whitened
    # operator costs one product of G per step: D -> B_d^-1/2 G(B_d^-1/2 D A_d^-1/2) A_d^-1/2. Per matrix:
    #   1. floors (no products): c >= exact / model at every direction whose <D, G D> is known, so the certificate
    #      of each factor pair (K-FAC, refit) and damping is at least that; the pair with the lower floor is used
    #   2. damping scout: --scout_steps Lanczos steps on a coarse grid of dampings, then the two neighbours of the
    #      best; the Ritz value underestimates c, but ranks the dampings
    #   3. at the best damping, --lanczos_steps Lanczos steps from a random start: the top Ritz value theta and
    #      Kuczynski-Wozniakowski give c <= theta / (1 - eps) except with probability <= --kw_delta, so
    #      L_op <= theta / (1 - eps) * sum lambda_i(B_d) lambda_i(A_d) with that probability
    # Products are float32 (relative error ~1e-6), negligible against eps.
    COARSE, FINE = [1e-4, 1e-3, 1e-2, 1e-1], {1e-4: [3e-5, 3e-4], 1e-3: [3e-4, 3e-3], 1e-2: [3e-3, 3e-2],
                                               1e-1: [3e-2, 3e-1]}

    def eig_psd(M):
        lam, V = np.linalg.eigh((M + M.T) / 2)
        return np.clip(lam, 0, None), V

    def damped(eg, dmp):
        """Eigenvectors and eigenvalues of M + dmp lambda_max(M) I (negative eigenvalues clipped to 0)."""
        lam, V = eg
        return V, lam + dmp * lam.max()

    def known_directions(name):
        """Every direction whose exact <D, G D> is known from Phases 1, 2 and 2b."""
        d = phase_dir(name)
        out = dict(probes_of(name))
        kj = json.loads((d / "kfac.json").read_text())
        Bk, Ak = np.load(d / "B.npy").astype(np.float64), np.load(d / "A.npy").astype(np.float64)
        out["K-FAC maximiser"] = (kron_maximiser(Bk, Ak), kj["runs"]["kfac"]["start_value"])
        _, UB = np.linalg.eigh(Bk)
        _, VA = np.linalg.eigh(Ak)
        out["K-FAC top eigenvector"] = (np.outer(UB[:, -1], VA[:, -1]), kj["kfac_top_direction"]["exact_curvature"])
        fn = d / "nkp.json"
        if fn.exists() and "refit maximiser" in json.loads(fn.read_text()).get("exact", {}):
            ex = json.loads(fn.read_text())["exact"]
            Bn, An = np.load(d / "B_nkp.npy"), np.load(d / "A_nkp.npy")
            _, UB = np.linalg.eigh(Bn)
            _, VA = np.linalg.eigh(An)
            out["refit top eigenvector"] = (np.outer(UB[:, -1], VA[:, -1]), ex["refit top eigenvector"])
            out["refit maximiser"] = (kron_maximiser(Bn, An), ex["refit maximiser"])
        return out


if args.mode == "cert":
    table = []
    for pi, name in enumerate(args.params):
        m, n = params[name].shape
        N, tag, d, r1 = m * n, tag_of(name), phase_dir(name), ph1[name]
        lmax, lower1 = r1["power"]["lambda_max"], r1["lower"]
        for extra in ("kfac.json", "nkp.json"):                              # the best lower bound so far
            f_ = d / extra
            if f_.exists():
                lower1 = max(lower1, json.loads(f_.read_text()).get("lower", lower1))
        # auto: cert.json; a forced factor pair (--cert_factors kfac / refit) writes cert_<factors>.json beside it
        fc = d / ("cert.json" if args.cert_factors == "auto" else f"cert_{args.cert_factors}.json")
        rec = json.loads(fc.read_text()) if fc.exists() else {}
        nprod, base = {"k": 0}, rec.get("products", 0)

        def save():
            rec["products"] = base + nprod["k"]
            fc.write_text(json.dumps(strip(rec), indent=2))
        if rec.get("done"):
            log(f"{name}: done before ({fc}), skipped")
            table.append((name, rec, r1))
            continue
        assert (d / "A.npy").exists(), f"{name}: run --mode kfac first"
        known = known_directions(name)
        sets = {"kfac": (np.load(d / "B.npy").astype(np.float64), np.load(d / "A.npy").astype(np.float64))}
        if (d / "A_nkp.npy").exists():
            sets["refit"] = (np.load(d / "B_nkp.npy"), np.load(d / "A_nkp.npy"))

        # 1. floors
        grid = sorted(set(COARSE) | {x for v in FINE.values() for x in v})
        floors = {}
        eigs = {s: (eig_psd(B), eig_psd(A)) for s, (B, A) in sets.items()}

        def floor_of(sname, dmp):
            """max over known directions of exact / model, times the model's L_op: no certificate is smaller."""
            VB, lB = damped(eigs[sname][0], dmp)
            VA, lA = damped(eigs[sname][1], dmp)
            Bd, Ad = (VB * lB) @ VB.T, (VA * lA) @ VA.T
            c_lo = max(t / float(np.sum((Bd @ D) * (D @ Ad))) for D, t in known.values())
            return c_lo * kron_opnorm_max(lB, lA)

        for sname in sets:
            for dmp in grid:
                floors[(sname, dmp)] = floor_of(sname, dmp)
        best_floor = {s: min(floors[(s, x)] for x in grid) for s in sets}
        fset = args.cert_factors if args.cert_factors != "auto" else min(best_floor, key=best_floor.get)
        assert fset in sets, f"{name}: no {fset} factors"
        rec |= {"factors": fset, "lower": lower1, "lambda_max": lmax,
                "floors": {f"{s} {x:g}": v / lower1 for (s, x), v in floors.items()}}
        log(f"{name} ({m} x {n}): certificate floors (x lower bound), smallest over dampings: "
            + ", ".join(f"{s} {v / lower1:.3f}" for s, v in best_floor.items()) + f"; using {fset}")
        egB, egA = eigs[fset]

        mv_raw = None

        def whitened(dmp):
            VB, lB = damped(egB, dmp)
            VA, lA = damped(egA, dmp)
            Bm, Am = (VB / np.sqrt(lB)) @ VB.T, (VA / np.sqrt(lA)) @ VA.T

            def G(x_):
                nprod["k"] += 1
                return mv_raw(x_)

            return kron_whitened_op(G, Bm, Am, (m, n)), kron_opnorm_max(lB, lA), (VB, lB, VA, lA)

        def ensure_mv():
            global mv_raw
            if mv_raw is None:
                mv_raw, _ = make_mv([name])

        # 2. damping scout
        rec.setdefault("scout", {})
        steps_s = min(args.scout_steps, N - 1)

        def scout(dmp):
            key = f"{dmp:g}"
            if key in rec["scout"]:
                return rec["scout"][key]["estimate"]
            ensure_mv()
            op, Lm, _ = whitened(dmp)
            ts = time.time()
            th, _, _ = lanczos_top(op, N, steps_s, np.random.default_rng([args.seed, pi, int(round((6 - np.log10(dmp)) * 10))]),
                                   log=lambda s_: None)
            rec["scout"][key] = {"theta": th, "model_L_op": Lm, "estimate": th * Lm, "over_lower": th * Lm / lower1,
                                 "minutes": (time.time() - ts) / 60}
            save()
            log(f"   scout damp {dmp:g}: c ~ {th:.4e} (after {steps_s} steps), model L_op {Lm:.4e}, "
                f"certificate ~ {th * Lm:.4e} = {th * Lm / lower1:.3f} x lower")
            return th * Lm

        cands = [x for x in COARSE if floors[(fset, x)] <= args.scout_floor * best_floor[fset]] or \
                [min(COARSE, key=lambda x: floors[(fset, x)])]
        log(f"   damping scout on {', '.join(f'{x:g}' for x in cands)} (floors "
            + ", ".join(f"{floors[(fset, x)] / lower1:.2f}" for x in cands) + " x lower)")
        est = {x: scout(x) for x in cands}
        b0 = min(est, key=est.get)
        for x in FINE[b0]:
            est[x] = scout(x)
        for _ in range(4):                       # best on the edge of what was tried: keep going by sqrt(10)
            dbest = min(est, key=est.get)
            if dbest == max(est) and dbest < 3:
                est[float(f"{dbest * 10 ** 0.5:.1g}")] = scout(float(f"{dbest * 10 ** 0.5:.1g}"))
            elif dbest == min(est) and dbest > 1e-6:
                est[float(f"{dbest / 10 ** 0.5:.1g}")] = scout(float(f"{dbest / 10 ** 0.5:.1g}"))
            else:
                break
        dbest = min(est, key=est.get)
        rec["damping"] = dbest

        # 3. the certificate
        if "final" not in rec:
            ensure_mv()
            op, Lm, (VB, lB, VA, lA) = whitened(dbest)
            # one product: the whitened operator at a known direction reproduces exact / model there
            Dq, tq = known["best Q"]
            Y = (VB * np.sqrt(lB)) @ VB.T @ Dq @ (VA * np.sqrt(lA)) @ VA.T       # W^-1 D, ||Y||^2 = model(D)
            ry = float(Y.reshape(-1) @ op(Y.reshape(-1))) / float(np.sum(Y * Y))
            want = tq / float(np.sum(Y * Y))
            rec["whitening_check"] = {"rayleigh": ry, "exact_over_model": want}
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
        mv_raw = None
        torch.cuda.empty_cache()
        fin = rec["final"]
        c_floor = floor_of(fset, fin["damping"]) / fin["model_L_op"]
        wc = rec["whitening_check"]
        rec["checks"] = {
            "whitening": check(f"{tag}: whitened operator at the best Q = exact / model there",
                               abs(wc["rayleigh"] - wc["exact_over_model"]) <= 1e-4 * abs(wc["exact_over_model"]),
                               f"{wc['rayleigh']:.8e} vs {wc['exact_over_model']:.8e}"),
            "c": check(f"{tag}: c upper bound >= c at every known direction", fin["c_upper"] >= c_floor,
                       f"{fin['c_upper']:.6e} vs {c_floor:.6e}"),
            "bracket": check(f"{tag}: upper bound >= lower bound", fin["upper"] >= lower1,
                             f"{fin['upper']:.6e} vs {lower1:.6e}")}
        gr, ms = r1["gradient"], r1["muon_step"]
        gd_g = gr["gd_guaranteed_decrease"]
        rec |= {"upper": fin["upper"], "upper_over_lower": fin["upper"] / lower1,
                "upper_over_lambda_max": fin["upper"] / lmax,
                "muon_guaranteed_decrease": [gr["nuclear"] ** 2 / (2 * fin["upper"]), gr["nuclear"] ** 2 / (2 * lower1)],
                "muon_over_gd_guaranteed": [gr["nuclear"] ** 2 / (2 * fin["upper"]) / gd_g,
                                            gr["nuclear"] ** 2 / (2 * lower1) / gd_g],
                "done": True}
        save()
        log(f"{name}: {lower1:.4e} <= L_op <= {fin['upper']:.4e} (upper / lower {fin['upper'] / lower1:.3f}; "
            f"{fset} factors, damp {dbest:g}, c <= {fin['c_upper']:.4e} = theta {fin['theta']:.4e} / (1 - {fin['kw_eps']:.3f}), "
            f"probability >= {1 - args.kw_delta:g}); Muon / GD guaranteed decrease in "
            f"[{rec['muon_over_gd_guaranteed'][0]:.1f}, {rec['muon_over_gd_guaranteed'][1]:.1f}]")
        table.append((name, rec, r1))

    print(f"\n{'matrix':<20} {'factors':>7} {'damp':>6} {'lambda_max':>11} {'L_op >=':>11} {'L_op <=':>11} "
          f"{'up/low':>7} {'up/lam':>7} {'Muon/GD guaranteed':>19} {'products':>8}")
    for name, rec, r1 in table:
        print(f"{name:<20} {rec['factors']:>7} {rec['damping']:6g} {rec['lambda_max']:11.4e} {rec['lower']:11.4e} "
              f"{rec['upper']:11.4e} {rec['upper_over_lower']:7.3f} {rec['upper_over_lambda_max']:7.3f} "
              f"{rec['muon_over_gd_guaranteed'][0]:8.1f} - {rec['muon_over_gd_guaranteed'][1]:6.1f} {rec['products']:>8}")
    print(f"(upper bounds hold with probability >= {1 - args.kw_delta:g} each, Kuczynski-Wozniakowski)")

if args.mode == "cert2":
    # Phase 3b. A tighter certificate from a larger family of models: those diagonal in the eigenbasis u_i v_j^T of
    # Phase 3's factors, M = sum_ij W_ij vec(u_i v_j^T) vec(u_i v_j^T)^T with W > 0. For every member
    #   L_op <= c(W) L_op(M),  c(W) = lambda_max(M^-1/2 G M^-1/2),  L_op(M) = maximum weight matching of W
    # (power_method.diag_basis_opnorm_max: exact). Phase 3's damped Kronecker product is the member
    # K_d = (lam_B + d max lam_B)(lam_A + d max lam_A)^T. The new members blend in E_ij = <u_i v_j^T, G u_i v_j^T>,
    # G's exact curvature along each basis direction (which K_d gets wrong where the Kronecker product misses the
    # spread-out part of G), estimated in one sampled-target pass as in Phases 2 and 2b:
    #   W = E^t K_d^(1 - t);  t = 0 is Phase 3 (its scouts are reused, same seeds, same model).
    # Per matrix:
    #   1. scout: --scout_steps Lanczos steps at each t in --blend and d in {1, 3} x Phase 3's damping, then up to
    #      4 moves by sqrt(10) in d (or +0.25 in t) while the best sits on the edge of what was tried
    #   2. if the best scout beats Phase 3's best scout by more than --min_gain: --lanczos_steps Lanczos steps and
    #      Kuczynski-Wozniakowski at the best (t, d), as in Phase 3; else Phase 3's certificate stands
    #   3. polar ascent from the new model's maximiser U P V^T (P: the matching), a new start for the lower bound
    # The reported upper bound is the smaller of Phase 3's and Phase 3b's: both hold together with probability
    # >= 1 - 2 --kw_delta.
    # local on tokens: the output at t reaches the loss only through position t (last block only)
    LOCAL = {"attn.c_q.weight", "attn.c_proj.weight", "mlp.c_fc.weight", "mlp.c_proj.weight"} if LAST else set()
    est_of = lambda nm: args.nkp_estimator if args.nkp_estimator != "auto" else ("token" if nm in LOCAL else "window")
    samples = args.nkp_samples or args.samples
    cert1, recs = {}, {}
    for name in args.params:
        f3 = phase_dir(name) / "cert.json"
        assert f3.exists() and json.loads(f3.read_text()).get("done"), f"{name}: run --mode cert first ({f3})"
        cert1[name] = json.loads(f3.read_text())
        f_ = phase_dir(name) / "cert2.json"
        recs[name] = json.loads(f_.read_text()) if f_.exists() else {}

    def basis_of(name):
        """Eigenvalues and eigenvectors (ascending) of the factor pair Phase 3 used."""
        d = phase_dir(name)
        if cert1[name]["factors"] == "refit":
            B, A = np.load(d / "B_nkp.npy"), np.load(d / "A_nkp.npy")
        else:
            B, A = np.load(d / "B.npy").astype(np.float64), np.load(d / "A.npy").astype(np.float64)
        return eig_psd(B), eig_psd(A)

    need = [nm for nm in args.params if not (phase_dir(nm) / "E_diag.npy").exists()]
    if need:
        log(f"cert2: curvature of G along each basis direction u_i v_j^T, one pass, {samples} sampled targets per "
            f"window ({', '.join(f'{tag_of(nm)} {est_of(nm)}' for nm in need)})")
        dev = params[need[0]].device
        bases = {}
        for nm in need:
            (_, U_), (_, V_) = basis_of(nm)
            bases[nm] = (torch.from_numpy(U_).to(dev), torch.from_numpy(V_).to(dev))
        E_ = {nm: torch.zeros(tuple(params[nm].shape), dtype=torch.float64, device=dev) for nm in need}

        def consume(nm, xs, dl, s):
            U_, V_ = bases[nm]
            a, b = dl @ U_, xs @ V_                                           # u_i^T delta_t, v_j^T x_t
            if est_of(nm) == "token":
                E_[nm] += (a * a).T @ (b * b)
            else:
                gt = a.T @ b                                                  # U^T g^ V of this window and sample
                E_[nm] += gt * gt

        ts = time.time()
        ntok = sample_pass(need, samples, consume, "diag pass")
        for nm in need:
            np.save(phase_dir(nm) / "E_diag.npy", (E_[nm] / (ntok * samples)).cpu().numpy())
            recs[nm] |= {"estimator": est_of(nm), "samples": samples, "basis": cert1[nm]["factors"],
                         "diag_pass_minutes": (time.time() - ts) / 60}
            (phase_dir(nm) / "cert2.json").write_text(json.dumps(strip(recs[nm]), indent=2))
        del E_, bases
        torch.cuda.empty_cache()
        log(f"cert2: diagonals saved ({(time.time() - ts) / 60:.1f} min)")

    sig1 = lambda x: float(f"{x:.1g}")
    table = []
    for pi, name in enumerate(args.params):
        m, n = params[name].shape
        N, tag, d, r1, c1, rec = m * n, tag_of(name), phase_dir(name), ph1[name], cert1[name], recs[name]
        fc = d / "cert2.json"
        nprod, base = {"k": 0}, rec.get("products", 0)

        def save():
            rec["products"] = base + nprod["k"]
            fc.write_text(json.dumps(strip(rec), indent=2))
        lmax, lower1, upper1, d3 = c1["lambda_max"], c1["lower"], c1["upper"], c1["damping"]
        if rec.get("done"):
            log(f"{name}: done before ({fc}), skipped")
            table.append((name, rec, r1, c1))
            continue
        (lb, U), (la, V) = basis_of(name)
        E = np.load(d / "E_diag.npy")
        E = np.clip(E, 1e-12 * E.max(), None)
        known = known_directions(name)
        coords = {k: (U.T @ D @ V, t_) for k, (D, t_) in known.items()}
        model_at = lambda W, k: float(np.sum(W * coords[k][0] ** 2))

        def weights(t, dmp):
            K = np.outer(lb + dmp * lb.max(), la + dmp * la.max())
            return K if t == 0 else np.exp(t * np.log(E) + (1 - t) * np.log(K))

        mv_raw = None

        def ensure_mv():
            global mv_raw
            if mv_raw is None:
                mv_raw, _ = make_mv([name])

        def G(x_):
            nprod["k"] += 1
            return mv_raw(x_)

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
            ensure_mv()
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
            log(f"   scout t {t:g}, damp {dmp:g}: c ~ {th:.4e}, model L_op {Lm:.4e}, certificate ~ {th * Lm:.4e} "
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
            ensure_mv()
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
            ensure_mv()
            log(f"{name}: polar ascent from the new model's maximiser U P V^T (model L_op {Lm:.4e})")
            ts = time.time()
            res = polar_ascent(G, diag_basis_maximiser(U, V, rc, (m, n)), (m, n), iters=args.iters, tol=args.tol,
                               log=log)
            rec["polar"] = {"value": res["value"], "start_value": res["values"][0], "products": res["products"],
                            "gap": res["gap"], "converged": bool(res["gap"] < args.tol),
                            "max_rel_drop": res["max_rel_drop"], "minutes": (time.time() - ts) / 60}
            if res["value"] > lower1:
                np.save(d / "cert2_Q.npy", res["Q"].astype(np.float32))
            save()
            log(f"   U P V^T: {res['values'][0]:.6e} -> {res['value']:.6e} in {res['products']} products, "
                f"gap {res['gap']:.1e}")
        mv_raw = None
        torch.cuda.empty_cache()

        # results and checks
        lower2 = max(lower1, rec.get("polar", {}).get("value", lower1))
        fin = rec.get("final")
        upper2 = min(upper1, fin["upper"]) if fin else upper1
        chk = {"bracket": check(f"{tag}: Phase 3 and 3b upper bounds >= new lower bound",
                                min(upper1, fin["upper"] if fin else upper1) >= lower2,
                                f"uppers {upper1:.6e}" + (f", {fin['upper']:.6e}" if fin else "") + f"; lower {lower2:.6e}")}
        if fin:
            wc = rec["whitening_check"]
            c_floor = max(t_ / model_at(W, k) for k, (_, t_) in coords.items())
            chk["whitening"] = check(f"{tag}: whitened operator at the best Q = exact / model there",
                                     abs(wc["rayleigh"] - wc["exact_over_model"]) <= 1e-4 * abs(wc["exact_over_model"]),
                                     f"{wc['rayleigh']:.8e} vs {wc['exact_over_model']:.8e}")
            chk["c"] = check(f"{tag}: c upper bound >= c at every known direction", fin["c_upper"] >= c_floor,
                             f"{fin['c_upper']:.6e} vs {c_floor:.6e}")
        if "polar" in rec:
            chk["drop"] = check(f"{tag}: polar ascent never decreases (beyond float32 rounding)",
                                rec["polar"]["max_rel_drop"] < 1e-5, f"largest relative drop {rec['polar']['max_rel_drop']:.1e}")
        gr = r1["gradient"]
        gd_g = gr["gd_guaranteed_decrease"]
        rec |= {"checks": chk, "lower": lower2, "upper": upper2, "upper_from": "3b" if fin and fin["upper"] < upper1 else "3",
                "upper_over_lower": upper2 / lower2, "upper_over_lambda_max": upper2 / lmax,
                "probability": 1 - (2 if fin else 1) * args.kw_delta,
                "muon_over_gd_guaranteed": [gr["nuclear"] ** 2 / (2 * upper2) / gd_g,
                                            gr["nuclear"] ** 2 / (2 * lower2) / gd_g], "done": True}
        save()
        log(f"{name}: {lower2:.4e} <= L_op <= {upper2:.4e} (upper / lower {upper2 / lower2:.3f}, Phase 3 "
            f"{upper1 / lower1:.3f}; upper from Phase {rec['upper_from']}, probability >= {rec['probability']:g}); "
            f"Muon / GD guaranteed decrease in [{rec['muon_over_gd_guaranteed'][0]:.1f}, "
            f"{rec['muon_over_gd_guaranteed'][1]:.1f}]")
        table.append((name, rec, r1, c1))

    print(f"\n{'matrix':<20} {'t':>5} {'damp':>6} {'scout gain':>10} {'L_op >=':>11} {'L_op <= (3)':>11} "
          f"{'L_op <= (3b)':>12} {'up/low 3 -> 3b':>16} {'Muon/GD guaranteed':>19} {'products':>8}")
    for name, rec, r1, c1 in table:
        fin = rec.get("final")
        up3b = f"{fin['upper']:12.4e}" if fin else f"{'-':>12}"
        print(f"{name:<20} {rec['blend']:5g} {rec['damping']:6g} {100 * rec['scout_gain']:9.1f}% {rec['lower']:11.4e} "
              f"{c1['upper']:11.4e} {up3b} "
              f"{c1['upper'] / c1['lower']:7.3f} -> {rec['upper_over_lower']:6.3f} "
              f"{rec['muon_over_gd_guaranteed'][0]:8.1f} - {rec['muon_over_gd_guaranteed'][1]:6.1f} {rec['products']:>8}")
    print(f"(upper: the smaller of Phase 3 and 3b; probability >= {1 - 2 * args.kw_delta:g} where Phase 3b ran its "
          f"final Lanczos, else {1 - args.kw_delta:g}; Kuczynski-Wozniakowski)")

if args.mode == "lmhead":
    import torch
    from common.load import load_model
    from common.power_method import power_iteration
    from common.prox_hvp import cache_hidden, lmhead_loss_grad, lmhead_quadratic_forms, make_matvec_lmhead

    assert args.ckpt and args.step is not None and args.shard, "--mode lmhead needs --ckpt, --step, --shard"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    header = np.fromfile(args.shard, dtype=np.int32, count=256)
    assert header[0] == 20240520 and header[1] == 1, "not a valid shard"
    tokens = np.fromfile(args.shard, dtype=np.uint16, count=int(header[2]), offset=256 * 4)
    attn_blocksize = int(64 * ((args.step / 1530 * (1792 - 64) + 64) // 64))
    starts = np.linspace(0, len(tokens) - args.S - 1, args.W).astype(int)     # same windows as run_power.py
    windows = [torch.from_numpy(tokens[s : s + args.S].astype(np.int64)).cuda() for s in starts]
    targets = [torch.from_numpy(tokens[s + 1 : s + args.S + 1].astype(np.int64)).cuda() for s in starts]
    model = load_model(args.ckpt, bf16_embeddings=True)
    model.requires_grad_(False)
    Wt = model.lm_head.weight.detach().float()           # stored in bf16 by the checkpoint: float() is exact
    m, n = Wt.shape
    nn, r = m * n, min(m, n)
    hs = cache_hidden(model, windows, attn_blocksize)
    del model
    torch.cuda.empty_cache()
    log(f"lmhead: lm_head {m} x {n} (n = {nn:,}, r = {r}); {len(hs)} windows x {args.S} tokens cached")
    outdir = out_root / f"step{args.step:06d}_lm-head"
    outdir.mkdir(parents=True, exist_ok=True)
    fjson = outdir / "lmhead.json"
    rec = json.loads(fjson.read_text()) if fjson.exists() else {}
    rec |= {"config": vars(args), "shape": [int(m), int(n)]}
    save = lambda: fjson.write_text(json.dumps(strip(rec), indent=2))
    nprod = {"k": 0, "sec": 0.0}
    mv_raw, _ = make_matvec_lmhead(Wt, hs)

    def mv(x):
        """G x in float64 numpy; the product itself runs in float32 on the GPU."""
        ts = time.time()
        y = mv_raw(np.asarray(x, dtype=np.float32)).astype(np.float64)
        nprod["k"] += 1
        nprod["sec"] += time.time() - ts
        if nprod["k"] == 1:
            log(f"   first product: {time.time() - ts:.0f} s; peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
        return y

    def quad(X):
        """<X, G X> by prox_hvp.lmhead_quadratic_forms: the Gauss-Newton form from the logits, no jvp/vjp."""
        return lmhead_quadratic_forms(Wt, hs, targets, torch.from_numpy(np.asarray(X, dtype=np.float32)).cuda(),
                                      args.chunk)[0]

    # 0. the product against separate code
    if "product_checks" not in rec:
        rng0 = np.random.default_rng([args.seed, 7])
        U_, V_ = rng0.standard_normal((2, m, n))
        GU, GV = mv(U_.reshape(-1)), mv(V_.reshape(-1))
        uGu, vGu, uGv = float(U_.reshape(-1) @ GU), float(V_.reshape(-1) @ GU), float(U_.reshape(-1) @ GV)
        q_u = quad(U_)
        rec["product_checks"] = {"symmetry": abs(vGu - uGv) / abs(uGv), "quadratic_form_vs_separate_code":
                                 abs(uGu - q_u) / abs(q_u), "uGu": uGu, "uGu_separate": q_u}
        save()
    pc = rec["product_checks"]
    rec["checks"] = [check("lm_head: product symmetric", pc["symmetry"] < 1e-5, f"relative asymmetry {pc['symmetry']:.1e}"),
                     check("lm_head: <X, G X> = lmhead_quadratic_forms", pc["quadratic_form_vs_separate_code"] < 1e-5,
                           f"{pc['uGu']:.8e} vs {pc['uGu_separate']:.8e}")]

    # 1. lambda_max
    if "power" in rec and (outdir / "top_eigvec.npy").exists():
        v = np.load(outdir / "top_eigvec.npy").astype(np.float64)
    else:
        log("lm_head: 1. top eigenvector of G (power method)")
        v0 = np.load(args.init).astype(np.float32).reshape(-1) if args.init else None
        hist, v = power_iteration(lambda x: mv(x).astype(np.float32), nn, iters=100, tol=args.power_tol,
                                  seed=args.seed, v0=v0)
        np.save(outdir / "top_eigvec.npy", v.astype(np.float32))
        rec["power"] = {"lambda_max": hist["lambda"][-1], "iterations": len(hist["lambda"]),
                        "rel_resid": hist["rel_resid"][-1], "init": args.init}
        save()
    lmax = rec["power"]["lambda_max"]
    log(f"lm_head: lambda_max = {lmax:.6e}; so {lmax:.6e} <= L_op <= {r * lmax:.6e} (r = {r})")
    sweep = sorted(f for d_ in ("gd_l2/L/results/checkpoints", "results/checkpoints")      # new layout, old flat one
                   for f in Path(d_).glob(f"step{args.step:06d}_lm-head_*.json"))
    if sweep and (args.S, args.W) == (4096, 128):                       # the sweep's windows
        ref = json.loads(sweep[-1].read_text())["config"]["lambda_max"]
        rec["checks"].append(check("lm_head: lambda_max = gd_l2/L sweep", abs(lmax - ref) <= 2e-3 * ref,
                                   f"{lmax:.6e} vs {ref:.6e} ({sweep[-1].name})"))

    # 2. gradient and the best one-step decrease along g, sign(g), polar(g)
    if "gradient" in rec and (outdir / "grad.npy").exists():
        g = np.load(outdir / "grad.npy").astype(np.float64)
    else:
        log("lm_head: 2. gradient on all windows")
        loss, gt = lmhead_loss_grad(Wt, hs, targets, args.chunk, want_grad=True)
        g = gt.double().cpu().numpy()
        ng = float(np.linalg.norm(g))
        u = torch.from_numpy((g / ng).astype(np.float32)).cuda()
        h0 = 3e-3 / ng
        fds = []
        for h in (h0, h0 / 4):
            lp = lmhead_loss_grad(Wt + h * u, hs, targets, args.chunk)[0]
            lm_ = lmhead_loss_grad(Wt - h * u, hs, targets, args.chunk)[0]
            fds.append((lp - lm_) / (2 * h))
        sv = np.linalg.svd(g, compute_uv=False)
        dirs = {"gd": g, "sign": np.sign(g), "muon": polar(g)}
        dual = {"gd": ng ** 2, "sign": float(np.abs(g).sum()) ** 2, "muon": float(sv.sum()) ** 2}
        curv = {k: float(D.reshape(-1) @ mv(D.reshape(-1))) for k, D in dirs.items()}
        rec["gradient"] = {"loss": loss, "fro": ng, "l1": float(np.abs(g).sum()), "nuclear": float(sv.sum()),
                           "op": float(sv[0]), "stable_rank": ng ** 2 / sv[0] ** 2,
                           "fd": fds, "fd_rel_errors": [abs(f - ng) / ng for f in fds],
                           "phi_n": dual["sign"] / ng ** 2, "phi_r": dual["muon"] / ng ** 2,
                           "curvature": curv, "dual_sq": dual,
                           "best_decrease": {k: dual[k] ** 2 / (2 * curv[k]) if k == "gd" else dual[k] / (2 * curv[k])
                                             for k in dirs}}
        # gd: (g^T g)^2 / (2 g^T G g); sign: (g^T sign g)^2 / (2 sign^T G sign) = ||g||_1^2 / (2 ...); muon: ||g||_*^2 / (2 ...)
        np.save(outdir / "grad.npy", g.astype(np.float32))
        save()
    gr = rec["gradient"]
    rec["checks"].append(check("lm_head: gradient vs central difference", min(gr["fd_rel_errors"]) <= 1e-2,
                               "relative errors " + ", ".join(f"{e:.1e}" for e in gr["fd_rel_errors"])))
    log(f"lm_head: loss {gr['loss']:.6f}; |g|_F {gr['fro']:.4e}, |g|_1 {gr['l1']:.4e}, |g|_* {gr['nuclear']:.4e}; "
        f"phi n = {gr['phi_n']:.4e}, phi r = {gr['phi_r']:.4e}")

    # 3. polar ascent: lower bound on L_op
    rec.setdefault("runs", {})
    rng_p = np.random.default_rng([args.seed, 11])
    starts_ = {"top eigenvector": v.reshape(m, n), "polar(g)": polar(g)}
    starts_ |= {f"random {i}": rng_p.standard_normal((m, n)) for i in range(args.random)}
    for sname, Q0 in starts_.items():
        if sname in rec["runs"]:
            continue
        log(f"lm_head: 3. polar ascent from {sname}")
        ts = time.time()
        res = polar_ascent(mv, Q0, (m, n), iters=args.iters, tol=args.tol, log=log)
        best_before = max((r_["value"] for r_ in rec["runs"].values()), default=-np.inf)
        rec["runs"][sname] = {"value": res["value"], "start_value": res["values"][0], "products": res["products"],
                              "gap": res["gap"], "converged": bool(res["gap"] < args.tol),
                              "max_rel_drop": res["max_rel_drop"], "values": res["values"],
                              "minutes": (time.time() - ts) / 60}
        if res["value"] > best_before:
            np.save(outdir / "best_Q.npy", res["Q"].astype(np.float32))
            rec["best_start"] = sname
        save()
        log(f"   {sname}: {res['values'][0]:.6e} -> {res['value']:.6e} in {res['products']} products, gap {res['gap']:.1e}")
    lower = max(r_["value"] for r_ in rec["runs"].values())
    drop = max(r_["max_rel_drop"] for r_ in rec["runs"].values())
    rec["checks"] += [check("lm_head: eigenvector start >= lambda_max",
                            rec["runs"]["top eigenvector"]["start_value"] >= lmax * (1 - 1e-4),
                            f"{rec['runs']['top eigenvector']['start_value']:.6e} vs {lmax:.6e}"),
                      check("lm_head: polar ascent never decreases (beyond float32 rounding)", drop < 1e-5,
                            f"largest relative drop {drop:.1e}")]
    log(f"lm_head: L_op >= {lower:.6e} = {lower / lmax:.3f} lambda_max (best start '{rec['best_start']}')")

    # 4. rigorous upper bound G <= I (x) A_c, and the factors of step 5
    ffac = outdir / "factors.npz"
    if ffac.exists():
        fac = dict(np.load(ffac))
    else:
        log("lm_head: 4. factors A, A_c, b (one pass over the tokens)")
        fac = lmhead_factors(Wt, hs, args.chunk)
        np.savez(ffac, A=fac["A"], Ac=fac["Ac"], b=fac["b"], N=fac["N"], c_mean=fac["c_mean"])
    upper0 = float(np.trace(fac["Ac"]))
    rec["rigorous_upper"] = {"trace_Ac": upper0, "trace_A": float(np.trace(fac["A"])), "c_mean": float(fac["c_mean"]),
                             "lambda_max_Ac": float(np.linalg.eigvalsh(fac["Ac"])[-1])}
    save()
    rec["checks"] += [check("lm_head: lambda_max <= lambda_max(A_c) (from G <= I (x) A_c)",
                            lmax <= rec["rigorous_upper"]["lambda_max_Ac"] * (1 + 1e-5),
                            f"{lmax:.6e} vs {rec['rigorous_upper']['lambda_max_Ac']:.6e}"),
                      check("lm_head: lower <= tr(A_c)", lower <= upper0 * (1 + 1e-5), f"{lower:.6e} vs {upper0:.6e}")]
    log(f"lm_head: L_op <= tr(A_c) = {upper0:.6e} = {upper0 / lmax:.2f} lambda_max (rigorous; mean c_t "
        f"{float(fac['c_mean']):.3f}, tr A = {np.trace(fac['A']):.4e})")

    # 5. certificate: Lanczos on M^-1/2 G M^-1/2 for the best of the candidate models
    models = lm_models(fac, args.lm_dampings)
    Ad_id = models["identity"][1] + 1e-9 * np.trace(models["identity"][1]) / n * np.eye(n)
    models["identity"] = (models["identity"][0], Ad_id)
    Qb = np.load(outdir / "best_Q.npy").astype(np.float64)
    tq = lower
    rec.setdefault("scout", {})
    for mi, (mname, (bd, Ad)) in enumerate(models.items()):
        if mname in rec["scout"]:
            continue
        sb, Am, Lm = lm_model_parts(bd, Ad)
        floor = tq / float(np.sum((bd[:, None] * Qb) * (Qb @ Ad)))          # c >= exact / model at the best Q
        ts = time.time()
        th, _, _ = lanczos_top(diag_kron_whitened_op(mv, sb, Am, (m, n)), nn, args.scout_steps,
                               np.random.default_rng([args.seed, 21, mi]), log=lambda s_: None)
        rec["scout"][mname] = {"theta": th, "model_L_op": Lm, "estimate": th * Lm, "floor": floor * Lm,
                               "minutes": (time.time() - ts) / 60}
        save()
        log(f"   scout {mname}: c ~ {th:.4e} after {args.scout_steps} steps, model L_op {Lm:.4e}, certificate ~ "
            f"{th * Lm:.4e} = {th * Lm / lower:.3f} x lower (floor {floor * Lm / lower:.3f})")
    best_m = min(rec["scout"], key=lambda k: rec["scout"][k]["estimate"])
    if "final" not in rec or rec["final"]["model"] != best_m:
        bd, Ad = models[best_m]
        sb, Am, Lm = lm_model_parts(bd, Ad)
        op = diag_kron_whitened_op(mv, sb, Am, (m, n))
        Y = (Qb / sb[:, None]) @ np.linalg.inv(Am)                          # M^1/2 Q: <Y, op Y> / <Y, Y> = exact / model
        ry = float(Y.reshape(-1) @ op(Y.reshape(-1))) / float(np.sum(Y * Y))
        k = args.lanczos_steps
        log(f"lm_head: 5. {k} Lanczos steps on the whitened operator of model '{best_m}'")
        ts = time.time()
        th, track, _ = lanczos_top(op, nn, k, np.random.default_rng([args.seed, 999]), log=log)
        eps = kw_eps(nn, k, args.kw_delta)
        rec["final"] = {"model": best_m, "steps": k, "theta": th, "track": track, "kw_eps": eps,
                        "kw_delta": args.kw_delta, "c_upper": th / (1 - eps), "model_L_op": Lm,
                        "upper": th / (1 - eps) * Lm, "whitening_rayleigh": ry,
                        "exact_over_model": tq / float(np.sum((bd[:, None] * Qb) * (Qb @ Ad))),
                        "minutes": (time.time() - ts) / 60}
        save()
    fin = rec["final"]
    upper_p = min(fin["upper"], upper0)
    rec["checks"] += [check("lm_head: whitened operator at the best Q = exact / model there",
                            abs(fin["whitening_rayleigh"] - fin["exact_over_model"]) <= 1e-4 * fin["exact_over_model"],
                            f"{fin['whitening_rayleigh']:.8e} vs {fin['exact_over_model']:.8e}"),
                      check("lm_head: c upper bound >= c at the best Q", fin["c_upper"] >= fin["exact_over_model"],
                            f"{fin['c_upper']:.6e} vs {fin['exact_over_model']:.6e}"),
                      check("lm_head: probabilistic upper >= lower", upper_p >= lower, f"{upper_p:.6e} vs {lower:.6e}")]
    log(f"lm_head: {lower:.4e} <= L_op <= {upper_p:.4e} (probability >= {1 - args.kw_delta:g}; model '{fin['model']}', "
        f"c <= {fin['c_upper']:.4e}); rigorous L_op <= {upper0:.4e}")

    # 6. comparison on this block and this gradient
    if args.linf:
        lin_lo, lin_hi = args.linf
        lin_rig, lin_src = args.linf_rigorous or lin_hi, "--linf"
    else:
        cand = [Path(d_) / f"step{args.step:06d}" / "linf_bounds.json"
                for d_ in ("sign_linf/results/linf_bounds", "results/linf_bounds")]            # new layout, old flat one
        fl = next((f for f in cand if f.exists()), cand[0])
        assert fl.exists(), f"no L_inf bracket for step {args.step}: pass --linf LO HI (no {' or '.join(map(str, cand))})"
        jl = json.loads(fl.read_text())
        lin_lo, lin_hi, lin_rig, lin_src = jl["lower_bound"]["value"], jl["upper_bound"], jl["structural_bound"], str(fl)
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
    verdict = ("Muon's guaranteed decrease is below sign descent's for every value in both brackets" if ratio_g[1] < 1
               else "Muon's guaranteed decrease is above sign descent's for every value in both brackets" if ratio_g[0] > 1
               else "the brackets overlap: the guarantees do not decide between Muon and sign descent")
    rec["comparison"] = {"linf_source": lin_src, "methods": cmp_, "muon_over_sign_guaranteed": ratio_g,
                         "muon_over_sign_best": ratio_b, "verdict_guaranteed": verdict}
    rec |= {"lower": lower, "upper": upper_p, "upper_rigorous": upper0, "lambda_max": lmax,
            "products": rec.get("products", 0) + nprod["k"],
            "product_minutes": rec.get("product_minutes", 0) + nprod["sec"] / 60, "done": True}
    save()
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

log("ALL CHECKS PASSED" if not failures else f"{len(failures)} FAILED: " + "; ".join(failures))
sys.exit(1 if failures else 0)

"""EXPERIMENTAL, not used in the report (after muon_op.lmhead): other models for the certificate of the unembedding.

Besides M = I (x) A_c (muon_op/lmhead_bound.py), a Lanczos scout of --scout_steps steps on the Kronecker models
    M(d) = (diag(b) + d max(b) I) (x) (A + d lambda_max(A) I),   b_k = mean_t p_tk (1 - T_tk^2)^2,  A = mean_t h_t h_t^T,
which follow the curvature of each output row instead of bounding it. At steps 918 and 1530 every damping scored
worse than I (x) A_c, so muon_op.lmhead uses I (x) A_c alone. Same seeds as the original single-script run, so the
scout values are those in the "scout" field of the committed lmhead.json. Results:
muon_op/experimental/results/opnorm/stepNNNNNN_lm-head/lmhead_diag_models.json.

  python -m muon_op.experimental.lmhead_diag_models --ckpt $W8/model_step001530.safetensors --step 1530 --shard $VAL10
"""
import time
from pathlib import Path

import numpy as np

from common.power_method import lanczos_top
from muon_op.context import finish, log, require_done
from muon_op.lmhead import LmHead, factors, lmhead_parser
from muon_op.lmhead_bound import diag_kron_whitened_op, identity_model, model_parts


def candidate_models(fac, dampings):
    """name -> (diagonal of the output factor, input factor): I (x) A_c first, then the damped diag(b) (x) A."""
    models = {"identity": identity_model(fac)}
    lamA = np.linalg.eigvalsh(fac["A"])[-1]
    for dmp in dampings:
        models[f"diag {dmp:g}"] = (fac["b"] + dmp * fac["b"].max(), fac["A"] + dmp * lamA * np.eye(len(fac["A"])))
    return models


def main():
    p = lmhead_parser("EXPERIMENTAL: scout over diagonal Kronecker models for the unembedding's certificate")
    p.add_argument("--scout_steps", type=int, default=10, help="Lanczos steps per model")
    p.add_argument("--lm_dampings", type=float, nargs="+", default=[1.0, 0.1, 0.01, 0.001],
                   help="dampings d of the model (diag(b) + d max b I) (x) (A + d lambda_max(A) I)")
    args = p.parse_args()
    lm = LmHead(args, record_name="lmhead_diag_models.json",
                record_dir=Path(args.exp_out) / f"step{args.step:06d}_lm-head")
    lower = require_done(lm.outdir / "lmhead.json", "muon_op.lmhead")["lower"]
    fac = factors(lm, args)
    Qb = np.load(lm.outdir / "best_Q.npy").astype(np.float64)
    lm.rec.setdefault("scout", {})
    for mi, (mname, (bd, Ad)) in enumerate(candidate_models(fac, args.lm_dampings).items()):
        if mname in lm.rec["scout"]:
            continue
        sb, Am, Lm = model_parts(bd, Ad)
        floor = lower / float(np.sum((bd[:, None] * Qb) * (Qb @ Ad)))         # rho >= exact / model at the best Q
        ts = time.time()
        th, _, _ = lanczos_top(diag_kron_whitened_op(lm.mv, sb, Am, (lm.m, lm.n)), lm.m * lm.n, args.scout_steps,
                               np.random.default_rng([args.seed, 21, mi]), log=lambda s_: None)
        lm.rec["scout"][mname] = {"theta": th, "model_L_op": Lm, "estimate": th * Lm, "floor": floor * Lm,
                                  "minutes": (time.time() - ts) / 60}
        lm.save()
        log(f"   scout {mname}: rho ~ {th:.4e} after {args.scout_steps} steps, model L_op {Lm:.4e}, certificate ~ "
            f"{th * Lm:.4e} = {th * Lm / lower:.3f} x lower (floor {floor * Lm / lower:.3f})")
    best = min(lm.rec["scout"], key=lambda k: lm.rec["scout"][k]["estimate"])
    lm.rec |= {"best_model": best, "done": True}
    lm.save()
    log(f"lm_head: best model of the scout '{best}'")
    finish()


if __name__ == "__main__":
    main()

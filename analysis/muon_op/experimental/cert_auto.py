"""EXPERIMENTAL, not used in the report. Phase 3 with a choice of factors (after nkp_refit.py): the certificate of
muon_op/certificate.py, with K-FAC's factors or the refit's, whichever has the smaller floor (muon_op/damping.py).
It chose the refit for c_q, c_k, c_fc and mlp.c_proj of layer 11, but the refit's certificate was smaller only for
c_k and c_fc (by 5% and 3%) and larger for c_q and mlp.c_proj (by 1% and 9%). The report uses K-FAC throughout. Results:
muon_op/experimental/results/opnorm/<matrix>/cert_auto.json, the starting point of diag_basis_cert.py.

  python -m muon_op.experimental.cert_auto --ckpt $W8/model_step001530.safetensors --step 1530 --shard $VAL10
"""
import numpy as np

from muon_op.certificate import add_certificate_args, certify, kfac_factors, print_table
from muon_op.context import Block, block_parser, finish


def kfac_and_refit(block, name):
    e = block.exp_dir(name)
    sets = {"kfac": kfac_factors(block, name)}
    if (e / "A_nkp.npy").exists():
        sets["refit"] = (np.load(e / "B_nkp.npy"), np.load(e / "A_nkp.npy"))
    return sets


def main():
    p = add_certificate_args(block_parser("EXPERIMENTAL: certificate with the factor pair of smaller floor"))
    args = p.parse_args()
    block = Block(args)
    table = []
    for pi, name in enumerate(args.params):
        table.append((name, certify(block, args, pi, name, lambda nm: kfac_and_refit(block, nm), "cert_auto.json",
                                    "auto", out_dir=block.exp_dir(name))))
    print_table(table, args.kw_delta)
    finish()


if __name__ == "__main__":
    main()

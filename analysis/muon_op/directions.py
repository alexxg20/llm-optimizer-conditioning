"""Directions D whose exact curvature <D, G D> is known from earlier phases.

They serve as probes of a model M of G (model / exact at each of them) and give free lower bounds on
rho_M = lambda_max(M^-1/2 G M^-1/2) >= <D, G D> / <D, M D>, used to pick the damping and as a check of the
certificate (muon_op/damping.py, muon_op/certificate.py).
"""
import json

import numpy as np

from common.power_method import kron_maximiser


def phase1_probes(block, name, full):
    """Phase 1's vectors (muon_op/polar_ascent.py, record `full`) with their exact <D, G D>: the top eigenvector,
    the best polar-ascent Q and the gradient."""
    d = block.result_dir(name)
    m, n = block.shape(name)
    v = np.load(d / "top_eigvec.npy").astype(np.float64).reshape(m, n)
    g = np.load(d / "grad.npy").astype(np.float64)
    gr = full["gradient"]
    return {"top eigenvector": (v / np.linalg.norm(v), full["power"]["lambda_max"]),
            "best Q": (np.load(d / "best_Q.npy").astype(np.float64), full["lower"]),
            "gradient": (g, gr["gd_curvature_along_g"] * gr["fro"] ** 2)}


def known_directions(block, name, full):
    """Every direction with known exact <D, G D>: Phase 1's, K-FAC's maximiser and top eigenvector (Phase 2,
    muon_op/kfac.py) and, where the experimental refit was run (muon_op/experimental/nkp_refit.py), the refit's
    maximiser and top eigenvector (in muon_op/experimental/results). The certificates of the report were computed
    with the refit's directions available for layer 11; they only enter the damping candidates and the check of
    rho_M."""
    d = block.result_dir(name)
    out = dict(phase1_probes(block, name, full))
    kj = json.loads((d / "kfac.json").read_text())
    Bk, Ak = np.load(d / "B.npy").astype(np.float64), np.load(d / "A.npy").astype(np.float64)
    out["K-FAC maximiser"] = (kron_maximiser(Bk, Ak), kj["runs"]["kfac"]["start_value"])
    _, UB = np.linalg.eigh(Bk)
    _, VA = np.linalg.eigh(Ak)
    out["K-FAC top eigenvector"] = (np.outer(UB[:, -1], VA[:, -1]), kj["kfac_top_direction"]["exact_curvature"])
    e = block.exp_dir(name, create=False)
    fn = e / "nkp.json"
    if fn.exists() and "refit maximiser" in json.loads(fn.read_text()).get("exact", {}):
        ex = json.loads(fn.read_text())["exact"]
        Bn, An = np.load(e / "B_nkp.npy"), np.load(e / "A_nkp.npy")
        _, UB = np.linalg.eigh(Bn)
        _, VA = np.linalg.eigh(An)
        out["refit top eigenvector"] = (np.outer(UB[:, -1], VA[:, -1]), ex["refit top eigenvector"])
        out["refit maximiser"] = (kron_maximiser(Bn, An), ex["refit maximiser"])
    return out

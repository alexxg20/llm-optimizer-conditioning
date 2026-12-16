"""The damping of the Kronecker model: M(d) = B_d (x) A_d, B_d = B + d lambda_max(B) I, A_d = A + d lambda_max(A) I.

The certificate L_op <= rho_M L_op(M) (muon_op/certificate.py) holds for every d > 0. Damping lowers rho_M = lambda_max
of G whitened by M, because no direction of the model is tiny any more, but raises
L_op(M) = sum_i lambda_i(B_d) lambda_i(A_d). The damping is chosen in two steps:
  - floors, without products: rho_M >= <D, G D> / <D, M D> at every direction with known exact curvature
    (muon_op/directions.py), so floor(d) = max_D (...) x L_op(M(d)) is a lower bound on the certificate at d
  - a scout: a few Lanczos steps per damping, on the coarse grid where the floor is within --scout_floor of the
    smallest, then the two neighbours of the best, then further by sqrt(10) while the best is on the edge of what
    was tried. The Ritz value underestimates rho_M but ranks the dampings.
"""
import numpy as np

from common.power_method import kron_opnorm_max

COARSE = [1e-4, 1e-3, 1e-2, 1e-1]
FINE = {1e-4: [3e-5, 3e-4], 1e-3: [3e-4, 3e-3], 1e-2: [3e-3, 3e-2], 1e-1: [3e-2, 3e-1]}
GRID = sorted(set(COARSE) | {x for v in FINE.values() for x in v})


def eig_psd(M):
    """Eigenvalues (negatives clipped to 0) and eigenvectors of a symmetric PSD factor."""
    lam, V = np.linalg.eigh((M + M.T) / 2)
    return np.clip(lam, 0, None), V


def damped(eg, dmp):
    """Eigenvectors and eigenvalues of M + dmp lambda_max(M) I, from eg = eig_psd(M)."""
    lam, V = eg
    return V, lam + dmp * lam.max()


def floor_of(eg_B, eg_A, dmp, known):
    """max over the known directions of exact / model, times the model's L_op: no certificate at dmp is smaller."""
    VB, lB = damped(eg_B, dmp)
    VA, lA = damped(eg_A, dmp)
    Bd, Ad = (VB * lB) @ VB.T, (VA * lA) @ VA.T
    c_lo = max(t / float(np.sum((Bd @ D) * (D @ Ad))) for D, t in known.values())
    return c_lo * kron_opnorm_max(lB, lA)


def choose_damping(scout, floors, scout_floor, log):
    """The damping with the smallest scouted certificate. scout(d) returns the estimate theta_k(d) L_op(M(d));
    floors maps every damping of GRID to its floor."""
    best_floor = min(floors[x] for x in GRID)
    cands = [x for x in COARSE if floors[x] <= scout_floor * best_floor] or [min(COARSE, key=lambda x: floors[x])]
    log(f"   damping scout on {', '.join(f'{x:g}' for x in cands)} (floors "
        + ", ".join(f"{floors[x]:.4e}" for x in cands) + ")")
    est = {x: scout(x) for x in cands}
    for x in FINE[min(est, key=est.get)]:
        est[x] = scout(x)
    for _ in range(4):                       # best on the edge of what was tried: keep going by sqrt(10)
        dbest = min(est, key=est.get)
        if dbest == max(est) and dbest < 3:
            nxt = float(f"{dbest * 10 ** 0.5:.1g}")
        elif dbest == min(est) and dbest > 1e-6:
            nxt = float(f"{dbest / 10 ** 0.5:.1g}")
        else:
            break
        est[nxt] = scout(nxt)
    return min(est, key=est.get)

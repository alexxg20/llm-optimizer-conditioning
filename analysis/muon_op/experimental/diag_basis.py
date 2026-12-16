"""EXPERIMENTAL, not used in the report: models of G diagonal in a Kronecker eigenbasis,
M = sum_ij W_ij vec(u_i v_j^T) vec(u_i v_j^T)^T with W > 0 (m x n) and orthogonal U (m x m), V (n x n).
For W = lam_B lam_A^T, M is the Kronecker product B (x) A, so these models contain Phase 3's (diag_basis_cert.py)."""
import numpy as np


def diag_basis_opnorm_max(W):
    """max of sum_ij W_ij (U^T D V)_ij^2 over ||D||_op <= 1: the maximum weight matching of W, exactly.
    Upper bound: P = (U^T D V)^2 entrywise has row and column sums <= ||D||_op^2 <= 1 (row i of U^T D V is a rotated
    row of U^T D), and a linear function over that polytope (bipartite matchings, integral) peaks at a matching.
    Attained: D = U P V^T, P the matching's partial permutation, has ||D||_op = 1. For W = lam_B lam_A^T it equals
    common.power_method.kron_opnorm_max. Returns the value and the matching (rows, cols)."""
    from scipy.optimize import linear_sum_assignment
    W = np.clip(np.asarray(W, dtype=np.float64), 0, None)
    ri, ci = linear_sum_assignment(W, maximize=True)
    return float(W[ri, ci].sum()), (ri, ci)


def diag_basis_maximiser(U, V, rows_cols, shape):
    """D = U P V^T with P the partial permutation of a matching: the maximiser in diag_basis_opnorm_max."""
    P = np.zeros(shape)
    P[rows_cols] = 1.0
    return U @ P @ V.T


def diag_basis_whitened_op(Gop, U, V, W, shape):
    """x -> M^-1/2 G M^-1/2 x without forming M: M^-1/2 D = U ((U^T D V) / sqrt(W)) V^T."""
    h = 1 / np.sqrt(np.asarray(W, dtype=np.float64))

    def wh(D):
        return U @ ((U.T @ D @ V) * h) @ V.T

    def op(x):
        D = wh(np.asarray(x, dtype=np.float64).reshape(shape))
        Y = np.asarray(Gop(D.reshape(-1)), dtype=np.float64).reshape(shape)
        return wh(Y).reshape(-1)
    return op

"""The numerical claims behind the results, on small matrices with known answers (CPU, a few seconds).

Each test names the property it checks; the large runs rely on the same functions in common/power_method.py.
"""
import itertools

import numpy as np
import pytest

from common.power_method import (exact_max, exact_opnorm_2x2, jacobi_dominating, kron_certificate_dense,
                                 kron_maximiser, kron_opnorm_max, kw_eps, lanczos_top, polar_ascent, power_iteration,
                                 sign_ascent)


def random_psd(n, rank=None, seed=0):
    """A random PSD matrix, low rank if asked (the Gauss-Newton matrix is a sum of low-rank terms)."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, rank or n))
    return X @ X.T / (rank or n)


# ---------------------------------------------------------------- lambda_max (gradient descent)

def test_power_iteration_finds_lambda_max():
    G = random_psd(60, seed=1)
    lam_max = np.linalg.eigvalsh(G)[-1]
    hist, v = power_iteration(lambda x: G @ x, 60, iters=500, tol=1e-6)
    assert hist["rel_resid"][-1] < 1e-6                     # converged by its own criterion
    assert abs(hist["lambda"][-1] - lam_max) / lam_max < 1e-5
    assert hist["lambda"][-1] <= lam_max * (1 + 1e-6)       # a Rayleigh quotient is a lower bound


@pytest.mark.parametrize("seed", range(20))
def test_lanczos_ritz_value_and_kw_bound_bracket_lambda_max(seed):
    """theta <= lambda_max <= theta / (1 - eps): the probabilistic upper bound used for L_inf and L_op."""
    n, k = 300, 30
    G = random_psd(n, rank=40, seed=100 + seed)
    lam_max = np.linalg.eigvalsh(G)[-1]
    theta, _, _ = lanczos_top(lambda x: G @ x, n, k, np.random.default_rng(seed), log=lambda *a: None)
    assert theta <= lam_max * (1 + 1e-10)
    assert theta / (1 - kw_eps(n, k, 1e-3)) >= lam_max


def test_kw_eps_of_the_lm_head_runs():
    """eps = 0.0103 quoted for 80 Lanczos steps on lm_head (n = 50304 x 768) at probability 1e-3."""
    assert kw_eps(50304 * 768, 80, 1e-3) == pytest.approx(0.0103, abs=5e-5)


# ---------------------------------------------------------------- L_inf (sign descent)

def test_exact_max_is_the_maximum_over_all_sign_vectors():
    G = random_psd(10, rank=3, seed=2)
    brute = max(np.array(x) @ G @ np.array(x) for x in itertools.product([-1.0, 1.0], repeat=10))
    assert exact_max(G)[0] == pytest.approx(brute, rel=1e-12)


@pytest.mark.parametrize("seed", range(10))
def test_sign_ascent_never_decreases_and_stops_at_a_fixed_point(seed):
    n = 16
    G = random_psd(n, rank=4, seed=200 + seed)
    values = []

    def Gop(x):
        y = G @ x
        values.append(float(x @ y))
        return y

    x0 = np.random.default_rng(seed).choice([-1.0, 1.0], size=n)
    val, x, steps = sign_ascent(Gop, x0, iters=100)
    assert all(b >= a - 1e-12 for a, b in zip(values, values[1:]))      # eq. (15): no step lowers x^T G x
    assert steps < 100 and np.array_equal(x, np.where(G @ x >= 0, 1.0, -1.0))  # fixed point x = sign(G x)
    assert val <= exact_max(G)[0] + 1e-9                                 # every sign vector gives a lower bound


@pytest.mark.parametrize("seed", range(10))
def test_one_sign_step_gains_at_least_the_l1_norm(seed):
    """x'^T G x' >= 2 ||G x||_1 - x^T G x >= ||G x||_1 >= x^T G x for x' = sign(G x), eq. (15)."""
    G = random_psd(12, rank=3, seed=300 + seed)
    x = np.random.default_rng(seed).choice([-1.0, 1.0], size=12)
    y = G @ x
    xn = np.where(y >= 0, 1.0, -1.0)
    l1 = np.abs(y).sum()
    assert xn @ G @ xn >= 2 * l1 - x @ y - 1e-9
    assert 2 * l1 - x @ y >= l1 - 1e-9 >= x @ y - 2e-9


def diagonal_certificate(G, c):
    """Upper bound (16): L_inf <= sum(c) * lambda_max(C^-1/2 G C^-1/2), for any positive c."""
    s = 1 / np.sqrt(c)
    return c.sum() * np.linalg.eigvalsh(s[:, None] * G * s[None, :])[-1]


@pytest.mark.parametrize("seed", range(10))
def test_diagonal_certificates_bound_the_exact_maximum(seed):
    G = random_psd(14, rank=4, seed=400 + seed)
    exact, _ = exact_max(G)
    _, x, _ = sign_ascent(lambda v: G @ v, np.ones(14), iters=100)
    c_xstar = np.abs(G @ x)
    assert c_xstar.sum() == pytest.approx(x @ G @ x)          # at a fixed point, sum |G x*| = x*^T G x*
    rng = np.random.default_rng(seed)
    for c in (np.diag(G).copy(), c_xstar + 1e-12, rng.uniform(0.1, 1, 14)):
        assert diagonal_certificate(G, c) >= exact * (1 - 1e-10)


@pytest.mark.parametrize("seed", range(5))
def test_structural_certificate_dominates_the_lm_head_gauss_newton_matrix(seed):
    """Eq. (17): G <= diag(c), c_kl = (1/N) sum_t p_tk a_tk^2 |h_tl| ||h_t||_1, so L_inf <= sum(c) without an
    eigensolver. Checked on an explicit G of a small soft-capped unembedding (V = 3 tokens, d = 4, N = 6), with
    a_tk = 1 - tanh^2(z_tk / 30) the slope of the cap. This checks the derivation; the implementation is
    checked against the real hidden states by sign_linf.linf_bounds --mode small."""
    rng = np.random.default_rng(seed)
    V, d, N = 3, 4, 6
    W = rng.standard_normal((V, d)) * 20                     # large logits, so the cap matters
    H = rng.standard_normal((N, d))
    G = np.zeros((V * d, V * d))
    c = np.zeros((V, d))
    for h in H:
        z = W @ h
        a = 1 - np.tanh(z / 30) ** 2
        p = np.exp(30 * np.tanh(z / 30) - (30 * np.tanh(z / 30)).max())
        p /= p.sum()
        J = np.zeros((V, V * d))                             # d(capped logit k) / dW_kl = a_k h_l (row-major W)
        for k in range(V):
            J[k, k * d:(k + 1) * d] = a[k] * h
        G += J.T @ (np.diag(p) - np.outer(p, p)) @ J / N
        c += np.outer(p * a ** 2, np.abs(h) * np.abs(h).sum()) / N
    assert np.linalg.eigvalsh(np.diag(c.reshape(-1)) - G)[0] >= -1e-12 * np.abs(G).max()
    assert c.sum() >= exact_max(G)[0] * (1 - 1e-12)


@pytest.mark.parametrize("seed", range(10))
def test_kronecker_of_dominating_diagonals_bounds_the_kronecker_model(seed):
    """sign_linf.linf_block's kron certificate: diag(d_A) >= A and diag(d_B) >= B give diag(d_B (x) d_A) >= B (x) A,
    so sum(d) bounds L_inf of the K-FAC model; for the true G, (16) holds for this d like for any positive d.
    d_B (x) d_A is np.outer(d_B, d_A).ravel(), the flattening of the products (row-major, B on the output side)."""
    B, A = random_psd(3, rank=2, seed=500 + seed), random_psd(4, rank=3, seed=600 + seed)
    dB, dA = jacobi_dominating(B), jacobi_dominating(A)
    for M, dm in ((B, dB), (A, dA)):
        assert np.linalg.eigvalsh(np.diag(dm) - M)[0] >= -1e-12 * np.abs(M).max()
    K = np.kron(B, A)
    d = np.outer(dB, dA).ravel()
    assert np.allclose(np.diag(np.kron(np.diag(dB), np.diag(dA))), d)
    assert np.linalg.eigvalsh(np.diag(d) - K)[0] >= -1e-12 * np.abs(K).max()
    assert d.sum() >= exact_max(K)[0] * (1 - 1e-12)
    G = K + random_psd(12, rank=2, seed=700 + seed) * 0.3     # the true G differs from its Kronecker model
    assert diagonal_certificate(G, d) >= exact_max(G)[0] * (1 - 1e-10)


def test_kron_diagonal_has_the_layout_of_the_gradient():
    """For one token the gradient of a linear layer (m x n) is delta x^T, flattened row-major as in the products:
    its square is outer(diag(delta delta^T), diag(x x^T)).ravel(), i.e. np.outer(d_B, d_A) with B on the output side
    (np.outer(d_A, d_B) would be the transpose, which a square matrix like c_q would not reject)."""
    rng = np.random.default_rng(0)
    delta, x = rng.standard_normal(3), rng.standard_normal(5)
    g = np.outer(delta, x).ravel()
    assert np.allclose(g * g, np.outer(np.diag(np.outer(delta, delta)), np.diag(np.outer(x, x))).ravel())
    assert not np.allclose(g * g, np.outer(x * x, delta * delta).ravel())


def test_sampled_target_gradient_squares_estimate_the_gauss_newton_diagonal():
    """sign_linf.linf_block's diagonal certificate: per window, g = sum_t delta_t x_t^T is the gradient of the summed
    cross-entropy at targets drawn from the model, delta_t = U^T (p_t - e_y). The y_t are independent with
    E[p_t - e_y] = 0 and covariance diag(p_t) - p_t p_t^T, so E[g (.) g] / S = diag(G), G = (1/S) sum_t J_t^T H_t J_t
    the Gauss-Newton matrix of the mean loss. Checked on a linear layer W (m x n) read out by U (V x m)."""
    rng = np.random.default_rng(0)
    V, m, n, S = 5, 3, 4, 6
    U, W, X = rng.standard_normal((V, m)), rng.standard_normal((m, n)), rng.standard_normal((S, n))
    Z = X @ W.T @ U.T
    P = np.exp(Z - Z.max(1, keepdims=True))
    P /= P.sum(1, keepdims=True)
    G = np.zeros((m * n, m * n))
    for x, p in zip(X, P):
        J = U @ np.kron(np.eye(m), x[None, :])               # d logits / d W.reshape(-1), row-major W
        G += J.T @ (np.diag(p) - np.outer(p, p)) @ J / S
    K = 100_000
    Y = np.minimum((P.cumsum(1)[None, :, :] < rng.random((K, S, 1))).sum(2), V - 1)   # K x S targets drawn from p_t
    Delta = (P[None] - np.eye(V)[Y]) @ U                     # K x S x m
    g = np.einsum("ksm,sn->kmn", Delta, X).reshape(K, -1)
    est = (g * g).mean(0) / S
    assert est == pytest.approx(np.diag(G), rel=0.03)


# ---------------------------------------------------------------- L_op (Muon)

@pytest.mark.parametrize("seed", range(10))
def test_kronecker_certificate_bounds_the_exact_2x2_opnorm_constant(seed):
    rng = np.random.default_rng(seed)
    G = random_psd(4, seed=500 + seed)
    exact, _ = exact_opnorm_2x2(G)
    B, A = random_psd(2, seed=600 + seed), random_psd(2, seed=700 + seed)   # any positive definite pair is valid
    cert = kron_certificate_dense(G, B, A, damp=float(rng.uniform(0, 0.1)))
    assert cert["upper_bound"] >= exact * (1 - 1e-10)


def test_polar_ascent_never_decreases_and_the_kronecker_maximum_is_attained():
    m, n = 5, 4
    B, A = random_psd(m, seed=8), random_psd(n, seed=9)
    G = np.kron(B, A)
    top = kron_opnorm_max(np.linalg.eigvalsh(B), np.linalg.eigvalsh(A))
    res = polar_ascent(lambda x: G @ x, np.random.default_rng(0).standard_normal((m, n)), (m, n), iters=500,
                       tol=1e-12)
    assert all(b >= a - 1e-12 * abs(a) for a, b in zip(res["values"], res["values"][1:]))
    assert res["value"] <= top * (1 + 1e-10)                 # every iterate is a lower bound on L_op
    D = kron_maximiser(B, A).reshape(-1)
    assert D @ G @ D == pytest.approx(top, rel=1e-10)        # the closed form is attained at U_B V_A^T

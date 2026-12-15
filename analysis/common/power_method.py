import math, time
import numpy as np
from scipy.linalg import eigh_tridiagonal


def power_iteration(matvec, n, iters=100, tol=1e-3, seed=0, v0=None, min_iters=15):
    """Largest eigenvalue of a symmetric PSD operator, from matvec(v) alone.

    Stops when the relative residual ||Gv - lambda v|| / |lambda| < tol, but never before
    min_iters iterations (gives a warm start time to leave a non-top eigenvector).
    v0: optional starting vector (warm start); otherwise a random vector from seed.

    Records at every iteration:
      lambda       Rayleigh quotient v^T G v (estimate of lambda_max, a lower bound for PSD G)
      rel_change   |lambda_k - lambda_{k-1}| / |lambda_k|
      rel_resid    ||Gv - lambda v|| / |lambda|  (zero exactly when v is an eigenvector)
    """
    if v0 is None:
        rng = np.random.default_rng(seed)
        v = rng.standard_normal(n).astype(np.float32)
    else:
        v = np.asarray(v0, dtype=np.float32).copy()
    v /= np.linalg.norm(v)

    hist = {"iter": [], "lambda": [], "rel_change": [], "rel_resid": [], "seconds": []}
    lam_prev = None
    t0 = time.time()

    for k in range(1, iters + 1):
        w = matvec(v)                                   # one averaged Gauss-Newton-vector product
        lam = float(np.dot(v, w))                       # Rayleigh quotient
        resid = float(np.linalg.norm(w - lam * v)) / abs(lam)
        rel = abs(lam - lam_prev) / abs(lam) if lam_prev is not None else float("nan")

        hist["iter"].append(k)
        hist["lambda"].append(lam)
        hist["rel_change"].append(rel)
        hist["rel_resid"].append(resid)
        hist["seconds"].append(time.time() - t0)
        print(f"iter {k:4d}  lambda={lam:.6g}  rel_change={rel:.2e}  rel_resid={resid:.2e}", flush=True)

        if lam < 0:
            print("warning: negative Rayleigh quotient, the operator is not PSD or there is a bug")

        if resid < tol and k >= min_iters:
            print(f"converged after {k} iterations")
            break

        norm_w = np.linalg.norm(w)
        if norm_w == 0:
            raise RuntimeError("matvec returned zero: the vector is in the null space")
        v = w / norm_w
        lam_prev = lam

    return hist, v


def sign_ascent(Gop, x, iters):
    """Sign power iteration from the sign vector x: x <- sign(G x) until a fixed point, at most iters steps.

    For PSD G the value x^T G x never decreases, so it ends at a local maximum over sign vectors.
    Returns the value, the sign vector and the number of steps.
    """
    y = Gop(x)
    val = float(x @ y)
    steps = 0
    for steps in range(1, iters + 1):
        x_new = np.where(y >= 0, 1.0, -1.0)
        if np.array_equal(x_new, x):
            steps -= 1
            break
        y_new = Gop(x_new)
        val_new = float(x_new @ y_new)
        if val_new < val - 1e-9 * max(1.0, abs(val)):
            print("   warning: value decreased; numerical precision?", flush=True)
        x, y, val = x_new, y_new, val_new
    return val, x, steps


def sign_power(Gop, n, restarts, iters, rng):
    """Maximise x^T G x over sign vectors by sign_ascent from random sign vectors.

    Returns the best value, its sign vector and all restart values.
    """
    best_val, best_x = -np.inf, None
    values = []
    for r in range(restarts):
        val, x, steps = sign_ascent(Gop, rng.choice(np.array([-1.0, 1.0]), size=n), iters)
        values.append(val)
        print(f"  restart {r + 1}/{restarts}: value {val:.6e}, steps {steps}", flush=True)
        if val > best_val:
            best_val, best_x = val, x.copy()
    return best_val, best_x, values


def exact_max(Gs):
    """Brute force over all 2^n sign vectors (feasible for n up to about 22)."""
    m = Gs.shape[0]
    best, best_x = -np.inf, None
    chunk = 1 << 16
    for start in range(0, 1 << m, chunk):
        idx = np.arange(start, min(start + chunk, 1 << m), dtype=np.int64)
        bits = (idx[:, None] >> np.arange(m)) & 1
        X = 2.0 * bits - 1.0                             # rows are sign vectors
        vals = np.einsum("ij,ij->i", X @ Gs, X)          # x^T G x for every row
        k = int(np.argmax(vals))
        if vals[k] > best:
            best, best_x = float(vals[k]), X[k].copy()
    return best, best_x


def jacobi_dominating(A):
    """d with diag(d) >= A for a small PSD matrix A: diag(A) scaled by lambda_max(D^-1/2 A D^-1/2), D = diag(A)
    (floored at 1e-12 of its largest entry: any positive diagonal gives a valid d)."""
    a = np.maximum(np.diag(A), 1e-12 * np.diag(A).max())
    s = 1 / np.sqrt(a)
    return a * np.linalg.eigvalsh(s[:, None] * A * s[None, :])[-1]


def kw_eps(n, k, delta):
    """eps with 1.648 sqrt(n) exp(-sqrt(eps) (2k - 1)) = delta: after k Lanczos steps from a random start,
    lambda_max <= theta_k / (1 - eps) except with probability <= delta (Kuczynski & Wozniakowski 1992)."""
    eps = (math.log(1.648 * math.sqrt(n) / delta) / (2 * k - 1)) ** 2
    assert eps < 1, "too few Lanczos steps for this delta"
    return eps


def lanczos_top(matvec, n, k, rng, basis=None, log=print):
    """Largest Ritz value after k Lanczos steps from a random unit vector, without reorthogonalization
    (the largest Ritz value stays accurate). With basis (k x n, e.g. a memmap) also the top Ritz vector."""
    q = rng.standard_normal(n)
    q /= np.linalg.norm(q)
    q_prev, beta = np.zeros(n), 0.0
    al, be, track = [], [], []
    for j in range(k):
        if basis is not None:
            basis[j] = q
        w = matvec(q)
        a = float(q @ w)
        w -= a * q + beta * q_prev
        beta = float(np.linalg.norm(w))
        al.append(a)
        be.append(beta)
        q_prev, q = q, w / beta
        if (j + 1) % 10 == 0 or j + 1 == k:
            th = eigh_tridiagonal(np.array(al), np.array(be[:-1]), eigvals_only=True,
                                  select="i", select_range=(j, j))[0]
            track.append({"k": j + 1, "theta": float(th)})
            log(f"   Lanczos {j + 1:3d}: theta = {th:.6e}")
    th, s = eigh_tridiagonal(np.array(al), np.array(be[:-1]), select="i", select_range=(k - 1, k - 1))
    y = None
    if basis is not None:
        y = np.zeros(n)
        for j in range(k):
            y += s[j, 0] * basis[j]
    return float(th[0]), track, y


# ------------------------------------------------ operator-norm ball (Muon's geometry)
# A weight matrix D of shape (m, n) is the flat vector D.reshape(-1) (row-major, as in the products).
# L_op = max <D, G D> over ||D||_op <= 1. With this flattening, tr(B D A D^T) = x^T kron(B, A) x
# for B (m x m, output side) and A (n x n, input side).


def polar(X):
    """Polar factor U V^T of X = U diag(s) V^T (thin SVD): X with all singular values set to 1."""
    U, _, Vt = np.linalg.svd(X, full_matrices=False)
    return U @ Vt


def polar_ascent(Gop, Q0, shape, iters=200, tol=1e-6, log=None):
    """Polar power iteration Q <- polar(G Q): the operator-norm analogue of sign_ascent.

    Starts at Q0 / ||Q0||_op (on the ball, not yet semi-orthogonal: from D0 = the top eigenvector this gives
    f >= lambda_max, since ||D0||_op <= ||D0||_F = 1). f(Q) = <Q, G Q> never decreases for PSD G:
    f(Q') - f(Q) >= 2 <G Q, Q' - Q> >= 0, because Q' = polar(G Q) maximises <G Q, .> over the ball (the maximum
    is the nuclear norm ||G Q||_*). Every iterate is a lower bound on L_op. Stops when the gap
    (||G Q||_* - f(Q)) / f(Q) < tol; the gap is >= 0 and zero exactly at a fixed point Q = polar(G Q), a
    stationary point of f on the ball (a local, not necessarily global, maximum).
    """
    Q = np.asarray(Q0, dtype=np.float64).reshape(shape)
    Q = Q / np.linalg.norm(Q, 2)
    Y = np.asarray(Gop(Q.reshape(-1)), dtype=np.float64).reshape(shape)
    val = float((Q * Y).sum())
    values, max_drop, products, gap = [val], 0.0, 1, float("inf")
    for k in range(1, iters + 1):
        U, s, Vt = np.linalg.svd(Y, full_matrices=False)
        gap = (float(s.sum()) - val) / abs(val)
        if gap < tol:
            break
        Qn = U @ Vt
        Yn = np.asarray(Gop(Qn.reshape(-1)), dtype=np.float64).reshape(shape)
        vn = float((Qn * Yn).sum())
        products += 1
        max_drop = max(max_drop, (val - vn) / abs(val))
        Q, Y, val = Qn, Yn, vn
        values.append(val)
        if log is not None:
            log(f"   polar step {k:4d}: value {val:.8e} (gap before the step {gap:.2e})")
    else:                                                   # out of steps: the gap of the last iterate
        gap = (float(np.linalg.svd(Y, compute_uv=False).sum()) - val) / abs(val)
    return {"value": val, "Q": Q, "products": products, "gap": gap, "max_rel_drop": max_drop, "values": values}


def kron_opnorm_max(lam_B, lam_A):
    """max of tr(B D A D^T) over ||D||_op <= 1 for PSD B, A with eigenvalues lam_B, lam_A:
    sum_i lam_i(B) lam_i(A), both sorted decreasingly, over i < min(m, n). Attained at D = U_B V_A^T
    (top eigenvectors paired)."""
    b = np.sort(np.clip(lam_B, 0, None))[::-1]
    a = np.sort(np.clip(lam_A, 0, None))[::-1]
    r = min(len(a), len(b))
    return float(b[:r] @ a[:r])


def kron_maximiser(B, A):
    """D = U_B V_A^T with the eigenvectors sorted decreasingly: the maximiser in kron_opnorm_max."""
    _, UB = np.linalg.eigh(B)
    _, VA = np.linalg.eigh(A)
    r = min(len(A), len(B))
    return UB[:, ::-1][:, :r] @ VA[:, ::-1][:, :r].T


def nearest_kronecker(Gm, m, n):
    """B (m x m), A (n x n) minimising ||Gm - kron(B, A)||_F (Van Loan & Pitsianis 1993): the top singular pair of
    the rearrangement R[(i,k), (j,l)] = Gm[(i,j), (k,l)]. Signs are fixed so that tr B, tr A > 0.
    Returns B, A and the relative error ||Gm - kron(B, A)||_F / ||Gm||_F."""
    R = Gm.reshape(m, n, m, n).transpose(0, 2, 1, 3).reshape(m * m, n * n)
    U, s, Vt = np.linalg.svd(R, full_matrices=False)
    B = U[:, 0].reshape(m, m) * np.sqrt(s[0])
    A = Vt[0].reshape(n, n) * np.sqrt(s[0])
    if np.trace(B) < 0:
        B, A = -B, -A
    B, A = (B + B.T) / 2, (A + A.T) / 2
    return B, A, float(np.linalg.norm(Gm - np.kron(B, A)) / np.linalg.norm(Gm))


def inv_sqrt_psd(M, damp):
    """(M + damp * lambda_max(M) I)^-1/2 and the eigenvalues of M + damp * lambda_max(M) I (negatives clipped)."""
    lam, V = np.linalg.eigh((M + M.T) / 2)
    lam = np.clip(lam, 0, None) + damp * lam.max()
    assert lam.min() > 0, "singular factor: use damp > 0"
    return (V / np.sqrt(lam)) @ V.T, lam


def kron_certificate_dense(Gm, B, A, damp=0.0):
    """Upper bound on L_op from G <= c kron(B, A): L_op <= c * kron_opnorm_max(B, A), with the smallest such c,
    c = lambda_max(kron(B, A)^-1/2 G kron(B, A)^-1/2). Valid for any positive definite B, A (closeness of
    kron(B, A) to G only makes it tight). Dense G (Phase 0); for the full operator use kron_whitened_op."""
    Bm, lamB = inv_sqrt_psd(B, damp)
    Am, lamA = inv_sqrt_psd(A, damp)
    Wh = np.kron(Bm, Am)
    c = float(np.linalg.eigvalsh(Wh @ Gm @ Wh)[-1])
    return {"c": c, "kron_max": kron_opnorm_max(lamB, lamA), "upper_bound": c * kron_opnorm_max(lamB, lamA)}


def kron_whitened_op(Gop, Bm, Am, shape):
    """x -> kron(Bm, Am) G kron(Bm, Am) x without forming the Kronecker product: D -> Bm (G(Bm D Am)) Am."""
    def op(x):
        D = Bm @ np.asarray(x, dtype=np.float64).reshape(shape) @ Am
        Y = np.asarray(Gop(D.reshape(-1)), dtype=np.float64).reshape(shape)
        return (Bm @ Y @ Am).reshape(-1)
    return op


def diag_basis_opnorm_max(W):
    """max of sum_ij W_ij (U^T D V)_ij^2 over ||D||_op <= 1, for W >= 0 (m x n) and any orthogonal U (m x m),
    V (n x n): the maximum weight matching of W, exactly.
    Upper bound: P = (U^T D V)^2 entrywise has row and column sums <= ||D||_op^2 <= 1 (row i of U^T D V is a
    rotated row of U^T D), and a linear function over that polytope (bipartite matchings, integral) peaks at a
    matching. Attained: D = U P V^T, P the matching's partial permutation, has ||D||_op = 1. For
    W = lam_B lam_A^T it equals kron_opnorm_max. Returns the value and the matching (rows, cols)."""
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
    """x -> M^-1/2 G M^-1/2 x for M = sum_ij W_ij vec(u_i v_j^T) vec(u_i v_j^T)^T (W > 0), without forming M:
    M^-1/2 D = U ((U^T D V) / sqrt(W)) V^T. With W = lam_B lam_A^T it is kron_whitened_op."""
    h = 1 / np.sqrt(np.asarray(W, dtype=np.float64))

    def wh(D):
        return U @ ((U.T @ D @ V) * h) @ V.T

    def op(x):
        D = wh(np.asarray(x, dtype=np.float64).reshape(shape))
        Y = np.asarray(Gop(D.reshape(-1)), dtype=np.float64).reshape(shape)
        return wh(Y).reshape(-1)
    return op


def exact_opnorm_2x2(G4):
    """Exact L_op for 2 x 2 matrices (G4 is 4 x 4). The maximum of a convex function over the ball is at an extreme
    point, an orthogonal matrix: a rotation c I + s J or a reflection c F + s K, J = [[0,-1],[1,0]],
    F = [[1,0],[0,-1]], K = [[0,1],[1,0]]. On each family f = (c, s) M (c, s)^T with M = E^T G E, so the
    maximum is the larger lambda_max(M). Returns the value and the maximiser."""
    best, Dbest = -np.inf, None
    for E in (np.array([[1, 0, 0, 1], [0, -1, 1, 0]], float).T, np.array([[1, 0, 0, -1], [0, 1, 1, 0]], float).T):
        lam, V = np.linalg.eigh(E.T @ G4 @ E)
        if lam[-1] > best:
            best, Dbest = float(lam[-1]), (E @ V[:, -1]).reshape(2, 2)
    return best, Dbest


def plot_history(hist, out_png, title):
    import matplotlib
    matplotlib.use("Agg")                               # no display needed on the cluster
    import matplotlib.pyplot as plt

    it = hist["iter"]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))

    ax[0].plot(it, hist["lambda"], marker=".")
    ax[0].set_title("lambda estimate (Rayleigh quotient)")
    ax[0].set_xlabel("power iteration")

    ax[1].semilogy(it, hist["rel_change"], marker=".")
    ax[1].set_title("relative change in lambda")
    ax[1].set_xlabel("power iteration")

    ax[2].semilogy(it, hist["rel_resid"], marker=".")
    ax[2].set_title("relative residual ||Gv - lambda v|| / |lambda|")
    ax[2].set_xlabel("power iteration")

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_png, dpi=120)
    plt.close(fig)
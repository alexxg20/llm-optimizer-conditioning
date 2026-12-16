"""The model of G that bounds it from above on the unembedding, G <= I (x) A_c, and the operators of its certificate.

lm_head maps the final hidden state h_t (d) to logits z_t = 30 tanh(W h_t / 30) (V). For a direction X (V x d),
J_t X = D_t (X h_t) with D_t = diag(1 - T_t^2), T_t = tanh(W h_t / 30), and <X, G X> = mean_t u_t^T H_t u_t with
u_t = D_t X h_t and H_t = diag(p_t) - p_t p_t^T. Two bounds on the variance u^T H_t u:
  - it is at most the mean square: u^T H_t u <= sum_k p_tk u_k^2 <= max_k p_tk ||u||^2
  - Popoviciu: Var_p(u) <= (max u - min u)^2 / 4 <= ||u||^2 / 2
and the soft cap's slope is at most max_k (1 - T_tk^2) <= 1, so
    G <= I (x) A_c,   A_c = mean_t c_t h_t h_t^T,   c_t = min(max_k p_tk, 1/2) max_k (1 - T_tk^2)^2,
and L_op <= L_op(I (x) A_c) = tr(A_c): a rigorous bound from one pass over the tokens. The certificate
(muon_op/lmhead.py, step 5) tightens it with rho_M <= 1 for M = I (x) A_c.
"""
import numpy as np
import torch

from common.power_method import kron_opnorm_max


def lmhead_factors(Wt, hs, chunk=1024):
    """One pass over the hidden states hs (list of S x d tensors) for lm_head weights Wt (V x d), on Wt's device:
    A = mean h h^T; A_c = mean c_t h h^T (above); b_k = mean p_tk (1 - T_tk^2)^2, the output factor of the
    experimental model diag(b) (x) A (muon_op/experimental/lmhead_diag_models.py)."""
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


def identity_model(fac):
    """M = I (x) A_c as (diagonal of the output factor, input factor), with a 1e-9 relative jitter on A_c so that
    M^-1/2 exists (any positive definite M gives a valid certificate)."""
    V, n = len(fac["b"]), len(fac["Ac"])
    return np.ones(V), fac["Ac"] + 1e-9 * np.trace(fac["Ac"]) / n * np.eye(n)


def model_parts(bd, Ad):
    """(sb, Am, L_op(M)) for M = diag(bd) (x) Ad: M^-1/2 = diag(sb) (x) Am, L_op(M) = sum_i lambda_i(B) lambda_i(A)."""
    lam, Vm = np.linalg.eigh((Ad + Ad.T) / 2)
    assert lam.min() > 0 and bd.min() > 0, "singular model"
    return 1 / np.sqrt(bd), (Vm / np.sqrt(lam)) @ Vm.T, kron_opnorm_max(bd, lam)


def diag_kron_whitened_op(Gop, sb, Am, shape):
    """x -> M^-1/2 G M^-1/2 x for M = diag(1 / sb^2) (x) Am^-2, i.e. D -> diag(sb) G(diag(sb) D Am) Am."""
    def op(x):
        D = (sb[:, None] * np.asarray(x, dtype=np.float64).reshape(shape)) @ Am
        Y = np.asarray(Gop(D.reshape(-1)), dtype=np.float64).reshape(shape)
        return ((sb[:, None] * Y) @ Am).reshape(-1)
    return op

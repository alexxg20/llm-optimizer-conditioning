import copy
import numpy as np
import torch
import torch.nn.functional as F
from torch.func import functional_call, jvp, vjp

def prox_hvp(model, theta_ref, x, attn_blocksize, v):
    """Gauss–Newton (= Hessian of L_prox) times v, for one window x.

    theta_ref, v: dicts with the same keys (the parameters being analysed).
    Parameters not in theta_ref are taken from the model and held fixed.
    """
    S = x.shape[-1]
    f = lambda params: functional_call(model, params, (x, None, attn_blocksize, True))[0]

    f0, Jv = jvp(f, (theta_ref,), (v,))                 # forward mode: nothing stored for later
    p = torch.softmax(f0.float(), dim=-1)
    u = (p * Jv - p * (p * Jv).sum(-1, keepdim=True)) / S
    del f0, Jv, p                                       # free the logit-sized tensors

    _, vjp_fn = vjp(f, theta_ref)                       # only now build the backward graph
    (Hv,) = vjp_fn(u)
    del vjp_fn, u
    return Hv


def make_matvec_windows(model, theta_ref, windows, attn_blocksize):
    """v ↦ average over windows of H_i v, for the power method. Vectors live on the CPU."""
    names = list(theta_ref.keys())
    shapes = [theta_ref[n].shape for n in names]
    sizes = [theta_ref[n].numel() for n in names]
    n_total = sum(sizes)

    def matvec(vec_np):
        parts = np.split(vec_np, np.cumsum(sizes)[:-1])
        v = {n: torch.from_numpy(np.ascontiguousarray(p)).view(s).cuda()
             for n, p, s in zip(names, parts, shapes)}
        acc = np.zeros(n_total, dtype=np.float32)
        for x in windows:
            Hv = prox_hvp(model, theta_ref, x, attn_blocksize, v)
            acc += np.concatenate([Hv[n].reshape(-1).cpu().numpy() for n in names])
            del Hv
        del v
        return acc / len(windows)

    return matvec, n_total

# add to prox_hvp.py
import torch.nn.functional as F

def cache_hidden(model, windows, attn_blocksize):
    """Final normalised hidden states (input to lm_head) for each window, stored on the CPU."""
    store = {}
    hook = model.lm_head.register_forward_hook(lambda m, inp, out: store.__setitem__("h", inp[0].detach()))
    hs = []
    with torch.no_grad():
        for x in windows:
            model(x, None, attn_blocksize, True)
            hs.append(store["h"][0].float().cpu())        # (S, 768)
    hook.remove()
    return hs

def make_matvec_lmhead(W_ref, hs):
    """Same operator as make_matvec_windows(..., params='lm_head'), using cached hidden states."""
    shape, n = W_ref.shape, W_ref.numel()

    def matvec(vec_np):
        v = torch.from_numpy(np.ascontiguousarray(vec_np)).view(shape).cuda()
        acc = torch.zeros(shape, device="cuda")
        for h_cpu in hs:
            h = h_cpu.cuda()
            S = h.shape[0]
            f = lambda Wt: 30 * torch.tanh(F.linear(h, Wt) / 30)
            z, Jv = jvp(f, (W_ref,), (v,))
            p = torch.softmax(z, dim=-1)
            u = (p * Jv - p * (p * Jv).sum(-1, keepdim=True)) / S
            del z, Jv, p
            _, vjp_fn = vjp(f, W_ref)
            acc += vjp_fn(u)[0]
            del u, vjp_fn, h
        return (acc / len(hs)).reshape(-1).cpu().numpy()

    return matvec, n

def block_mask(idx, attn_blocksize):
    """Attention mask of GPT.forward for one window of token ids: causal, same document, sliding window."""
    docs = (idx == 50256).cumsum(0)
    pos = torch.arange(len(idx), device=idx.device)
    return ((pos[:, None] >= pos[None, :]) & (docs[:, None] == docs[None, :])
            & ((pos[:, None] - pos[None, :]) < attn_blocksize))


def cache_last_block(model, windows, attn_blocksize):
    """Inputs of the last block for each window: x (after the skip connection), vi, x0, on the CPU."""
    store = {}
    hook = model.transformer.h[-1].register_forward_pre_hook(lambda m, args: store.__setitem__("a", args[:3]))
    cache = []
    with torch.no_grad():
        for w in windows:
            model(w, None, attn_blocksize, True)
            cache.append(tuple(t.detach().float().cpu() for t in store["a"]))
    hook.remove()
    return cache


def make_matvec_last_block(model, names, windows, cache, attn_blocksize, dtype=torch.float32):
    """G v for parameters of the last block (names relative to it, e.g. 'attn.c_v.weight'), from cached inputs.

    Same operator as make_matvec_windows on those parameters, but each product runs only the last block,
    the final norm and lm_head. dtype=torch.float64 evaluates the function in float64 (for checks); the
    rotary angles stay the float32 ones, since they are part of the model as trained, but rms_norm takes the
    float64 eps (2.2e-16 instead of 1.2e-7), so float32-float64 differences slightly overstate rounding.
    """
    from .gpt_model import norm
    assert len(windows) == len(cache), "one cache entry per window"
    blk, head = model.transformer.h[-1], model.lm_head
    if dtype != torch.float32:
        # the rotary cos/sin cache may hold functorch wrappers from an earlier jvp, which deepcopy cannot copy
        rot = blk.attn.rotary
        rot.seq_len_cached = rot.cos_cached = rot.sin_cached = None
        inv_freq = rot.inv_freq.clone()
        blk, head = copy.deepcopy(blk).to(dtype), copy.deepcopy(head).to(dtype)
        blk.attn.rotary.inv_freq = inv_freq
    params = dict(blk.named_parameters())
    theta = {k: params[k].detach() for k in names}
    shapes = [theta[k].shape for k in names]
    sizes = [theta[k].numel() for k in names]

    def matvec(vec_np):
        parts = np.split(np.asarray(vec_np), np.cumsum(sizes)[:-1])
        v = {k: torch.from_numpy(np.ascontiguousarray(p)).to("cuda", dtype).view(s)
             for k, p, s in zip(names, parts, shapes)}
        acc = {k: torch.zeros(s, device="cuda", dtype=dtype) for k, s in zip(names, shapes)}
        for w, (x, vi, x0) in zip(windows, cache):
            x, vi, x0 = (t.to("cuda", dtype) for t in (x, vi, x0))
            mask = block_mask(w, attn_blocksize)
            S = x.shape[1]
            f = lambda p: (30 * torch.tanh(head(norm(functional_call(blk, p, (x, vi, x0, mask)))) / 30))[0]
            z, Jv = jvp(f, (theta,), (v,))
            prob = torch.softmax(z, dim=-1)
            u = (prob * Jv - prob * (prob * Jv).sum(-1, keepdim=True)) / S
            del z, Jv, prob
            _, vjp_fn = vjp(f, theta)
            (Hv,) = vjp_fn(u)
            for k in names:
                acc[k] += Hv[k]
            del u, vjp_fn, Hv
        out = torch.cat([acc[k].reshape(-1) for k in names]) / len(cache)
        return out.double().cpu().numpy()

    return matvec, sum(sizes)

def lmhead_chunk_loss_grad(H, y, Wt, want_grad):
    """Cross-entropy of the soft-capped logits at each position of one chunk, and the chunk's summed gradient in W."""
    T = torch.tanh(H @ Wt.T / 30)
    Fz = 30 * T
    lse = torch.logsumexp(Fz, dim=1)
    lt = (lse - Fz.gather(1, y[:, None]).squeeze(1)).double()
    if not want_grad:
        return lt, None
    R = torch.exp(Fz - lse[:, None])
    R[torch.arange(len(y), device=y.device), y] -= 1                # softmax minus one-hot
    return lt, (R * (1 - T * T)).T @ H


def lmhead_loss_grad(Wt, hs, targets, chunk, want_grad=False):
    """Mean loss over all cached positions (hs[i] predicts targets[i]) and, with want_grad, its gradient in W."""
    loss = torch.zeros((), dtype=torch.float64, device="cuda")
    g = torch.zeros_like(Wt) if want_grad else None
    for h_cpu, y in zip(hs, targets):
        for c0 in range(0, len(y), chunk):
            lt, gc = lmhead_chunk_loss_grad(h_cpu[c0 : c0 + chunk].cuda(), y[c0 : c0 + chunk], Wt, want_grad)
            loss += lt.sum()
            if want_grad:
                g += gc
    N = sum(len(y) for y in targets)
    return float(loss) / N, (g / N if want_grad else None)


def lmhead_quadratic_forms(Wt, hs, targets, X, chunk):
    """x^T G x and x^T H x for the lm_head direction X (V x d): Gauss-Newton and exact Hessian of the mean loss.
    With a_tk = h_t . x_k and F = 30 tanh(z / 30): dF/ds = D a and d2F/ds2 = -(2/30) T D a^2 along W + s X, so
    x^T H x = x^T G x + (1/N) sum_t sum_k (p_tk - y_tk) (-(2/30) T_tk D_tk a_tk^2)."""
    gn = torch.zeros((), dtype=torch.float64, device="cuda")
    res = torch.zeros((), dtype=torch.float64, device="cuda")
    for h_cpu, y in zip(hs, targets):
        for c0 in range(0, len(y), chunk):
            H, yc = h_cpu[c0 : c0 + chunk].cuda(), y[c0 : c0 + chunk]
            T = torch.tanh(H @ Wt.T / 30)
            Pc = torch.softmax(30 * T, dim=1)
            D = 1 - T * T
            A = H @ X.T
            U = D * A
            gn += ((Pc * U * U).sum(1, dtype=torch.float64) - (Pc * U).sum(1, dtype=torch.float64) ** 2).sum()
            Pc[torch.arange(len(yc), device=yc.device), yc] -= 1
            res += (Pc * (-(2 / 30) * T * D * A * A)).sum(dtype=torch.float64)
            del T, Pc, D, A, U
    N = sum(len(y) for y in targets)
    return float(gn) / N, float(gn + res) / N

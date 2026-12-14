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
            del u, vjp_fn
            h = None                                    # frees this window's hidden states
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


def tail_context(model, layer, w, attn_blocksize):
    """Everything block `layer` and the blocks after it read from earlier, for one window, as GPT.forward computes
    it (no gradients): the block's input x (after the U-net skip connection if it is a decoder block), the skip
    connections still on the stack, x0, the value embeddings vi and the attention mask. Recomputed per call instead
    of cached: for layer 5 the stack holds 5 activations per window (~8 GB on the CPU for 128 x 4096 tokens), and
    the forward through the earlier blocks costs ~10% of a Gauss-Newton product through the later ones."""
    from .gpt_model import norm
    h, ne = model.transformer.h, model.num_encoder_layers
    with torch.no_grad():
        mask = block_mask(w, attn_blocksize)
        x = norm(model.transformer.wte(w[None]).float())
        x0 = x
        vi = model.transformer.vte(w[None]).float().chunk(len(h), dim=-1)
        skips = []
        for i in range(layer):
            if i >= ne:
                x = x + model.skip_weights[i - ne] * skips.pop()
            x = h[i](x, vi[i], x0, mask)
            if i < ne:
                skips.append(x)
        if layer >= ne:
            x = x + model.skip_weights[layer - ne] * skips.pop()
    return x, skips, x0, vi, mask


def tail_body(model, layer, p, ctx, checkpoint=False):
    """Residual stream after the last block (1 x S x d), before the final norm, as a function of the parameters p of
    block `layer` (names relative to the block), from tail_context: block `layer` with p, then the later blocks with
    their skip connections. checkpoint=True recomputes each later block in the backward pass instead of keeping its
    activations (the explicit attention keeps ~0.4 GB per block at 4096 tokens); the values are unchanged."""
    from torch.utils.checkpoint import checkpoint as ckpt
    x, skips, x0, vi, mask = ctx
    skips = list(skips)                                 # the caller's stack is reused for every product
    h, ne = model.transformer.h, model.num_encoder_layers
    for i in range(layer, len(h)):
        if i > layer and i >= ne:
            x = x + model.skip_weights[i - ne] * skips.pop()
        if i == layer:
            x = functional_call(h[i], p, (x, vi[i], x0, mask))
        elif checkpoint:
            x = ckpt(h[i], x, vi[i], x0, mask, use_reentrant=False)
        else:
            x = h[i](x, vi[i], x0, mask)
        if i < ne:
            skips.append(x)
    return x


def tail_head(model, x):
    """Soft-capped logits of GPT.forward from the residual stream x (1 x s x d): token by token, so it can be chunked."""
    from .gpt_model import norm
    return 30 * torch.tanh(model.lm_head(norm(x)) / 30)


def tail_logits(model, layer, p, ctx):
    """Soft-capped logits (S x V) of GPT.forward as a function of the parameters p of block `layer`, from tail_context.
    For the last block this is the function of make_matvec_last_block. Keeps all S x V logits: for tests."""
    return tail_head(model, tail_body(model, layer, p, ctx))[0]


def tail_loss_backward(model, layer, p, ctx, target_fn, scale, want_grad, chunk=1024):
    """scale * (summed cross-entropy of the soft-capped logits over the window's tokens), with block `layer`'s
    parameters p; the targets of tokens c0:c1 are target_fn(z, c0, c1), z their logits (detached). With want_grad,
    backpropagates into p (grads accumulate in the leaves of p; hooks on block `layer` fire as usual). The logits
    are formed `chunk` tokens at a time and the later blocks are checkpointed, so memory stays ~ one block plus one
    chunk of logits. Returns the loss as a float."""
    with torch.set_grad_enabled(want_grad):
        xo = tail_body(model, layer, p, ctx, checkpoint=want_grad)
    xd = xo.detach().requires_grad_(want_grad)
    total = 0.0
    for c0 in range(0, xd.shape[1], chunk):
        c1 = min(c0 + chunk, xd.shape[1])
        with torch.set_grad_enabled(want_grad):
            z = tail_head(model, xd[:, c0:c1])[0].float()
            loss = F.cross_entropy(z, target_fn(z.detach(), c0, c1), reduction="sum") * scale
            if want_grad:
                loss.backward()
        total += loss.item()
        del z, loss
    if want_grad:
        xo.backward(xd.grad)
    return total


def make_matvec_tail(model, layer, names, windows, attn_blocksize, chunk=1024):
    """G v for parameters of block `layer` (names relative to it): the operator of make_matvec_windows on those
    parameters, running per window the earlier blocks without gradients (tail_context) and the Gauss-Newton product
    through block `layer` and everything after it. float32 only.

    G = J_body^T (J_head^T H J_head) J_body, with body = block `layer` and the later blocks, head = final norm,
    lm_head and soft cap. head acts token by token, so: (1) forward mode through the body gives the residual stream
    and its tangent (S x d, small); (2) per chunk of tokens, forward mode through the head, u = H J_head (tangent) / S
    and reverse mode back to the residual stream; (3) one reverse pass through the body with the later blocks
    checkpointed. The full S x V logits never exist at once (they took ~0.8 GB per copy at 4096 tokens)."""
    blk = model.transformer.h[layer]
    dev = next(model.parameters()).device
    params = dict(blk.named_parameters())
    theta = {k: params[k].detach() for k in names}
    shapes = [theta[k].shape for k in names]
    sizes = [theta[k].numel() for k in names]
    head = lambda xc: tail_head(model, xc)

    def matvec(vec_np):
        parts = np.split(np.asarray(vec_np), np.cumsum(sizes)[:-1])
        v = {k: torch.from_numpy(np.ascontiguousarray(p)).to(dev, torch.float32).view(s)
             for k, p, s in zip(names, parts, shapes)}
        acc = {k: torch.zeros(s, device=dev) for k, s in zip(names, shapes)}
        for w in windows:
            ctx = tail_context(model, layer, w, attn_blocksize)
            xo, xdot = jvp(lambda p: tail_body(model, layer, p, ctx), (theta,), (v,))
            S = xo.shape[1]
            xbar = torch.empty_like(xo)
            for c0 in range(0, S, chunk):
                xc, xdc = xo[:, c0 : c0 + chunk], xdot[:, c0 : c0 + chunk]
                z, Jv = jvp(head, (xc,), (xdc,))
                prob = torch.softmax(z, dim=-1)
                u = (prob * Jv - prob * (prob * Jv).sum(-1, keepdim=True)) / S
                del z, Jv, prob
                _, vjp_fn = vjp(head, xc)
                xbar[:, c0 : c0 + chunk] = vjp_fn(u)[0]
                del u, vjp_fn
            del xo, xdot
            th = {k: theta[k].detach().requires_grad_(True) for k in names}
            with torch.enable_grad():
                xo = tail_body(model, layer, th, ctx, checkpoint=True)
                Hv = torch.autograd.grad(xo, [th[k] for k in names], grad_outputs=xbar)
            for k, g in zip(names, Hv):
                acc[k] += g
            del xo, xbar, Hv, th
            ctx = None                                  # frees this window's context
        out = torch.cat([acc[k].reshape(-1) for k in names]) / len(windows)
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

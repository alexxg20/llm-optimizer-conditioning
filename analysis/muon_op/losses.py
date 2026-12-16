"""The loss of one block's matrix, its gradient (checked by central differences), and passes with targets sampled
from the model, which estimate G without forming it.

Sampled targets. G = mean_w (1/S) sum_t J_t^T H_t J_t, with H_t = diag(p_t) - p_t p_t^T the Hessian of the
cross-entropy in the soft-capped logits. With targets y_t drawn from softmax(z_t), independently, the gradient g^ of
the SUMMED loss satisfies E[g^ g^^T] = sum_t J_t^T H_t J_t, so (1/S) E[<g^, D>^2] = <D, G_w D> exactly. For a linear
layer y_t = W x_t, g^ = sum_t delta_t x_t^T with delta_t = d loss / d y_t (row-major flattening, as the products).
"""
import time

import numpy as np
import torch
import torch.nn.functional as F

from muon_op.context import check, log


def loss_grad(block, name, Wmat, idx, want_grad):
    """Mean cross-entropy over the windows idx, as GPT.forward computes it (soft-capped logits), with the matrix
    `name` of the block set to Wmat; with want_grad also its gradient there. G is the Gauss-Newton matrix of this
    same function (Block.make_mv: 1/S per window, mean over windows)."""
    from common.prox_hvp import tail_context, tail_loss_backward
    p_ = {name: Wmat.detach().clone().requires_grad_(want_grad)}
    total = 0.0
    for i in idx:
        if not block.last:
            ctx = tail_context(block.model, block.layer, block.windows[i], block.attn_blocksize)
            total += tail_loss_backward(block.model, block.layer, p_, ctx, lambda z, c0, c1: block.targets[i][c0:c1],
                                        1 / (len(block.windows[i]) * len(idx)), want_grad)
            continue
        with torch.set_grad_enabled(want_grad):
            z = block.logits_of(p_, i)
            loss = F.cross_entropy(z.float(), block.targets[i]) / len(idx)
            if want_grad:
                loss.backward()
        total += loss.item()
    return total, (p_[name].grad.double().cpu().numpy() if want_grad else None)


def fd_check(block, name, tag):
    """Gradient on 4 windows against central differences along its own direction, at step h0 (loss change ~3e-3)
    and h0/4, h0/16. The truncation error of a central difference is O(h^2), so it should shrink ~16x per step until
    float32 rounding takes over; the check passes if the smallest error is below 1%."""
    W0 = block.params[name].detach()
    _, g4 = loss_grad(block, name, W0, range(4), True)
    ng = np.linalg.norm(g4)
    u = torch.from_numpy(g4 / ng).to(W0)
    h0 = 3e-3 / ng
    fds, errs = [], []
    for h in (h0, h0 / 4, h0 / 16):
        lp = loss_grad(block, name, W0 + h * u, range(4), False)[0]
        lm = loss_grad(block, name, W0 - h * u, range(4), False)[0]
        fds.append((lp - lm) / (2 * h))
        errs.append(abs(fds[-1] - ng) / ng)
    detail = (f"|g4| = {ng:.6e}; central differences at h0 = {h0:.2e}, h0/4, h0/16: "
              + ", ".join(f"{f:.6e}" for f in fds) + "; relative errors " + ", ".join(f"{e:.1e}" for e in errs))
    chk = check(f"{tag}: gradient vs central difference (4 windows)", min(errs) <= 1e-2, detail)
    return chk | {"g4_norm": ng, "h0": h0, "fd": fds, "rel_errors": errs}


def sample_pass(block, need, samples, consume, label, seed):
    """One pass over the windows with `samples` sampled-target backward passes per window, through the same autograd
    path as loss_grad: a fresh forward per sample, a plain loss.backward(), the global RNG. Tensor hooks read each
    matrix's input x (S x n) and output gradient delta (S x m); consume(name, x, delta, s) receives them in float64.
    The RNG is reseeded, so every pass draws the same targets. Returns the number of tokens (windows x S)."""
    from common.prox_hvp import tail_context, tail_loss_backward
    ts = time.time()
    mods = {nm: block.blk.get_submodule(nm.rsplit(".", 1)[0]) for nm in need}
    p_all = {nm: block.params[nm].detach().requires_grad_(True) for nm in need}
    torch.manual_seed(seed)
    ntok = 0
    sample = lambda z, c0, c1: torch.multinomial(torch.softmax(z, dim=-1), 1).squeeze(1)
    for i in range(len(block.windows)):
        S = len(block.windows[i])
        ctx = None if block.last else tail_context(block.model, block.layer, block.windows[i], block.attn_blocksize)
        for s in range(samples):
            xin, dout = {}, {}

            def fwd_hook(mod, inp, out, nm):
                xin[nm] = inp[0].detach()
                out.register_hook(lambda g_, nm=nm: dout.__setitem__(nm, g_.detach()))

            hooks = [mods[nm].register_forward_hook(lambda mod, inp, out, nm=nm: fwd_hook(mod, inp, out, nm))
                     for nm in need]
            try:
                if block.last:
                    with torch.set_grad_enabled(True):
                        z = block.logits_of(p_all, i).float()
                        yhat = torch.multinomial(torch.softmax(z.detach(), dim=-1), 1).squeeze(1)
                        loss = F.cross_entropy(z, yhat, reduction="sum")
                        loss.backward()
                        del z, loss
                else:
                    # targets drawn chunk by chunk: the same distribution, a different order of RNG draws
                    tail_loss_backward(block.model, block.layer, p_all, ctx, sample, 1.0, True)
            finally:
                for h_ in hooks:
                    h_.remove()
            for nm in need:
                p_all[nm].grad = None
                consume(nm, xin[nm].reshape(S, -1).double(), dout[nm].reshape(S, -1).double(), s)
            xin.clear()  # free the tensors; `del` would unbind a name the nested function reads
            dout.clear()
        ntok += S
        if i == 0:
            log(f"   {label}: first window done ({time.time() - ts:.0f} s)")
        if (i + 1) % 32 == 0:
            log(f"   {label}: {i + 1}/{len(block.windows)} windows ({time.time() - ts:.0f} s)")
    del p_all
    torch.cuda.empty_cache()
    return ntok

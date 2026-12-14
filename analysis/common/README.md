# Shared code

How the products are computed: [How it works](../README.md#how-it-works). Paths are relative to `analysis/`, where every command runs (`source env.sh` goes there).

| file | role |
|---|---|
| `common/gpt_model.py` | model definition from the pinned `train_gpt2.py`; attention rewritten explicitly (needed for forward-mode autodiff), `forward(..., return_logits=True)` |
| `common/load.py` | loads a `.safetensors` checkpoint (strict key match); Adam's lm_head state from a full checkpoint and its next update |
| `common/prox_hvp.py` | G·v for one window, average over windows, cached-hidden-state version for lm_head, cached-input version for parameters of the last block; loss and gradient of lm_head from the cached hidden states |
| `common/power_method.py` | power iteration with convergence history and warm start; sign ascent and brute-force maximum over sign vectors (for L∞); Lanczos for the top eigenvalue with the Kuczyński–Woźniakowski bound; for L_op: polar ascent, Kronecker closed form and maximiser, nearest Kronecker product, whitened operators, maximum-weight matching for eigenbasis-diagonal models, exact 2 × 2 L_op |

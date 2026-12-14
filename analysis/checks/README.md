# Checks

Paths are relative to `analysis/`, where every command runs (`source env.sh` goes there).

| file | role |
|---|---|
| `checks/linearize.py` | linearized model and its checks (exactness, adjoint test, finite differences) |
| `checks/val_check.py` | sanity check: validation loss of a checkpoint |
| `checks/check_lmhead.py` | the cached lm_head product against the full model, and its symmetry (`python -m checks.check_lmhead`, writes `checks/results/`) |

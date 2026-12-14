# Superseded: μ by iterative eigensolvers

Kept because their false convergence is part of the evidence in [`gd_l2/mu/README.md`](../README.md). Paths are relative to `analysis/`, where every command runs (`source env.sh` goes there).

| file | role |
|---|---|
| `gd_l2/mu/superseded/mu_block.py` | μ (smallest, or smallest nonzero, eigenvalue of G) of one block by an iterative eigensolver; superseded by `mu_structure.py`, kept because its false convergence is part of the evidence (`gd_l2/mu/README.md`) |
| `gd_l2/mu/superseded/mu_float64.py` | μ of `lm_head` in float64, with a residual bound and a full-rank check; superseded by `mu_structure.py`. Its run was stopped after 230 products (`gd_l2/mu/superseded/logs/mu_float64_1530.txt`); only its float32-vs-float64 product check is used |
| `gd_l2/mu/superseded/plot_mu_power.py` | the trajectory of `mu_block.py --solver power` (`mu_power_nonconvergence.png`): the shifted power iteration does not reach μ |
| `gd_l2/mu/superseded/results/mu_block/` | `mu_block.py`'s run |
| `gd_l2/mu/superseded/logs/` | raw logs of the runs |

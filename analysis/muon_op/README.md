# L_op: the geometry of Muon

Paths are relative to `analysis/`, where every command runs (`source env.sh` goes there).

Muon's step without momentum is −η s polar(g) (s = max(1, m/n)^½), so its norm is the operator norm ‖D‖_op =
σ_max(D) (ℓ2 → ℓ2), and its smoothness constant is L_op = max ⟨D, GD⟩ over ‖D‖_op ≤ 1 (in Muon's RMS units,
s² L_op). The ball is not an ellipsoid, so L_op is not an eigenvalue: λ_max ≤ L_op ≤ min(m, n) λ_max, and we
bracket it. Same G and windows as for λ_max (validation, 128 windows × 4,096 tokens), float32 products.

## Folder organisation

Everything that produced a number of the report is in the top level of `muon_op/`; everything we computed while trying
to tighten the bounds, but did not use in the report, is in `experimental/`, with its own results and logs.

```
muon_op/
├── run_opnorm.sh          launcher: one phase for the matrices of a block (MODE, LAYER, PARAMS)
├── run_lmhead.sh          launcher: the unembedding at steps 918 and 1530
├── context.py             shared: arguments, logging and checks, result files, Block (checkpoint, windows, G·v)
├── losses.py              shared: loss and gradient, central-difference check, passes with sampled targets
├── directions.py          shared: directions with known exact <D, G D> (probes of a model, floors on rho_M)
├── polar_ascent.py        Phase 1: lower bounds by polar ascent                         -> full.json
├── kfac.py                Phase 2: K-FAC factors B ⊗ A and their fit to the exact G      -> kfac.json
├── damping.py             the damping of the Kronecker model (floors, Lanczos scout)
├── certificate.py         Phase 3: upper bounds from the damped K-FAC model              -> cert.json
├── lmhead_bound.py        the unembedding's bound G ⪯ I ⊗ A_c and its certificate operators
├── lmhead.py              L_op of the unembedding and the GD / sign / Muon comparison    -> lmhead.json
├── results/opnorm/        results of the report (one folder per matrix, and per step for the unembedding)
├── logs/                  logs of the report's runs
└── experimental/          NOT USED IN THE REPORT: attempts to tighten the upper bounds
    ├── nkp_refit.py           nearest-Kronecker refit of the factors                     -> nkp.json
    ├── cert_auto.py           certificate with K-FAC's or the refit's factors            -> cert_auto.json
    ├── diag_basis.py          models diagonal in a Kronecker eigenbasis (L_op by matching)
    ├── diag_basis_cert.py     the certificate with those models                          -> cert2.json
    ├── lmhead_diag_models.py  other models for the unembedding's certificate             -> lmhead_diag_models.json
    ├── results/opnorm/        their results, same folder names as results/opnorm/
    └── logs/                  their logs
```

The algorithms themselves (power method, Lanczos and the Kuczyński–Woźniakowski bound, polar ascent, the Kronecker
closed form and whitened operator) are in `common/power_method.py`, tested in `tests/test_numerics.py`; the products
G·v are in `common/prox_hvp.py`.

## What each script does

Each phase is one script, run as `python -m muon_op.<script>` from `analysis/` (or through `run_opnorm.sh` with
`MODE=<phase>`). Each writes one JSON file per matrix, saves it after every piece of work, so that a rerun skips what
is done, and ends with `ALL CHECKS PASSED` or the list of failed checks.

| script | reads | computes | writes |
|---|---|---|---|
| `polar_ascent.py` (`MODE=full`) | checkpoint, validation windows | power method for λ_max (and its eigenvector), the gradient g (checked by central differences), polar ascent Q ← polar(GQ) from the top eigenvector, polar(g) and 2 random starts; the best one-step decreases of GD and Muon | `full.json`; `top_eigvec.npy`, `grad.npy`, `best_Q.npy` |
| `kfac.py` (`MODE=kfac`) | `full.json` | K-FAC factors A = mean xxᵀ, B = mean δδᵀ (targets sampled from the model) of all matrices in one pass; the model's λ_max, top eigenvector and L_op against the exact ones; polar ascent from the model's maximiser U_B V_Aᵀ | `kfac.json`; `A.npy`, `B.npy` |
| `certificate.py` (`MODE=cert`) | `full.json`, `kfac.json`, factors | per damping d the model M = B_d ⊗ A_d, a 10-step Lanczos scout of ρ_M L_op(M) (`damping.py`), then 60 Lanczos steps at the best d from a fresh random start: L_op ≤ ρ_M L_op(M) with probability ≥ 0.999 | `cert.json` |
| `lmhead.py` (`run_lmhead.sh`) | checkpoint, λ_max sweep of `gd_l2/L`, L∞ bracket of `sign_linf` | product checks, power method, gradient, polar ascent (4 starts), tr(A_c) and 60 Lanczos steps on I ⊗ A_c; the guaranteed and best one-step decreases of GD, sign descent and Muon | `lmhead.json` |
| `context.py`, `losses.py`, `directions.py`, `damping.py`, `lmhead_bound.py` | — | the shared pieces used by the scripts above (see the table of the folder) | — |

## How to reproduce the report's numbers

Set up the environment as in `analysis/README.md` (`source env.sh`: venv, weights `$W8`, validation shard `$VAL10`),
then from `analysis/`, one after the other (times on the V100 of the report):

```bash
MODE=full bash muon_op/run_opnorm.sh       # Phase 1, layer 11: ~4.8 h
MODE=kfac bash muon_op/run_opnorm.sh       # Phase 2: ~42 min
MODE=nkp  bash muon_op/run_opnorm.sh       # experimental refit: its directions were probes of Phase 3
MODE=cert PARAMS="attn.c_q.weight attn.c_k.weight mlp.c_fc.weight mlp.c_proj.weight" bash muon_op/run_opnorm.sh
MODE=cert bash muon_op/run_opnorm.sh       # Phase 3: ~4.0 h, then ~2.7 h for c_v and attention c_proj
MODE=full LAYER=5 bash muon_op/run_opnorm.sh   # layer 5: ~27 h, then kfac ~4.5 h and cert ~31 h
bash muon_op/run_lmhead.sh                 # the unembedding at steps 918 and 1530: ~3.6 h and ~1.9 h
```

The random starts and Lanczos seeds depend on a matrix's position in `PARAMS`, so these launch lines (also in the
header of `run_opnorm.sh`, with the log names) reproduce the committed numbers. `MODE=nkp` is experimental but ran
before `cert` in layer 11: its two exact directions per matrix are among the probes that decide which dampings are
scouted (`directions.py`); its outputs go to `experimental/results/`. The experimental certificates are
`MODE=cert_auto` and then `MODE=cert2`, and `EXPERIMENTAL=1 bash muon_op/run_lmhead.sh`.

## The pipeline of the report (layers 11 and 5, step 1530)

- **Lower bounds** (Phase 1, `polar_ascent.py`): polar power iteration Q ← polar(GQ), the operator-norm analogue of
  sign ascent (⟨Q, GQ⟩ never decreases), from the top eigenvector, polar(g) and 2 random starts, until the duality
  gap (‖GQ‖_* − ⟨Q, GQ⟩)/⟨Q, GQ⟩ < 10⁻⁴. Later starts from the models' maximisers (Phase 2 and the experimental
  Phase 3b) never exceed these values; four of six reach them within 0.05%. Phase 1 also computes the gradient and
  the best one-step decreases of GD (along g) and Muon (along polar(g)).
- **Kronecker model** (Phase 2, `kfac.py`): G ≈ B ⊗ A. For PSD B, A the maximum of tr(B D A Dᵀ) over ‖D‖_op ≤ 1
  is Σ λ_i(B) λ_i(A) (both sorted), at D = U_B V_Aᵀ. K-FAC takes A = mean xxᵀ of the input and B = mean δδᵀ of the
  output gradients with targets sampled from the model (4 per window; unbiased: (1/S) E⟨ĝ, D⟩² = ⟨D, GD⟩), one pass
  of ≈ 2 min. K-FAC misses c_k and c_v, whose gradients couple tokens through attention (λ_max 4.07× and 0.06× the
  exact one); for the other four it is within 7%.
- **Upper bounds** (Phase 3, `damping.py`, `certificate.py`): G ⪯ ρ_M M for M = B_d ⊗ A_d (B_d = B + d λ_max(B) I,
  A_d likewise), so L_op ≤ ρ_M L_op(M) = ρ_M Σ λ_i(B_d) λ_i(A_d). ρ_M = λ_max(M^-½ G M^-½) ≤ θ/(1 − ε) from 60
  Lanczos steps at a random start (Kuczyński–Woźniakowski, ε ≈ 1.4–1.5%, probability ≥ 99.9%); the damping d comes
  from a 10-step Lanczos scout, since it trades ρ_M against L_op(M).
- **Layer 5** (`LAYER=5`) runs Phases 1–3 on the same windows. There no matrix is local (every output still passes
  through six attention layers), and K-FAC loses the fit for all but c_q: |cos| between the top eigenvectors
  0.015–0.065 for attention c_proj, c_fc and mlp.c_proj (≥ 0.93 in layer 11).

| matrix | L11: L_op ≥ | L11: L_op ≤ | L11: up/low (d, ρ_M) | L5: L_op ≥ | L5: L_op ≤ | L5: up/low (d, ρ_M) | Muon/GD guaranteed L11 / L5 | Muon/GD best step L11 |
|---|---|---|---|---|---|---|---|---|
| `attn.c_q` | 0.1038 | 0.2434 | 2.34 (0.03, 1.36) | 0.02910 | 0.09609 | 3.30 (0.03, 3.68) | 7.4–17.3 / 11.4–37.8 | 20.2 |
| `attn.c_k` | 0.04313 | 0.5314 | 12.32 (0.03, 2.77) | 0.02616 | 0.2559 | 9.79 (0.1, 1.28) | 2.1–25.6 / 2.0–19.8 | 29.9 |
| `attn.c_v` | 2.285 × 10⁻³ | 0.01224 | 5.36 (0.003, 65.9) | 0.1559 | 1.422 | 9.12 (0.01, 106.8) | 1.3–7.2 / 1.5–13.6 | 8.3 |
| `attn.c_proj` | 0.01955 | 0.07504 | 3.84 (0.03, 1.56) | 0.1330 | 0.9693 | 7.29 (0.003, 24.3) | 14.4–55.1 / 2.5–18.0 | 59.7 |
| `mlp.c_fc` | 0.7692 | 1.854 | 2.41 (0.03, 1.51) | 0.2509 | 1.665 | 6.63 (0.01, 22.5) | 8.1–19.4 / 2.0–13.6 | 27.1 |
| `mlp.c_proj` | 0.7523 | 4.325 | 5.75 (0.01, 8.22) | 0.1361 | 0.6812 | 5.00 (0.1, 16.7) | 9.8–56.2 / 3.3–16.6 | 57.9 |

- **What it guarantees**: with the best step size, one step lowers the quadratic by at least ‖g‖_*²/(2 L_op) for
  Muon (‖·‖_* the nuclear norm, dual of ‖·‖_op) and ‖g‖_F²/(2 λ_max) for GD. Their ratio is
  (‖g‖_*²/‖g‖_F²)(λ_max/L_op): the gradient's nuclear-to-Frobenius ratio (9.2 for c_v to 151 for mlp.c_proj)
  outweighs L_op/λ_max, so Muon's guarantee is larger for every matrix; the range comes from the bracket on L_op.
  "Best step" is the actual ratio of the best one-step decreases on the quadratic (Muon along polar(g), GD along g).
- **Checks** (stored in every result file; every run ends with `ALL CHECKS PASSED` or the list of failures): polar
  ascent never decreases; the sampled-target estimates of ⟨D, GD⟩ agree with the exact products; the whitened
  operator at the best Q equals exact/model there; the bound on ρ_M is above exact/model at every known direction;
  every upper bound is above the lower bound; the gradient agrees with central differences (the smallest error over
  the steps h₀, h₀/4, h₀/16 is below 1%).

## Muon on the unembedding (a counterfactual; `lmhead.py`)

This run trains lm_head (50,304 × 768) with Adam, not Muon. `run_lmhead.sh` asks what Muon's geometry would give
there, on the same block, checkpoint, windows and gradient as GD and sign descent (Adam without averaging), at step
918 (where sign descent was compared with GD) and 1530.

- **Lower bound on L_op**: polar ascent from the top eigenvector, polar(g) and 2 random starts.
- **Rigorous upper bound** (`lmhead_bound.py`, no eigensolver): per token uᵀH_t u ≤ min(max_k p_tk, ½)‖u‖²
  (H_t ⪯ diag(p_t), and Popoviciu's inequality bounds the variance of a unit vector by ½), and the soft cap's slope
  is at most 1, so G ⪯ I ⊗ A_c with A_c = mean c_t h_t h_tᵀ and **L_op ≤ tr(A_c)**: one pass over the tokens.
- **Probabilistic upper bound**: the Lanczos certificate of Phase 3 on M = I ⊗ A_c (ρ_M ≤ 1), Kuczyński–Woźniakowski,
  probability ≥ 99.9%.
- **Comparison**: the guaranteed one-step decrease ‖g‖²/(2L) in each geometry's dual norm (GD: Frobenius, λ_max;
  sign: ℓ1, L∞ from `sign_linf`; Muon: nuclear, L_op) over the brackets, and the best one-step decrease along g,
  sign(g) and polar(g). The script prints whether Muon's guarantee is below or above sign descent's over both
  brackets, or that they overlap.
- **Checks**: product symmetry and ⟨X, GX⟩ against `prox_hvp.lmhead_quadratic_forms`, λ_max against the `gd_l2/L`
  sweep, the gradient against central differences, the whitened operator at the best Q.
- What it does and does not show: one step on the quadratic model at one checkpoint. A lower guarantee for Muon here
  is evidence about the geometry, consistent with Muon's authors keeping Adam for the embedding and the output
  layer; it is not a training comparison.

| step | λ_max | L_op lower | L_op upper (99.9%) | tr(A_c) (rigorous) | ρ_M | L_op/λ_max | Muon/GD, guaranteed | Muon/GD, best step | sign/GD, best step |
|---|---|---|---|---|---|---|---|---|---|
| 918 | 11.706 | 14.745 | 72.77 | 229.8 | ≤ 0.3167 | 1.26–6.22 | 1.26–6.23 | 5.61 | 86.5 |
| 1530 | 10.156 | 13.044 | 65.26 | 238.2 | ≤ 0.2740 | 1.28–6.43 | 6.9–34.6 | 32.3 | 491 |

Muon's guaranteed decrease is below sign descent's over both brackets at both steps, also with the rigorous upper
bounds (Muon/sign ≤ 0.28 at 918 and ≤ 0.17 at 1530), and its best step is 0.065–0.066 of sign descent's. Runtime on
the V100: 3.6 h at step 918, 1.9 h at step 1530 (including the experimental scout below).

## Experimental (not used in the report)

Attempts to tighten the upper bounds of layer 11 and of the unembedding. They help partly, but the report keeps the
simpler K-FAC certificate. The code, results and logs stay in `experimental/` so that every result file in the
repository can be reproduced. The experimental scripts read the report's results (`results/opnorm/`) and write only to
`experimental/results/opnorm/` (option `--exp_out`).

- **Nearest Kronecker refit** (Phase 2b, `experimental/nkp_refit.py`): B, A as the nearest Kronecker product of the
  exact G in Frobenius norm, by power iteration with one sampled pass per iteration (2–4 iterations). It brings the
  λ_max of c_k and c_v from 4.07× and 0.06× of the exact one to 1.17× and 1.71×. Its two new exact directions per
  matrix were among the probes of the report's Phase 3 runs (`directions.py`), which is why the launch lines of
  `run_opnorm.sh` run it before `cert` in layer 11.
- **Choice of factors** (`experimental/cert_auto.py`): the certificate with the refit where its floor is smaller. It
  chose the refit for c_q, c_k, c_fc and mlp.c_proj; the bound was smaller only for c_k and c_fc (by 5% and 3%).
- **Eigenbasis-diagonal models** (Phase 3b, `experimental/diag_basis.py`, `experimental/diag_basis_cert.py`):
  M = Σ W_ij vec(u_i v_jᵀ) vec(u_i v_jᵀ)ᵀ in the eigenbasis of the chosen factors. Their L_op is exactly the
  maximum-weight matching of W (the squared entries of UᵀDV have row and column sums ≤ 1; attained at U P Vᵀ).
  W = E^t K_d^(1−t): K_d the damped Kronecker weights (t = 0) and E_ij the curvature of G along u_i v_jᵀ from one
  sampled pass. A scout over (t, d) picks t = 0.25 and 3× Phase 3's damping for the five matrices it improves:

  | matrix | L_op ≥ | L_op ≤ (Phase 3b) | upper / lower: cert_auto → Phase 3b | Muon/GD guaranteed |
  |---|---|---|---|---|
  | `attn.c_q` | 0.1038 | 0.1801 | 2.38 → 1.73 | 10.0–17.3 |
  | `attn.c_k` | 0.04313 | 0.5033 | 11.67 (unchanged) | 2.2–25.6 |
  | `attn.c_v` | 2.285 × 10⁻³ | 9.922 × 10⁻³ | 5.36 → 4.34 | 1.7–7.2 |
  | `attn.c_proj` | 0.01955 | 0.05669 | 3.84 → 2.90 | 19.0–55.1 |
  | `mlp.c_fc` | 0.7692 | 1.306 | 2.34 → 1.70 | 11.4–19.4 |
  | `mlp.c_proj` | 0.7523 | 3.215 | 6.25 → 4.27 | 13.1–56.2 |

  What remains: for c_q, attention c_proj and c_fc, ρ_M ≈ 1.1 and the gap is L_op(M) itself; for c_v and mlp.c_proj,
  ρ_M = 32 and 3.4, a model of the wrong shape. For c_k, mixing in E makes ρ_M much worse (≈ 2,500 at t = 0.5), so
  its curvature lies in couplings between basis directions that a diagonal model cannot hold.
- **Unembedding** (`experimental/lmhead_diag_models.py`): the models (diag(b) + d) ⊗ (A + d), b_k = mean p_tk
  (1 − T_tk²)², scored worse than I ⊗ A_c at every damping of the scout at both steps. Our run computed this scout
  inside the unembedding's run, so its values are the `scout` field of the committed `lmhead.json`; the script now
  writes them to `experimental/results/opnorm/stepNNNNNN_lm-head/lmhead_diag_models.json`.

## Results and logs

**Report** (`results/opnorm/`, logs in `logs/`):

| folder | file | written by | log |
|---|---|---|---|
| `step001530_L11_<matrix>/` | `full.json` | `polar_ascent.py` | `opnorm_full_1530.txt` |
| | `kfac.json` | `kfac.py` | `opnorm_kfac_1530.txt` |
| | `cert.json` | `certificate.py` | `opnorm_cert_1530.txt` (c_q, c_k, c_fc, mlp.c_proj), `opnorm_cert_c-v_c-proj_1530.txt` (c_v, attention c_proj) |
| `step001530_L5_<matrix>/` | `full.json`, `kfac.json`, `cert.json` | the same, `LAYER=5` | `opnorm_{full,kfac,cert}_L5_1530.txt` |
| `step00{0918,1530}_lm-head/` | `lmhead.json` | `lmhead.py` | `opnorm_lmhead.txt` |

**Experimental** (`experimental/results/opnorm/step001530_L11_<matrix>/`, logs in `experimental/logs/`):
`nkp.json` (`nkp_refit.py`, `opnorm_nkp_1530.txt`), `cert_auto.json` (`cert_auto.py`, `opnorm_cert_auto_1530.txt`),
`cert2.json` (`diag_basis_cert.py`, `opnorm_cert2_1530.txt`).

The certificates of c_v and attention c_proj in the report come from the `cert_auto` run, which chose K-FAC's
factors for these two: the same computation and seeds as `certificate.py`. Their log is therefore the `cert_auto` log,
kept in both folders (`logs/opnorm_cert_c-v_c-proj_1530.txt` is a copy of
`experimental/logs/opnorm_cert_auto_1530.txt`), and their `cert.json` equals their `cert_auto.json`.

The `.npy` arrays (top eigenvectors, gradients, maximisers, factors) and `factors.npz` are not in the repository
(`.gitignore`); the phases recompute them. The logs were written by an earlier version of the code, a single
`opnorm_bounds.py` with one `--mode` per phase (`--mode cert` for Phase 3 with K-FAC's factors was then saved as
`cert_kfac.json`, and the factor choice of `cert_auto.py` as `cert.json`; the logs print ρ_M as `c`). That script was
split into the files above with the same computations and seeds. We checked the split in two ways: on a small CPU
model every result file of the old and the new code is identical, and on the V100 the new `certificate.py` reproduced
the report's certificate of `attn.c_q` digit for digit (damping 0.03, ρ_M ≤ 1.3612, L_op ≤ 0.24336).

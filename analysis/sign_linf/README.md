# L∞ and μ∞: the geometry of sign descent

Paths are relative to `analysis/`, where every command runs (`source env.sh` goes there).

L∞ = max of xᵀGx over x ∈ [−1, 1]ⁿ is the smoothness constant of sign descent (steepest descent in ℓ∞),
as λ_max is for gradient descent.

## ℓ∞ geometry of the six layer-11 matrices at step 1530 (`sign_linf/results/linf_block/step001530_L11_*`)

The six matrices of the Muon section (`muon_op/README.md`), with the same G (128 windows × 4,096 validation tokens,
cached inputs of the last block, float32) and the same gradient, so each matrix has the smoothness constant of all
three geometries. `sign_linf/linf_block.py` with its defaults (10 restarts, diagonal and Kronecker certificates, 80
Lanczos steps), one L40S of SCITAS Kuma per matrix (`run_linf_block.sbatch`). Per matrix: `linf_block.json`,
`linf_block_small.json`; logs `sign_linf/logs/linf_block_<job>.txt` (c_q 5337483, c_k 5342458, c_v 5342459,
c_proj 5342460, mlp.c_fc 5342461, mlp.c_proj 5342462). λ_max, L_op and Muon/GD are from `muon_op/README.md`.

| matrix | n | λ_max | L_op (Muon) | L∞ ≥ | L∞ ≤ | upper / lower | φ | sign/GD guaranteed | Muon/GD guaranteed |
|---|---|---|---|---|---|---|---|---|---|
| `attn.c_q` | 589,824 | 0.08310 | [0.1038, 0.2434] | 245.9 | 3,188 | 12.96 | 0.0408 | 0.62–8.14 | 7.4–17.3 |
| `attn.c_k` | 589,824 | 0.02173 | [0.04313, 0.5314] | 162.8 | 1,391 | 8.54 | 0.0993 | 0.91–7.82 | 2.1–25.6 |
| `attn.c_v` | 589,824 | 1.788 × 10⁻³ | [2.285, 12.24] × 10⁻³ | 13.44 | 281.7 | 20.95 | 0.0272 | 0.10–2.14 | 1.3–7.2 |
| `attn.c_proj` | 589,824 | 0.01251 | [0.01955, 0.07504] | 3,485 | 5,397 | 1.55 | 0.505 | 0.69–1.07 | 14.4–55.1 |
| `mlp.c_fc` | 2,359,296 | 0.4955 | [0.7692, 1.854] | 2,929 | 34,130 | 11.65 | 0.0336 | 1.14–13.40 | 8.1–19.4 |
| `mlp.c_proj` | 2,359,296 | 0.2799 | [0.7523, 4.325] | 36,380 | 108,100 | 2.97 | 0.208 | 1.27–3.79 | 9.8–56.2 |

The L∞ bounds and sign/GD are rounded outward; λ_max, L_op and Muon/GD are as `muon_op/README.md` gives them
(rounded to nearest), from the report's K-FAC certificate. The upper bounds on L∞ hold with probability ≥ 99.8%
each, those on L_op with probability ≥ 99.9%.

- **What it guarantees**: with the best step size, one step lowers the quadratic by at least ‖g‖₁²/(2 L∞) for sign
  descent and ‖g‖₂²/(2 λ_max) for GD; their ratio is φ·n·λ_max/L∞ with φ = ‖g‖₁²/(n ‖g‖₂²) ≤ 1 (1 for a
  gradient whose entries have equal magnitudes), and its range comes from the bracket on L∞. Given the upper
  bounds, sign descent's guarantee is larger than GD's only for the two MLP matrices (≥ 1.14× and ≥ 1.27×); for the
  four attention matrices the range includes values below 1 (attention c_proj: 0.69–1.07×). Muon's guarantee is
  larger than sign descent's for attention c_proj and mlp.c_proj (the ranges do not overlap); for c_q, c_k, c_v and
  mlp.c_fc the ranges overlap. For lm_head at the same step, sign descent's guarantee is at least 208× GD's (with
  its rigorous L∞ ≤ 29,480 and the gradient of `muon_op/results/opnorm/step001530_lm-head/lmhead.json`): the large
  ℓ∞ gain is specific to the unembedding.
- **Why**: L∞/(n λ_max) is at least 0.25% (mlp.c_fc) to 47% (attention c_proj), against at most 0.0069% for
  lm_head at the same step. For attention c_proj, x*ᵀGx*/‖x*‖₂² = 0.47 λ_max: a sign vector, whose entries all
  have the same magnitude, reaches 47% of the top curvature, so n·λ_max/L∞, the most by which the ℓ∞ geometry can
  raise the guarantee, is at most 2.12 (at least 14,590 for lm_head). Its gradient is also the flattest
  (φ = 0.505); for the others φ = 0.027–0.21.
- **Lower bounds**: the best of the 10 restarts (cap 100 steps) and of the roundings of the two certificates (cap
  60). The restarts reached fixed points, except 4 of attention c_v's, which stopped at the cap (in float32 the
  value can fall by rounding within a step: mlp.c_fc's log warns of it 5 times in 4 restarts, c_q's 3 times).
  c_v's best value is the rounding of the Kronecker certificate (13.44, restarts 10.53–12.63) and mlp.c_fc's that
  of the diagonal one (2,929.04, restarts 2,905.4–2,929.0). All 10 restarts of mlp.c_proj end at 36,380.97–36,380.98; 8 of attention
  c_proj's at 3,479.9–3,485.5 and 2 at 3,222.9.
- **Upper bounds**: the diagonal certificate is the better one for c_q, c_k, mlp.c_fc and mlp.c_proj, the
  Kronecker one for c_v and attention c_proj; they differ by less than 3%, except for c_k (Kronecker 2.82×
  higher) and c_v (diagonal 1.22× higher).
- **Gradient**: `linf_block.py` computes the gradient of the same mean loss (inside the sampled pass, whose time
  includes it); it matches `muon_op`'s (loss within 10⁻⁸ relative, ‖g‖₂ within 10⁻⁴ relative of its ‖g‖_F). c_q's
  run predates this: its gradient is from a short run whose bracket is not a result
  (`step001530_L11_attn-c-q/gradient_check.json`, log `linf_gradcheck_5342487.txt`; the json it wrote, renamed):
  `python -m sign_linf.linf_block --ckpt $W8/model_step001530.safetensors --step 1530 --shard $VAL10 --mode full
  --samples 1 --restarts 1 --iters 1 --round_iters 1 --lanczos 30 --certs diagonal --out <dir>`.
- **Checks** (`--mode small` before each run, as for c_q below): every certificate at or above the brute-force
  maximum on its 20-coordinate block, the hooks' gradient within 5 × 10⁻⁷ of autograd's, the sampled diagonal over
  the block 0.97–1.22 times the exact one.
- **Cost**: 501 (c_q) to 1,039 (c_v) products, 2.9 h (mlp.c_proj) to 5.2 h (c_v) per matrix, 17.5–21.7 s per
  product (run time over products) on an NVIDIA L40S (PyTorch 2.9.1, CUDA 12.8).

## ℓ∞ geometry of layer-11 attention c_q at step 1530 (`sign_linf/results/linf_block/step001530_L11_attn-c-q`)

One of the six layer-11 matrices of the Muon section (`muon_op/README.md`), so that one matrix has the smoothness
constant of all three geometries: λ_max = 0.08310 (GD), L_op ∈ [0.1038, 0.2434] (Muon), and L∞ below. Same G as
there: 128 windows × 4,096 validation tokens, cached inputs of the last block, float32. n = 768 × 768 = 589,824.
`sign_linf/linf_block.py` (`run_linf_block.sbatch`, one L40S of SCITAS Kuma); results `linf_block.json`,
`linf_block_small.json`; log `sign_linf/logs/linf_block_5337483.txt` (both modes).

- **L∞ ∈ [245.9, 3,188]**, a bracket of a factor 12.96, the upper bound with probability ≥ 99.8%; L∞/λ_max is
  between 2,959 and 38,361, against n = 589,824 (n·λ_max = 4.90 × 10⁴). Even the lower bound is 0.50% of the
  trivial n·λ_max (the upper bound 6.5%), against at most 0.0069% for lm_head at the same step (its probabilistic
  bound 26,892): relative to its trivial bound, the ℓ∞ geometry of c_q is far less favourable than that of lm_head.
  n·λ_max/L∞ is the most by which sign descent's one-step guarantee can exceed GD's (reached by a gradient whose
  entries have equal magnitudes): at most 200× for c_q, at least 14,590× for lm_head.
  - Lower bound: the best of 10 restarts of sign ascent from random sign vectors (cap 100 steps). All reached a
    fixed point after 20 to 31 steps, at 221.4 to 245.9 (mean 236.1, standard deviation 8.1). Sign ascent from the
    roundings of both certificates (cap 60 steps) reached the same fixed point, 232.7, after 33 steps.
  - Upper bound: lm_head's structural certificate rests on its per-token softmax and has no analogue here, so the
    certificates come from one pass with targets sampled from the model (16 per window): d = the sampled estimate
    of diag(G) (Σd = 1.341, ≈ tr G) and d = d_B ⊗ d_A, the diagonal certificate of the K-FAC model B ⊗ A
    (Σd = 2,044). Any d > 0 gives a valid bound, so the sampling noise only loosens it. 80 Lanczos steps on
    D^-½ G D^-½ give θ = 2,357.98 and 1.55388 (unchanged in their sixth digit from step 20 on), and with
    ε = 0.0078, L∞ ≤ 3,187.96 (diagonal) and 3,201.53 (kron), within 0.43% of each other: the two choices of d
    leave the same gap, which the best d (the SDP dual, within π/2 of L∞) could narrow.
  - For reference: the sampled tr G = 1.341 (the mean of xᵀGx over random sign vectors), 183× below x*.
- **Checks** (`--mode small`, 4 windows × 1,024 tokens, on the 20-coordinate block of the 2 rows and 10 columns
  with the largest sampled diagonal sums, from 20 float64 products): the exact maximum is 0.054335 and sign ascent reaches it;
  the certificates give 0.2171 (diagonal), 0.2159 (kron) and 0.054335 (|Gx*|); the sampled diagonal over the block
  is 1.117 times the exact one (the block is chosen by the sampled values, which favours an overestimate); the hooks' gradient matches autograd's to 3.8 × 10⁻⁷; and diag(d_A) ⪰ A,
  diag(d_B) ⪰ B hold to rounding. `tests/test_numerics.py` checks the sampled estimator and the Kronecker
  certificate on small models with known answers.
- **Cost**: 501 products for the restarts, the certificates and their roundings, ≈ 21 s each on an NVIDIA L40S
  (PyTorch 2.9.1, CUDA 12.8): 3.0 h in all, peak GPU memory 6.9 GiB.

## ℓ∞ geometry of lm_head at step 1530 (`sign_linf/results/linf_bounds/step001530`)

The same procedure as at step 918 (next section), on the same 128 windows × 4,096 validation tokens; λ_max = 10.16.
Results: `sign_linf/results/linf/full_lm_head_20261211-175028.json` (sign ascent) and
`sign_linf/results/linf_bounds/step001530/` (`linf_bounds.json`, `linf_bounds_small.json`, `muinf_rows.json`);
logs: `sign_linf/logs/linf_full_1530.txt`, `linf_bounds_1530.txt`, `linf_bounds_small_1530.txt`,
`muinf_rows_1530.txt`. The cached-product check is `checks/results/lmhead_step001530_set0.json`
(log `checks/logs/check_lmhead_1530.txt`).

- **L∞ ∈ [6,328, 29,480]**, a bracket of a factor 4.7 (4.25 with the probabilistic upper bound 26,892), so
  L∞/λ_max is between 623 and 2,903, against n = 3.9 × 10⁷ (n·λ_max = 3.93 × 10⁸).
  - Lower bound: the best of 10 restarts of sign ascent from random sign vectors (`linf_smooth.py --mode full`,
    cap 100 steps). All reached a fixed point after 46 to 65 steps, at 5,843 to 6,328 (mean 6,177, standard
    deviation 140); each restart ends at a different local maximum. Sign ascent from the roundings of the three
    certificates (cap 60 steps) reached 5,580 and 6,015 (fixed points) and 5,482 (at the cap).
  - Rigorous upper bound Σc = 29,479.1 (quoted as 29,480) from the structural certificate, with no eigensolver; ‖h_t‖₁/‖h_t‖₂ has
    median 7.92 per token, against 22.1 for a Gaussian vector in 768 dimensions.
  - Probabilistic upper bound: 80 Lanczos steps on C^-½ G C^-½ give θ = 0.90281 (unchanged in its seventh digit
    from step 40 on), and the Kuczyński–Woźniakowski bound with ε = 0.0103 gives L∞ ≤ 29,479.5 × 0.90281/(1 − 0.0103)
    = 26,892 with probability ≥ 99.9% (29,479.5 is Σc after the floor of 10⁻³ of the mean). The certificates
    c = diag(G) and c = |Gx*| (Ritz values 760.7 and 164.9) give only 2.99 × 10⁵ and 1.06 × 10⁶.
  - For reference: tr G = 388.1 (the mean of xᵀGx over random sign vectors) and x = sign(g) gives 2,361, 2.7 times
    below x*.
- **What the upper bound says about G**: for the top unit eigenvector v₁, ‖v₁‖₁² ≤ L∞/λ_max ≤ 2,903, so the
  sharpest direction occupies at most about 2,900 of the 3.9 × 10⁷ coordinates in this sense. Restricted to the 44
  rows of tokens that are a target at least 1,000 times (0.09% of the rows), x* still gives 1,941, 31% of the full
  value.
- **μ∞ and κ∞** (`muinf_rows.py`): the flattest row block is again row 36130, μ∞ ≤ 8.390 × 10⁻¹⁴, so
  κ∞ ≥ 7.54 × 10¹⁶, against κ₂ ≥ 3.92 × 10¹⁴.
- **Against step 918**: the upper bounds are within 2% of each other and the lower bound is 27% higher at step
  1530, with every restart above every restart at step 918; the brackets overlap almost entirely, so these runs do
  not show whether L∞ changed, while λ_max fell by 13%.
- **Checks**: the cached lm_head product equals the full model's exactly at step 1530, with symmetry error
  1.0 × 10⁻⁶ (`checks/check_lmhead.py`, 2 windows × 1,024 tokens). On the 20-coordinate block of `--mode small`
  (2 rows × 10 hidden dimensions, built from the hidden states in float64) the exact maximum is 27.285: sign ascent
  reaches it from 4 of 10 random starts and stops at 19.94 from the others, and the three certificates give 28.48,
  99.03 and 27.285.
- **Cost**: 544 products for sign ascent and 417 for the certificates and roundings, ≈ 36 s each on an RTX 5070 Ti
  laptop GPU (PyTorch 2.9.1, CUDA 12.8): ≈ 9.6 h.

## ℓ∞ geometry of lm_head at step 918 (`sign_linf/results/linf_bounds/step000918`)

- **L∞ smoothness** (`sign_linf/results/linf`): max of xᵀGx over sign vectors x ∈ {±1}ⁿ is at least 4,963 (best of
  10 restarts of sign power iteration, `linf_smooth.py --mode full`). The trivial upper bound n·λ_max is 4.53 × 10⁸;
  the bounds below bring it down to 2.694 × 10⁴.
- **L∞ ∈ [4,963, 2.694 × 10⁴]** (`linf_bounds.py`, `linf_bounds.json`), within a factor of 5.5.
  - Rigorous upper bound 2.898 × 10⁴, with no eigensolver: xᵀGx = mean_t Var_p(u_t) ≤ mean_t Σ_k p_tk
    D_tk² (h_t·x_k)², and |h_t·x_k| ≤ ‖h_t‖₁. It is small because the hidden states are heavy-tailed:
    ‖h_t‖₁/‖h_t‖₂ has median 7.38 per token, against 22.1 for a Gaussian vector in 768 dimensions.
  - Written as a diagonal certificate, diag(d) ⪰ G with d_kl = mean_t p_tk D_tk² |h_tl| ‖h_t‖₁. For any
    d > 0, L∞ ≤ (Σ d)·λ_max(diag(d)^-1/2 G diag(d)^-1/2), the dual of the SDP relaxation (whose best d is
    within π/2 of L∞). Here 80 Lanczos steps give 0.9199 (converged after 20), and the
    Kuczyński–Woźniakowski bound for Lanczos from a random start gives λ_max ≤ 0.9199/(1 − 0.0103) =
    0.9295 with probability ≥ 99.9%, so L∞ ≤ 2.694 × 10⁴. That bound is for exact arithmetic; float32
    errors in the products are about 10⁻⁶ relative. The certificates d = diag(G) and d = |Gx*| give
    only 3.4 × 10⁵ and 6.2 × 10⁵.
  - Lower bound: `linf_smooth.py`'s best sign vector x* (4,963.9). Sign ascent from the rounded top Ritz
    vectors of the three certificates reached 4,479 to 4,669 and was still rising at the 60-step cap.
- **What it guarantees for sign descent.** With the best step size, one step of sign descent lowers the
  quadratic by at least ‖g‖₁²/(2L∞), one step of gradient descent by at least ‖g‖₂²/(2λ_max). For the
  step-918 gradient, φ = ‖g‖₁²/(n‖g‖₂²) = 1.43 × 10⁻³, so the guarantee for sign descent is at least 24
  times the guarantee for gradient descent (22 times with the rigorous 2.898 × 10⁴), and at most 131 times
  if L∞ is 4,963.9. The actual best steps differ by 86.5× on the quadratic (92.9× on the loss): sign(g)
  has curvature 2,499, at least 1.98× below L∞, and g has curvature 3.91 per unit length, 2.99× below
  λ_max, so both do better than their guarantees by similar factors.
- **μ∞ and κ∞** (`muinf_rows.py`, `muinf_rows.json`): μ∞ = min of xᵀGx over ‖x‖∞ = 1 is the
  strong-convexity constant in ℓ∞, and κ∞ = L∞/μ∞ governs the linear rate of sign descent as κ₂ governs
  gradient descent. For positive definite G, μ∞ = 1/max_i (G⁻¹)_ii: the minimizer with x_i = 1 for the
  largest (G⁻¹)_ii stays in the cube (Cauchy–Schwarz). On one row block this gives an upper bound on μ∞,
  computed for 85 rows: the flattest by λ_min(G_jj) and, per target count, the 16 rows with the smallest
  s_j = (1/N) Σ_t p_tj(1 − p_tj) D_tj². The flattest is row 36130 (target count 0): μ∞ ≤ 7.05 × 10⁻¹⁴,
  only 3.2× its λ_min of 2.21 × 10⁻¹⁴ (2.6–3.8× over the 85 rows), while L∞ is 424 to 2,301 times λ_max.
  This gives κ∞ ≥ 7.0 × 10¹⁶, 133× the bound κ₂ ≥ 5.2 × 10¹⁴ from the same row (`mu_structure.py` at
  step 918). Both are lower bounds and do not order κ∞ and κ₂: κ∞/κ₂ = (L∞/λ_max)·λ_min max_i (G⁻¹)_ii lies
  between (L∞/λ_max)‖v₁‖∞² and L∞/λ_max ≤ 2,301, with v₁ the flattest eigenvector of G, so κ∞ ≥ κ₂ when
  ‖v₁‖∞ ≥ 0.049. The ℓ∞ geometry clearly helps the step; whether it helps the conditioning depends on how
  localized the flattest eigenvectors of G are. L∞ of the rows kept is bounded below by x*ᵀGx* with x*
  restricted to them:

  | target count ≥ | rows | μ∞ ≤ | L∞ ≥ | κ∞ ≥ | κ₂ ≥ |
  |---|---|---|---|---|---|
  | 0 (all) | 50,304 | 7.05e-14 | 4,963 | 7.0e16 | 5.2e14 |
  | 1 | 32,416 | 2.02e-13 | 4,784 | 2.3e16 | 1.7e14 |
  | 10 | 6,207 | 8.58e-11 | 3,800 | 4.4e13 | 3.8e11 |
  | 100 | 516 | 8.07e-9 | 2,276 | 2.8e11 | 4.3e9 |
  | 1,000 | 44 | 6.18e-8 | 1,261 | 2.0e10 | 6.1e8 |

## Files

| file | role |
|---|---|
| `sign_linf/linf_smooth.py` | L∞ smoothness of one block: max of xᵀGx over sign vectors, by sign power iteration (`--mode small` checks it against brute force) |
| `sign_linf/linf_bounds.py` | two-sided bounds on L∞ of lm_head: structural bound, diagonal certificates with Lanczos, sign ascent from their Ritz vectors (`--mode small` checks them against brute force on a 20-coordinate block) |
| `sign_linf/muinf_rows.py` | upper bounds on μ∞ (min of xᵀGx over ‖x‖∞ = 1) of lm_head from the closed form 1/max_i (G_jj⁻¹)_ii on row blocks, for all rows and for frequent tokens (`--mode small` checks the closed form against enumeration of active sets) |
| `sign_linf/linf_block.py` | two-sided bounds on L∞ of one matrix of the last block (default attention c_q): sign ascent, diagonal certificates from a sampled pass with Lanczos, and the gradient's norms (`--mode small` checks them against brute force on a 20-coordinate block) |
| `sign_linf/run_linf_block.sbatch` | Slurm job for `linf_block.py` on SCITAS Kuma: `--mode small`, then `--mode full` |
| `sign_linf/results/` | `linf`: one `.json` per run of `linf_smooth.py`; `linf_bounds/step000918`, `linf_bounds/step001530`: L∞ and μ∞ of lm_head; `linf_block/step001530_L11_*`: L∞ of the six layer-11 matrices |
| `sign_linf/logs/` | raw logs of the runs |

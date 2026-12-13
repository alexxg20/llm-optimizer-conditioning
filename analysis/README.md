# Optimizer conditioning in nanoGPT: curvature of the local quadratic model

We measure the conditioning of the loss landscape along a single training run of a modded-nanogpt
model, starting with the **smoothness constant of gradient descent**: the largest eigenvalue of the
Gauss–Newton matrix G, i.e. the Hessian of the *prox* loss (cross-entropy of the network linearized at
a checkpoint) from

> A. Meterez, P. A. Nair, D. Morwani, C. Pehlevan, S. Kakade, A. Damian,
> **A Defense of the Quadratic Model**, 2026. Paper: https://arxiv.org/pdf/2607.21716

Gradient descent on the local quadratic is stable iff η < 2/λ_max.

The model and checkpoints come from our single-GPU reproduction of modded-nanogpt record #14,
published on Hugging Face: `epfl-optimizer-conditioning/modded-nanogpt-1gpu` (625.8M parameters,
1,530 steps × 524,288 tokens, checkpoints every 153 steps).

## Findings

Unless stated otherwise, values are for the Gauss–Newton matrix G of the cross-entropy on 128 windows × 4,096
tokens of FineWeb-10B validation text (the data dependence also uses training shards).

- **Smoothness of GD over training** (lm_head): λ_max rises to 13.07 at 50% of training (step 765) and falls to
  10.16 at the end (step 1530), a 22% fall. The number of windows (±1.5% from W = 16 on), random starts (same
  value) and the evaluation data (10.01–10.50 at step 1530, against 10.16) change it much less.
- **lm_head caps GD's step size**: at step 1530 it alone requires η < 2/10.16 = 0.197, 20× to 5,700× below what
  any of the six matrices of layer 11 would allow.
- **Full rank, but extremely ill-conditioned**: at step 1530, G of lm_head is full rank, yet μ ≤ 2.6 × 10⁻¹⁴ and
  κ ≥ 3.9 × 10¹⁴; the flattest directions found lie on rows of tokens with target count 0. Over training κ ≥
  9.1 × 10¹¹ at step 153 grows to 3.2–6.9 × 10¹⁴ from step 765 on (6 checkpoints). Attention c_v of
  layer 11 has κ ≥ 7.1 × 10⁶. No eigensolver resolves μ here (float32 products are off by 6.4 × 10⁻⁷ relative;
  on a model of the spectrum, float64 Lanczos extrapolates to about 10⁶ products), so all μ values are upper
  bounds from the structure of G.
- **Sign descent (ℓ∞ geometry)** (step 918): 4,963 ≤ L∞ ≤ 2.898 × 10⁴, so its guaranteed decrease for one step
  is at least 22× that of GD. κ∞ ≥ 7.0 × 10¹⁶: whether the ℓ∞ geometry also helps the conditioning is not
  settled.
- **Muon's smoothness** (step 1530, the six Muon matrices of layer 11): L_op = max ⟨D, GD⟩ over ‖D‖_op ≤ 1 is
  bracketed within 1.7× (c_q, c_fc) to 4.3× (c_v, mlp.c_proj), 11.7× for attention c_k, and is 1.25–2.7× λ_max,
  far below the trivial 768 λ_max. For the step-1530 gradient, Muon's guaranteed one-step decrease is at least
  1.7× (c_v) to 19× (attention c_proj) that of GD.
- **Adam's geometry** (lm_head, 6 checkpoints; Adam is not one of the three norms, it rescales GD's): in Adam's
  coordinates κ̃ ≥ 3.6 × 10⁸ to 4.0 × 10¹⁰, against κ₂ ≥ 9.1 × 10¹¹ to 6.9 × 10¹⁴ at the same checkpoints; both
  are lower bounds, so κ̃ < κ₂ is not proven. While lr = 0.008 (steps 153–918) the sharpness in Adam's
  coordinates is at 62–109% of Adam's stability threshold with momentum.
- **One step on the quadratic** (lm_head, steps 153–1530): with the best step size, Adam lowers the quadratic
  74–331× more than GD (at step 918, sign descent and Adam 80–104×). GD's decrease comes mostly from the rows of
  frequent tokens until step 918, Adam's and sign descent's from the rows of tokens seen 1–9 times.

## Figures

Made by `make_figures.py` from the results below (`figures/*.png`, and `.pdf` for print); it skips checkpoints
without results, so rerunning it after new runs updates them.

![λ_max of lm_head over training](figures/fig1_smoothness_over_training.png)
![λ_max of lm_head and of single layer-11 matrices at step 1530](figures/fig2_curvature_by_block.png)
![Lower bounds on κ at step 918 for gradient descent, sign descent and Adam](figures/fig3_condition_numbers_step918.png)
![Share of the one-step decrease by token frequency at step 918](figures/fig4_who_learns_what_step918.png)
![Adam's sharpness on lm_head against its stability thresholds over training](figures/fig5_adam_stability_over_training.png)
![Lower bounds on κ₂ and on Adam's κ̃ over training](figures/fig6_condition_numbers_over_training.png)

## Smoothness L of gradient descent over training (lm_head block, FineWeb-10B validation, 128 windows × 4,096 tokens)

| step | 0 | 153 | 306 | 459 | 612 | 765 | 918 | 1071 | 1224 | 1377 | 1530 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| λ_max | 0.0006 | 8.87 | 11.39 | 11.78 | 12.79 | **13.07** | 11.71 | 10.80 | 10.89 | 10.52 | 10.16 |

Curvature rises during the first half of training (progressive sharpening), peaks at 50% and decreases
afterwards. Step 0 is degenerate (lm_head is zero-initialized, so predictions are uniform).

How we know the numbers are reliable:
- **Number of windows** (`results/W_study_918`): at step 918, λ_max settles from W = 16 on
  (11.71–11.88, sampling noise ≈ ±1%); W = 128 (one optimizer step of tokens) is used for the sweep.
- **Warm starts** (`results/warm_check`, and seed 1 in `W_study_918`): independent random starts at
  steps 765, 918 and 1530 reproduce the warm-started values exactly (13.0665, 11.7062, 10.1562).
- **Pipeline checks** (development runs, not included here): two random starts agree, and the cached
  lm_head path matches the full-model computation.

Each run in `results/<experiment>/` has a `.json` with its settings, window positions and full convergence
history; `summary.csv` and the overview plots summarise each experiment; `results/index.csv` lists all runs.

### Data dependence at step 1530 (lm_head, `results/data_*`)

λ_max on text the model has and has not trained on, same settings as the sweep (128 windows × 4,096 tokens,
`scripts/run_data.sh`). Training read the shards in order, ≈ 190.7 steps per shard, so train01 was read at
steps 0–191, train06 at ≈ 953–1144 and train08 at ≈ 1335–1526 (just before the checkpoint); train10,
train11 and the validation shard were never read. Each shard has two window sets (`--set 0/1`).

| data | seen | set 0 | set 1 | mean |
|---|---|---|---|---|
| train01 | steps 0–191 | 10.233 | 10.175 | 10.204 |
| train06 | ≈ 953–1144 | 10.011 | 10.081 | 10.046 |
| train08 | ≈ 1335–1526 | 10.197 | 10.239 | 10.218 |
| train10 | no | 10.289 | 10.499 | 10.394 |
| train11 | no | 10.254 | 10.420 | 10.337 |
| val | no | 10.156 | 10.261 | 10.209 |

- **L(1530) = 10.23 ± 0.13** over all 12 runs (range 10.01–10.50, ±2.4%), so 2/L moves by at most ≈ 5%
  with the data. Over training λ_max falls 22% (13.07 at step 765 to 10.16), ≈ 15× more than any data
  effect: the sweep's shape does not depend on the evaluation data. Val set 0 reproduces the sweep's
  10.1562 exactly.
- **Seen vs unseen**: seen text averages 10.16, unseen 10.31 (+1.5%). The direction fits a model that is
  more confident on its training text (smaller softmax curvature), but it is not established: `--set 1`
  shifts each window by only 4,096 tokens, so the two sets read neighbouring text and their gap
  (0.04–0.21) underestimates the sampling noise; counted as 3 vs 3 shards the groups overlap (train08,
  seen, 10.218 > val, unseen, 10.209); and there is no recency trend (train06 is lowest, not train08).
  So any seen vs unseen effect is at most ≈ 1.5%; whether it is exactly zero does not matter for L.

All 12 runs converge in 15 products (relative residual ≤ 4.7 × 10⁻⁴; warm starts chained from the
sweep's step-1530 eigenvector), ≈ 6 min each on the V100.

### L of single matrices of layer 11 at step 1530 (`results/groups`)

λ_max of G restricted to one weight matrix of the last block, validation data, 128 windows × 4,096 tokens
(`scripts/run_groups.sh`: `cv_structure.py --skip_lanczos`, cached block inputs).

| block | parameters | λ_max | λ_max(lm_head) / λ_max | 2/λ_max |
|---|---|---|---|---|
| lm_head | 38.6M | 10.16 | 1 | 0.197 |
| `mlp.c_fc` | 2.36M | 0.4955 | 20 | 4.04 |
| `mlp.c_proj` | 2.36M | 0.2799 | 36 | 7.14 |
| `attn.c_q` | 590k | 0.08310 | 122 | 24.1 |
| `attn.c_k` | 590k | 0.02173 | 467 | 92.0 |
| `attn.c_proj` | 590k | 0.01251 | 812 | 160 |
| `attn.c_v` | 590k | 1.788 × 10⁻³ | 5,680 | 1,118 |

c_k and attention c_proj were measured twice, with the same windows and tolerance (22 and 42 products):
`cv_structure.py --skip_lanczos` (`scripts/run_geometry_sweep.sh`, the values above) and the power method of
`opnorm_bounds.py --mode full` (Muon section below; 0.02174 and 0.01251).

- Each value is a lower bound on L of the full model; lm_head's is 20× above every matrix of layer 11, so
  of these blocks it caps the step size of plain GD (η < 2/L ≤ 0.197). With that one step size the other blocks sit 20× to
  5,700× below their own stability limit: curvature differs by almost four orders of magnitude between
  blocks, the setting where per-block step sizes (Adam, Muon) help.
- The small values follow the architecture: q and k pass through QK-norm (the output does not change with
  their scale), and v is averaged by attention and mixed with the value embeddings (see the c_v section below).
- Checks: the cached product equals the full-model one exactly (2 windows × 1,024 tokens), symmetry error
  ≤ 1.5 × 10⁻⁶, float32 vs float64 ≤ 1.9 × 10⁻⁶; power method converged (relative residual < 10⁻³) in
  17–42 products, 30–50 s per product on the V100 (c_k and c_proj, run later by `scripts/run_geometry_sweep.sh`:
  64 and 44 s per product on the RTX 5070 Ti). c_v reproduces 1.7883 × 10⁻³ from `results/last_block`.
- Not covered: joint blocks (all of the MLP or attention at once, whose λ_max can exceed the largest single
  matrix), other layers (no cached path; `run_power.py --params` runs the full model per window).

## Strong convexity μ and condition number κ at step 1530

μ = λ_min(G) is the strong-convexity constant of the quadratic model, and κ = L/μ sets the linear rate of
gradient descent on it.

### μ of lm_head at step 1530 (`results/mu_structure/step001530`)

G is full rank, but μ = λ_min(G) ≤ 2.586 × 10⁻¹⁴, so κ = L/μ ≥ 3.9 × 10¹⁴. The bounds come from 768 × 768
blocks of G and small projections of it, not from an eigensolver on the full matrix. "Target count" means
the number of times a token is the target in the 524,288 evaluation tokens.

- **Full rank** (`mu_structure.py`): every softmax probability is positive, so Gx = 0 would need all capped
  logits to move by the same amount at every token. For two rows j, k that needs two 768-dimensional
  subspaces of ℝ^524,288 (the hidden states scaled by each row's soft-cap slopes; 768-dimensional by the next
  bullet) to share a direction.
  For rows 13 and 11 the cosine of their smallest principal angle is 1 − 1.9 × 10⁻⁵, against a pessimistic
  rounding error of 1.1 × 10⁻⁷, so the kernel is {0}. Without the soft cap it would be the 768 shift
  directions ΔW = 1vᵀ.
- **Jacobian** (`jacobian_nullspace.py`, `results/jacobian_nullspace/step001530`): the Jacobian J of the capped
  logits with respect to lm_head has full column rank. JᵀJ is block diagonal over rows, and the smallest
  eigenvalue of its 50,304 blocks of 768 × 768 is 13.7× above the zero threshold (10⁻⁶ of the largest;
  cond(J) = 270). So each row's subspace in the argument above is 768-dimensional, and Jx = 0 only for x = 0.
- **Upper bounds**: the row block of token 36130 (target count 0) gives μ ≤ 2.586 × 10⁻¹⁴. 269 rows are
  bitwise identical; since lm_head starts at zero, they cannot have been a target during training (a target
  would have separated them). Differences of identical rows are exact eigenvectors of G, which brings the
  eigenvalues of a 768 × 768 matrix into G, each repeated 268 times; the smallest is 2.686 × 10⁻¹⁴. In all,
  at least 272 eigenvalues lie below 3 × 10⁻¹⁴ and at least 69,493 below 10⁻¹³. So λ₂ − λ₁ < 3 × 10⁻¹⁴
  (3 × 10⁻¹⁵ of λ_max), and no eigensolver can separate λ₁ from the rest; whether λ₁ is far below this
  cluster would need a lower bound. The shift directions have curvature 8.0 × 10⁻¹⁰ to 4.6 × 10⁻⁵.
- **By target count** (`mu_by_frequency.py`, `by_frequency.json`): restricted to the rows of tokens with
  target count at least 1, 10, 100 or 1,000, μ ≤ 2.2 × 10⁻¹³, 4.0 × 10⁻¹¹, 1.9 × 10⁻⁹, 1.1 × 10⁻⁸. The
  restricted block's λ_max is at least 9.97 (its sharpest row), so κ ≥ 9.1 × 10⁸ even for the 44 most
  frequent tokens.
- **Eigensolvers** (`lanczos_feasibility.py`, `lanczos_feasibility.json`): float32 products of G are off by
  6.4 × 10⁻⁷ relative (`logs/mu_float64_1530.txt`), far above μ, so float32 cannot resolve it; `mu_block.py`'s
  2.77 × 10⁻⁷ (971 products) is not μ. On a model of the spectrum (row weights × hidden-state eigenvalues,
  38.6M eigenvalues, minimum 4.5 × 10⁻¹⁴), float64 Lanczos without reorthogonalization is at 3.0 × 10⁻¹⁰
  after 60,000 products; extrapolating the last two points (slope −2.7 in log–log) to the model's minimum
  gives about 1.5 × 10⁶ products. ARPACK on a 2M-eigenvalue sample of the model reports a false convergence
  at 5.8 × 10⁻⁷ after 93 products with `mu_block.py`'s settings, and does not converge in 25,528 products
  with `mu_float64.py`'s settings.

### L and μ of attention c_v, layer 11, at step 1530 (`results/last_block/step001530_L11_attn-c-v`)

The value projection of the last attention layer (589,824 parameters), on the same 128 windows × 4,096
tokens. Each product runs only the last block, the final norm and lm_head from cached inputs; on 2 windows
× 1,024 tokens it equals the full-model product exactly.

- **L = λ_max = 1.788 × 10⁻³** (power method, 28 products).
- **Why the bottom is flat** (`cv_structure.py`): a change of head h's rows of W_v moves the attention
  output through z_t = Σ_s A_ts x̂_s, the attention-averaged normalized input. In every head 97–98% of
  the second moment of z lies on one axis; its smallest eigenvalues are 6.3 × 10⁻⁴ to 1.5 × 10⁻³, against
  ≈ 700 on top. Directions a bᵀ in a head's rows with b on the bottom axis are flat.
- **Upper bound**: Rayleigh–Ritz on the bottom and top axis of every head gives μ ≤ 2.50 × 10⁻¹⁰ (head 1's
  bottom axis alone gives 2.501 × 10⁻¹⁰), so μ/L ≤ 1.4 × 10⁻⁷ and κ = L/μ ≥ 7.1 × 10⁶. The bound comes
  from this structure step; Lanczos below does not reach it.
- **A dense bottom**: the 6 smallest Rayleigh–Ritz values bound λ₁, …, λ₆ from above, so at least 6
  eigenvalues lie below 1.08 × 10⁻⁹ and λ₂ − λ₁ ≤ 3.1 × 10⁻¹⁰ = 1.7 × 10⁻⁷ L. lm_head's evidence is
  stronger (at least 272 eigenvalues proven below 3 × 10⁻¹⁴).
- **The bounds are not float32 artefacts** (`cv_float64_check.py`, `float64_check.json`): on 4 windows ×
  1,024 tokens, float32 and float64 Rayleigh quotients agree to 4 × 10⁻⁷ relative for the flattest
  direction, the Lanczos vector and a random one, while their curvatures span 2.7 × 10⁻¹⁰ to 4.4 × 10⁻⁷.
  This covers Rayleigh quotients of explicit vectors only, not whether float32 Lanczos could resolve the
  bottom of the spectrum. The float64 evaluation also uses `rms_norm`'s float64 eps (2.2 × 10⁻¹⁶ instead of
  1.2 × 10⁻⁷), which changes attention logits by about 10⁻⁷, so these differences overstate the rounding error.
- **No lower bound**: Lanczos with full reorthogonalization, seeded with the flattest direction plus a
  random vector, ends after 600 products at θ₁ = 3.98 × 10⁻¹⁰ with residual 8.7 × 10⁻⁹ and θ₂ = 5.5 × 10⁻⁹,
  both still decreasing: it has not converged, so `cv_structure.py`'s float32-floor verdict is moot.
- **Compared with lm_head**: κ ≥ 7.1 × 10⁶ here against κ ≥ 3.9 × 10¹⁴. In both, μ is far below the
  horizon L/T of the run (L of the block, T = 1,530 steps; 1.2 × 10⁻⁶ here), the curvature below which
  gradient descent with step 1/L barely moves in T steps.

## Sign descent and Adam at step 918 (lm_head)

- **L∞ smoothness** (`results/linf`): max of xᵀGx over sign vectors x ∈ {±1}ⁿ is at least 4,963 (best of
  10 restarts of sign power iteration, `linf_smooth.py --mode full`). The trivial upper bound n·λ_max is 4.5 × 10⁸;
  the next section brings it down to 2.694 × 10⁴.
- **One step on the quadratic** (`results/direction_curvature`): with the best step size for each direction,
  sign descent lowers the quadratic 86.5× more than gradient descent, Adam's next update 80× more and Adam
  without momentum 104× more (the actual loss: 92.9×, 83.0×, 108.9×). The quadratic predicts the actual loss
  change within 5.2% for every direction.
  Split additively over rows grouped by how often their token is a target (`--split`,
  `step000918_20261125-115250.json`; row j contributes ηg_j·d_j − η²d_j·(Gd)_j/2), GD gets 88% of its decrease
  from the 516 rows of tokens seen at least 100 times. Adam gets 70% from rows of tokens seen 1–9 times, 30%
  from 10–99 times and 1.4% from tokens with target count 0, while the frequent rows cost 1.3%; sign descent gets 75%,
  41% and 6.5%, and its frequent rows cost 22%. The actual loss by target position agrees: GD's step raises
  it at positions whose target has count 1–99, Adam's at those whose target has count ≥ 100. For this step, GD
  makes progress on frequent tokens and the per-coordinate methods on rare ones.
- **Adam's geometry**: λ_max, μ and κ of P^-½ G P^-½ with P Adam's denominator, in the section after the next.

### ℓ∞ geometry of lm_head at step 918 (`results/linf_bounds/step000918`)

L∞ = max of xᵀGx over x ∈ [−1, 1]ⁿ is the smoothness constant of sign descent (steepest descent in ℓ∞),
as λ_max is for gradient descent.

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

### Adam's geometry of lm_head at step 918 (`results/adam_conditioning/step000918`)

With a fixed denominator P = diag(√v̂′ + ε), Adam without momentum is gradient descent in y = P^½x, where the
quadratic model has curvature G̃ = P^-½ G P^-½. So κ̃ = λ_max(G̃)/λ_min(G̃) is Adam's condition number, at the
same checkpoint and for the same G as κ₂ (`adam_conditioning.py`, `adam_conditioning.json`). P is the
denominator of Adam's next update (v′ = β₂v + (1 − β₂)g², v from the training state), as in
`direction_curvature.py`. The checkpoint comes from Adam/Muon training, so κ₂ is the condition number GD would
face at this point, not along its own trajectory.

- **λ_max(G̃) ∈ [1,865.7, 1,885.2]**: 80 Lanczos steps (converged after 10, Ritz residual 3.9 × 10⁻⁷); the lower
  bound is the Rayleigh quotient of the Ritz vector, the upper bound holds with probability ≥ 99.9% as for L∞.
  98% of the top eigenvector lies on rows of tokens seen 10–99 times. Check: the Rayleigh quotient at P^-½g
  reproduces 1/η* of `adam_no_mom` in `direction_curvature.py` (87.612, to 6.3 × 10⁻¹⁰).
- **Edge of stability**: full-batch Adam with a frozen P on a quadratic is stable while λ_max(P^-½ H P^-½) <
  2/η = 250 without momentum and < (2 + 2β₁)/((1 − β₁)η) = 2,250 with β₁ = 0.8, at lr η = 0.008 (Cohen et al.,
  2022, *Adaptive gradient methods at the edge of stability*). H − G can have either sign; along the top
  direction of G̃, xᵀHx/xᵀPx = 1,872.3, 0.36% above G (exact, `prox_hvp.lmhead_quadratic_forms`; a central
  difference of the loss agrees to 4.4 × 10⁻⁴). That is 83% of the threshold with momentum and at least 7.4 times
  the one without. It is a lower bound (another direction could be sharper for H), for lm_head alone with the
  other parameters fixed, P frozen (its v′ includes the gradient on the 128 validation windows, at weight
  1 − β₂ = 0.05) and full batches.
- **λ_min(G̃) ≤ 1.31 × 10⁻⁷**, from row blocks as for κ₂ (interlacing: λ_min(G̃) ≤ λ_min(P_j^-½ G_jj P_j^-½)):
  2,640 rows screened in float32 by s_j/median(P_j), 74 again in float64. The flattest is row 33153 (target
  count 0, median √v̂′ ≈ 3.8 × 10⁻⁷, GD block 7.2 × 10⁻¹⁴). GD's flattest rows (row 36130 and the 286 identical
  rows, never targets) have √v̂′ ≈ 10⁻¹¹ < ε, so P = ε caps the boost of their curvature at 1/ε = 10⁸. They end
  at 2.21 × 10⁻⁶ and, for the identical rows, at the exact eigenvalue 2.35 × 10⁻⁶ (×285, reproduced by one
  product to 2.4 × 10⁻⁵), 17× above row 33153.
- **κ̃ ≥ 1.42 × 10¹⁰, against κ₂ ≥ 5.2 × 10¹⁴** (3.7 × 10⁴ times smaller): the preconditioner multiplies the top
  curvature by 159 (1,865.7/11.71) and row 33153's by 1.8 × 10⁶. Both are lower bounds, so this does not prove
  κ̃ < κ₂, but the gap is 2.7 × 10³ to 3.7 × 10⁴ for every cutoff below. There κ̃'s λ_max comes from the
  restricted Ritz vector or 16 row blocks and κ₂'s from one row block, which favours κ̃.
- **ε barely matters**: 1.19% of the coordinates have √v̂′ < ε = 10⁻⁸. With ε = 0 the flattest row's bound moves
  by 1.5% (1.33 × 10⁻⁷), the count ≥ 1 bound by 4.7%, single rows by up to 40% (row 17629), and λ_max along the
  same direction by +2% (1,902). Both ends rise, so whether κ̃ itself rises or falls is not known. Only the
  never-target rows with √v̂′ ≪ ε would change a lot (to 1.2–3.0 × 10⁻³), and they are not the flattest.

  λ̃_max of the rows kept is the larger of the top Ritz vector restricted to them and the sharpest of 16 row
  blocks; κ₂ as in `mu_by_frequency.py`:

  | target count ≥ | rows | λ_min(G̃) ≤ | (row, count) | λ_max(G̃) ≥ | κ̃ ≥ | κ₂ ≥ |
  |---|---|---|---|---|---|---|
  | 0 (all) | 50,304 | 1.31e-7 | (33153, 0) | 1,865 | 1.42e10 | 5.2e14 |
  | 1 | 32,416 | 3.58e-7 | (5815, 2) | 1,860 | 5.21e9 | 1.7e14 |
  | 10 | 6,207 | 2.43e-5 | (37412, 13) | 1,832 | 7.56e7 | 3.8e11 |
  | 100 | 516 | 3.06e-3 | (251, 946) | 822 | 2.69e5 | 4.3e9 |
  | 1,000 | 44 | 3.69e-3 | (247, 3076) | 822 | 2.22e5 | 6.1e8 |

## Muon at step 1530 (the six Muon matrices of layer 11)

Muon's step without momentum is −η s polar(g) (s = max(1, m/n)^½), so its norm is the operator norm ‖D‖_op =
σ_max(D) (ℓ2 → ℓ2), and its smoothness constant is L_op = max ⟨D, GD⟩ over ‖D‖_op ≤ 1 (in Muon's RMS units,
s² L_op). The ball is not an ellipsoid, so L_op is not an eigenvalue: λ_max ≤ L_op ≤ min(m, n) λ_max, and we
bracket it. Same G and windows as above (validation, 128 windows × 4,096 tokens), one product = JVP + VJP through
block 11, final norm and lm_head from cached inputs, float32, 41–49 s on the V100. Everything is in
`opnorm_bounds.py`, one `--mode` per phase (`scripts/run_opnorm.sh`).

- **Lower bounds** (Phase 1, `--mode full`): polar power iteration Q ← polar(GQ), the operator-norm analogue of
  sign ascent (⟨Q, GQ⟩ never decreases), from the top eigenvector, polar(g) and 2 random starts, until the duality
  gap (‖GQ‖_* − ⟨Q, GQ⟩)/⟨Q, GQ⟩ < 10⁻⁴. Later starts from the models' maximisers (Phases 2 and 3b) never exceed
  these values; four of six reach them within 0.05%.
- **Kronecker models** (Phase 2, `--mode kfac`; Phase 2b, `--mode nkp`): G ≈ B ⊗ A. For PSD B, A the maximum of
  tr(B D A Dᵀ) over ‖D‖_op ≤ 1 is Σ λ_i(B) λ_i(A) (both sorted), at D = U_B V_Aᵀ. K-FAC takes A = mean xxᵀ of the
  input and B = mean δδᵀ of the output gradients with targets sampled from the model (4 per window; unbiased:
  (1/S) E⟨ĝ, D⟩² = ⟨D, GD⟩), one pass of ≈ 2 min. The refit is the nearest Kronecker product of the exact G in
  Frobenius norm (Van Loan–Pitsianis), by power iteration with one sampled pass per iteration (2–4 iterations). K-FAC
  misses c_k and c_v, whose gradients couple tokens through attention (λ_max 4.07× and 0.06× the exact one); the
  refit brings them to 1.17× and 1.71×. For the other four both are within 7%.
- **Upper bounds** (Phase 3, `--mode cert`): if G ⪯ c M with M = B_d ⊗ A_d (B_d = B + d λ_max(B) I, A_d
  likewise), then L_op ≤ c L_op(M) = c Σ λ_i(B_d) λ_i(A_d). c = λ_max(M^-½ G M^-½) from 60 Lanczos steps at a
  random start with the Kuczyński–Woźniakowski bound c ≤ θ/(1 − ε) (ε ≈ 1.4–1.5%, probability ≥ 99.9%); the
  damping d comes from a 10-step Lanczos scout, since it trades c against L_op(M).
- **Tighter upper bounds** (Phase 3b, `--mode cert2`): models diagonal in the eigenbasis u_i v_jᵀ of Phase 3's
  factors, M = Σ W_ij vec(u_i v_jᵀ) vec(u_i v_jᵀ)ᵀ. Their L_op is exactly the maximum-weight matching of W (the
  squared entries of UᵀDV have row and column sums ≤ 1; attained at U P Vᵀ), 1–3 s with
  `scipy.optimize.linear_sum_assignment`. W = E^t K_d^(1−t): K_d are Phase 3's damped Kronecker weights (t = 0)
  and E_ij the curvature of G along u_i v_jᵀ from one sampled pass (2 min). A scout over (t, d) picks t = 0.25 and
  3× Phase 3's damping for all five matrices it improves; the final Lanczos runs only where the scout gains > 5%.
  The reported upper bound is the smaller of Phases 3 and 3b (probability ≥ 99.8% each, ≥ 98.9% for all six).

| matrix | shape | λ_max | L_op ≥ | L_op ≤ | upper / lower (Phase 3 → 3b) | Muon/GD guaranteed | Muon/GD best step |
|---|---|---|---|---|---|---|---|
| `attn.c_q` | 768 × 768 | 0.08310 | 0.1038 | 0.1801 | 2.38 → **1.73** | 10.0–17.3 | 20.2 |
| `attn.c_k` | 768 × 768 | 0.02174 | 0.04313 | 0.5033 | 11.67 (unchanged) | 2.2–25.6 | 29.9 |
| `attn.c_v` | 768 × 768 | 1.788 × 10⁻³ | 2.285 × 10⁻³ | 9.922 × 10⁻³ | 5.36 → **4.34** | 1.7–7.2 | 8.3 |
| `attn.c_proj` | 768 × 768 | 0.01251 | 0.01955 | 0.05669 | 3.84 → **2.90** | 19.0–55.1 | 59.7 |
| `mlp.c_fc` | 3072 × 768 | 0.4955 | 0.7692 | 1.306 | 2.34 → **1.70** | 11.4–19.4 | 27.1 |
| `mlp.c_proj` | 768 × 3072 | 0.2799 | 0.7523 | 3.215 | 6.25 → **4.27** | 13.1–56.2 | 57.9 |

- **What it guarantees**: with the best step size, one step lowers the quadratic by at least ‖g‖_*²/(2 L_op) for
  Muon (‖·‖_* the nuclear norm, dual of ‖·‖_op) and ‖g‖_F²/(2 λ_max) for GD. Their ratio is
  (‖g‖_*²/‖g‖_F²)(λ_max/L_op): the gradient's nuclear-to-Frobenius ratio (9.2 for c_v to 151 for mlp.c_proj)
  outweighs L_op/λ_max, so Muon's guarantee is larger for every matrix; the range comes from the bracket on L_op.
  "Best step" is the actual ratio of the best one-step decreases on the quadratic (Muon along polar(g), GD along g).
- **Where the gap is**: in Phase 3 mostly in the damping, which makes M dominate G but inflates L_op(M). Phase 3b
  lowers the upper bound by 19–32% for five matrices. What remains: for c_q, attention c_proj and c_fc, c ≈ 1.1 and
  the gap is L_op(M) itself (1.5–2.5× the lower bound); for c_v and mlp.c_proj, c = 32 and 3.4, a model of the
  wrong shape. For c_k, mixing in E makes c much worse (≈ 2,500 at t = 0.5), so its curvature lies in couplings
  between basis directions that a diagonal model cannot hold; it keeps Phase 3's 11.7×.
- **Checks**: `--mode synthetic` runs before every mode: the Kronecker closed form against 20,000 random
  semi-orthogonal matrices and polar ascent, the matching against the exact 2 × 2 L_op and the Kronecker closed
  form, whitened operators against dense ones. On the real matrices: polar ascent never decreases, the sampled
  estimates against exact products, the whitened operator at the best Q equals exact/model, the bound on c is
  above c at every known direction, and every upper bound is above the lower bound. Phase 1's one-step-size
  gradient check failed for c_q and c_k (2.6% and 3.5%, truncation error of the central difference);
  `--recheck_grad` at h₀, h₀/4, h₀/16 passes.
- **K-FAC only, layers 11 and 5** (the numbers in the report): Phase 3 with K-FAC factors and damping for every
  matrix (`EXTRA="--cert_factors kfac"`, results in `cert_kfac.json`), no refit and no Phase 3b; for c_v and
  attention c_proj of layer 11 Phase 3 had already chosen K-FAC. Layer 5 (`LAYER=5`) runs Phases 1, 2 and 3 on
  the same windows; there no matrix is local (every output still passes through six attention layers), and
  K-FAC loses the fit for all but c_q: |cos| between the top eigenvectors 0.015–0.065 for attention c_proj,
  c_fc and mlp.c_proj (≥ 0.93 in layer 11).

  | matrix | L11: L_op ≥ | L11: L_op ≤ | L11: up/low (d, c) | L5: L_op ≥ | L5: L_op ≤ | L5: up/low (d, c) | Muon/GD guaranteed L11 / L5 |
  |---|---|---|---|---|---|---|---|
  | `attn.c_q` | 0.1038 | 0.2434 | 2.34 (0.03, 1.36) | 0.02910 | 0.09609 | 3.30 (0.03, 3.68) | 7.4–17.3 / 11.4–37.8 |
  | `attn.c_k` | 0.04313 | 0.5314 | 12.32 (0.03, 2.77) | 0.02616 | 0.2559 | 9.79 (0.1, 1.28) | 2.1–25.6 / 2.0–19.8 |
  | `attn.c_v` | 2.285 × 10⁻³ | 0.01224 | 5.36 (0.003, 65.9) | 0.1559 | 1.422 | 9.12 (0.01, 106.8) | 1.3–7.2 / 1.5–13.6 |
  | `attn.c_proj` | 0.01955 | 0.07504 | 3.84 (0.03, 1.56) | 0.1330 | 0.9693 | 7.29 (0.003, 24.3) | 14.4–55.1 / 2.5–18.0 |
  | `mlp.c_fc` | 0.7692 | 1.854 | 2.41 (0.03, 1.51) | 0.2509 | 1.665 | 6.63 (0.01, 22.5) | 8.1–19.4 / 2.0–13.6 |
  | `mlp.c_proj` | 0.7523 | 4.325 | 5.75 (0.01, 8.22) | 0.1361 | 0.6812 | 5.00 (0.1, 16.7) | 9.8–56.2 / 3.3–16.6 |

- Logs: `logs/opnorm_{full,kfac,nkp,cert,cert2,cert_kfac}_1530.txt` (layer 11) and
  `logs/opnorm_{full,kfac,cert}_L5_1530.txt` (layer 5). Results (`results/opnorm/step001530_L<layer>_<matrix>/`:
  `full.json`, `kfac.json`, `nkp.json`, `cert.json`, `cert_kfac.json`, `cert2.json`) are not yet in the repository.

## Adam over training (lm_head, steps 153–1530)

A side analysis: Adam's geometry is not one of the three norms above. The step-918 analyses of lm_head (μ and κ₂, one step on the quadratic with `--split`, Adam's geometry) at five
more checkpoints, with the same data and settings (`scripts/run_geometry_sweep.sh`; `results/mu_structure/stepNNNNNN`,
`results/direction_curvature/stepNNNNNN_*.json`, `results/adam_conditioning/stepNNNNNN`). lr is the learning
rate of Adam's next update: 0.008 until step 930, then linear down to 0 at step 1530. Adam's threshold with
momentum is (2 + 2β₁)/((1 − β₁)·lr), 2,250 at lr 0.008.

| step | lr | λ_max(G) | λ_max(G̃) | top eigenvector of G̃ on tokens seen | xᵀHx/xᵀPx | of the threshold with momentum | κ̃ ≥ | κ₂ ≥ |
|---|---|---|---|---|---|---|---|---|
| 153 | 0.008 | 8.87 | [2,333.3, 2,357.7] | 1–9 times (100%) | 2,320.7 | 103% | 3.6e8 | 9.1e11 |
| 459 | 0.008 | 11.78 | [2,466.9, 2,492.7] | 10–99 times (100%) | 2,466.2 | 109% | 3.5e9 | 9.5e13 |
| 765 | 0.008 | 13.07 | [1,423.2, 1,438.1] | 10–99 times (98%) | 1,412.6 | 62% | 2.4e9 | 3.2e14 |
| 918 | 0.008 | 11.71 | [1,865.7, 1,885.2] | 10–99 times (98%) | 1,872.3 | 83% | 1.4e10 | 5.2e14 |
| 1224 | 0.00408 | 10.89 | [1,473.6, 1,489.1] | 10–99 times (98%) | 1,464.8 | 33% | 3.1e9 | 6.9e14 |
| 1530 | 0 | 10.16 | [4,450.0, 4,496.4] | ≥ 1,000 times (100%) | 4,444.7 | no threshold | 4.0e10 | 3.9e14 |

- **Stability threshold**: at steps 153 and 459 λ_max(G̃) is at 103.7–104.8% and 109.6–110.8% of the threshold
  with momentum (the Hessian along the same direction is within 0.6% of G̃). That threshold is for full-batch
  Adam with P frozen, measured on these 128 windows (P includes their gradient); training adapts P and uses
  mini-batches. How much G̃ moves with the windows was not measured (λ_max(G) moves by ±1.5%), so step 153 is
  at the threshold and step 459 above it. At steps 765 and 918 the sharpness is below (62% and 83%, lower
  bounds). In the cooldown the threshold grows as 1/lr (4,411 at step 1224) while the sharpness is 1,465.
  Checks as at step 918: every Ritz residual ≤ 7.7 × 10⁻⁷, the Rayleigh quotient at P^-½g reproduces
  `direction_curvature.py` to ≤ 8.6 × 10⁻¹⁰, and the central difference of the loss agrees with the exact Hessian
  term to ≤ 0.45%, except 1.2% at step 153 (probably finite-difference error; the central difference gives 104%
  of the threshold there, the exact term 103%).
- **Step 1530**: λ_max(G̃) triples while λ_max(G) falls 7%, and the top eigenvector moves to the 44 most frequent
  tokens. Over the same interval Adam's denominator shrinks on exactly those rows: in the training state, the
  largest √v̂ of each of the 44 rows falls 1.4–5.1× from step 1224 (median 2.2×; median 1.1–1.5× for the other
  target counts), and the largest √v̂ overall 4.4×. Whether this causes the jump is not measured: from step 918
  to 1224 the same maxima also fell (median 1.7×) while λ_max(G̃) fell, and G restricted to these rows was not
  compared across checkpoints.
- **κ̃ against κ₂**: κ₂ ≥ 9.1 × 10¹¹ at step 153 grows to 3.2–6.9 × 10¹⁴ from step 765 on; κ̃ rises about 110× from step 153
  to 1530, not monotonically (its μ̃ comes from screening rows and moves between checkpoints). Over all checkpoints and target-count cutoffs
  (as in the step-918 table), κ₂'s bound is 100 to 2.2 × 10⁵ times κ̃'s. Both are lower bounds. At steps 153
  and 459, 3 of the 485 and 1 of the 339 identical rows of W are targets in the windows, so their P differs and
  they count as ordinary rows.
- **The quadratic model for one step**: actual / predicted − 1 for the loss decrease, at each direction's best
  step size and, last column, at Adam's learning rate:

  | step | GD | sign descent | Adam | Adam without momentum | Adam at its lr |
  |---|---|---|---|---|---|
  | 153 | +3.3% | −6.0% | −19.0% | −12.9% | −0.6% |
  | 459 | −1.6% | +6.2% | −2.8% | −0.4% | −0.2% |
  | 765 | +0.5% | −0.8% | −9.5% | −11.1% | −0.3% |
  | 918 | −4.9% | +2.1% | −1.6% | −0.9% | −0.2% |
  | 1224 | −1.0% | +5.0% | −4.5% | −8.4% | −0.1% |
  | 1530 | +0.1% | +5.4% | +0.7% | −6.2% | none (lr = 0) |

  The best step along Adam's direction is 4.5–11× its learning rate, where the error grows to 19%. This tests one
  step, not whether the quadratic predicts the training dynamics (the paper's question).
- **Which rows one step improves**: shares of the best-step decrease, split over rows by target count as at
  step 918:

  | step | GD: count ≥ 100 | GD: 1–99 | Adam: 1–9 | Adam: ≥ 100 | sign: 1–9 | sign: ≥ 100 | decrease, Adam / GD |
  |---|---|---|---|---|---|---|---|
  | 153 | 89% | 11% | 65% | −4% | 71% | −21% | 74× |
  | 459 | 87% | 12% | 69% | 2% | 74% | −21% | 89× |
  | 765 | 94% | 6% | 70% | −1% | 75% | −23% | 102× |
  | 918 | 88% | 12% | 70% | −1% | 75% | −22% | 80× |
  | 1224 | 65% | 33% | 73% | −4% | 78% | −25% | 331× |
  | 1530 | 14% | 82% | 83% | −29% | 80% | −28% | 240× |

  At every checkpoint, one best step of Adam or sign descent lowers the quadratic mostly on the rows of rare
  tokens; GD's mostly on the frequent ones until step 918, and on rarer ones in the cooldown. These steps are
  4.5–11× Adam's learning rate, and one step is not the training trajectory.

## How it works

For each checkpoint θ_ref and token window, G·v = Jᵀ H_ℓ J v is computed without forming J:
a JVP (forward mode) gives J v, the softmax Hessian gives u = (p ⊙ Jv − p (pᵀJv)) / S, and a VJP
(reverse mode) gives Jᵀ u. Products are averaged over windows and fed to a power method
(stop when ‖Gv − λv‖/λ < 1e-3, at least 15 iterations, warm start from the previous checkpoint).

The full 626M-parameter space does not fit on our 9.3 GiB V100, so `--params` selects a parameter
block (regular expression on parameter names); all other parameters stay frozen. λ_max of a block is a
lower bound on λ_max of the full G. For `lm_head`, hidden states are cached once per window (exact).

## Files

| file | role |
|---|---|
| `gpt_model.py` | model definition from the pinned `train_gpt2.py`; attention rewritten explicitly (needed for forward-mode autodiff), `forward(..., return_logits=True)` |
| `load.py` | loads a `.safetensors` checkpoint (strict key match); Adam's lm_head state from a full checkpoint and its next update |
| `linearize.py` | linearized model and its checks (exactness, adjoint test, finite differences) |
| `prox_hvp.py` | G·v for one window, average over windows, cached-hidden-state version for lm_head, cached-input version for parameters of the last block; loss and gradient of lm_head from the cached hidden states |
| `power_method.py` | power iteration with convergence history and warm start; sign ascent and brute-force maximum over sign vectors (for L∞); Lanczos for the top eigenvalue with the Kuczyński–Woźniakowski bound; for L_op: polar ascent, Kronecker closed form and maximiser, nearest Kronecker product, whitened operators, maximum-weight matching for eigenbasis-diagonal models, exact 2 × 2 L_op |
| `run_power.py` | driver for one checkpoint: data windows, parameter block, results + `results/index.csv` |
| `mu_block.py` | μ (smallest, or smallest nonzero, eigenvalue of G) of one block by an iterative eigensolver; superseded by `mu_structure.py`, kept because its false convergence is part of the evidence (μ section) |
| `mu_float64.py` | μ of `lm_head` in float64, with a residual bound and a full-rank check; superseded by `mu_structure.py`. Its run was stopped after 230 products (`logs/mu_float64_1530.txt`); only its float32-vs-float64 product check is used |
| `mu_structure.py` | μ of lm_head from the structure of G: full-rank certificate, row-block and identical-row bounds, Rayleigh–Ritz, shift directions |
| `mu_by_frequency.py` | upper bounds on μ of lm_head restricted to the rows of frequent tokens |
| `lanczos_feasibility.py` | Lanczos and ARPACK on a matrix with the spectrum shape of lm_head's G and a known minimum |
| `cv_structure.py` | L and μ of one matrix of the last block (default attention `c_v`, layer 11): operator checks, power method, per-head structure of `c_v`, Lanczos with full reorthogonalization |
| `cv_float64_check.py` | float32 against float64 Rayleigh quotients of G along `cv_structure.py`'s flattest directions |
| `jacobian_nullspace.py` | exact rank of the lm_head Jacobian (before the softmax) from the eigenvalues of its 768 × 768 row blocks, and its null vectors (none at step 1530) |
| `linf_smooth.py` | L∞ smoothness of one block: max of xᵀGx over sign vectors, by sign power iteration (`--mode small` checks it against brute force) |
| `linf_bounds.py` | two-sided bounds on L∞ of lm_head: structural bound, diagonal certificates with Lanczos, sign ascent from their Ritz vectors (`--mode small` checks them against brute force on a 20-coordinate block) |
| `muinf_rows.py` | upper bounds on μ∞ (min of xᵀGx over ‖x‖∞ = 1) of lm_head from the closed form 1/max_i (G_jj⁻¹)_ii on row blocks, for all rows and for frequent tokens (`--mode small` checks the closed form against enumeration of active sets) |
| `direction_curvature.py` | one step of GD, sign descent and Adam on the quadratic model of lm_head: best step size, predicted and actual loss decrease (needs the full checkpoint with the optimizer state) |
| `adam_conditioning.py` | λ_max, μ and κ of lm_head in Adam's geometry, P^-½ G P^-½ with P Adam's denominator: Lanczos, row blocks, identical rows, per target count, ε = 0 |
| `opnorm_bounds.py` | Muon's smoothness L_op of the layer-11 matrices: synthetic tests, lower bounds by polar ascent (`full`), K-FAC and refit Kronecker models (`kfac`, `nkp`), upper bounds by Kronecker (`cert`) and eigenbasis-diagonal (`cert2`) certificates |
| `compare.py` | tables and plots of one experiment from the index |
| `make_figures.py` | the figures in `figures/`, from the result files |
| `val_check.py` | sanity check: validation loss of a checkpoint |
| `env.sh`, `requirements.txt` | environment: venv, paths of weights and shards (`$W8`, `$D10`, `$VAL10`), pinned packages |
| `download_shards.py`, `cached_fineweb100B.py` | FineWeb shard download (10B sample used for final results) |
| `scripts/` | `run_all.sh` (sweep), `run_resume.sh` (resume the sweep), `run_wstudy.sh` (window study), `run_check_now.sh` (random-start checks), `run_data.sh` (seen vs unseen data), `run_groups.sh` (single matrices of layer 11), `run_opnorm.sh` (Muon's L_op, `MODE=full`, `kfac`, `nkp`, `cert`, `cert2`), `run_geometry_sweep.sh` (missing layer-11 matrices, then the step-918 lm_head analyses at other checkpoints; time-limited, skips existing results) |
| `results/<experiment>/` | `checkpoints` (main sweep), `W_study_918` (number of windows), `warm_check` (random starts): one `.json` per run, `summary.csv`, overview plots; `linf`, `direction_curvature`: one `.json` per run; `mu_structure/stepNNNNNN` (steps 153, 459, 765, 918, 1224, 1530): μ of lm_head; `last_block/step001530_L11_attn-c-v`: L and μ of attention c_v, layer 11; `linf_bounds/step000918`: L∞ and μ∞ of lm_head; `jacobian_nullspace/step001530`: rank of the lm_head Jacobian; `mu_block`: `mu_block.py`'s run; `adam_conditioning/stepNNNNNN` (the same steps): lm_head in Adam's geometry; `data_<source>` (`val`, `train01`, `train06`, `train08`, `train10`, `train11`): one `.json` per run at step 1530; `groups/step001530_L11_<matrix>`: L of one layer-11 matrix |
| `results/index.csv` | one row per run, all experiments |
| `logs/` | raw logs of the runs |

Eigenvectors (`*_eigvec.npy`, 154 MB each), `cv_structure.py`'s Ritz vector (`ritz_vector.npy`; without it
`cv_float64_check.py` skips that direction), the best sign vectors (`signs_*.npy`, `best_signs.npy`, 39 MB each;
`linf_bounds.py` and `muinf_rows.py` read them), `adam_conditioning.py`'s Ritz vector (`ritz_vector.npy`), data
shards and model weights are not in the repository.

## Running

Reference environment: EPFL Gnoto with a Tesla V100 (9.3 GiB, compute capability 7.0). Its image
provides Python 3.13 and PyTorch 2.9.1 + CUDA 12.8; the other packages are pinned in `requirements.txt`.
The table at the end of this section gives the GPU and PyTorch version of each published result.

```bash
git clone https://github.com/alexxg20/llm-optimizer-conditioning.git
cd llm-optimizer-conditioning/analysis
python -m venv --system-site-packages .venv   # reuses the image's PyTorch
.venv/bin/pip install -r requirements.txt
source env.sh                                 # venv, $W8 / $D10 / $VAL10, cd into analysis/
python download_shards.py 1 2 10 11           # validation shard + some training shards -> fineweb10B/
hf auth login                                 # the weights repository is private (organization members)
hf download epfl-optimizer-conditioning/modded-nanogpt-1gpu \
    weights/model_step000918.safetensors --local-dir .   # -> weights/
hf download epfl-optimizer-conditioning/modded-nanogpt-1gpu \
    full/ckpt_step000918.pt --local-dir .   # with optimizer state: direction_curvature.py, adam_conditioning.py
# all 11 checkpoints (~15.4 GiB), needed by scripts/run_all.sh:
#   hf download epfl-optimizer-conditioning/modded-nanogpt-1gpu --include "weights/*" --local-dir .
python run_power.py --ckpt $W8/model_step000918.safetensors --step 918 --shard $VAL10 \
    --S 4096 --W 128 --params lm_head --exp my_test
python compare.py --exp my_test --x step
python linf_smooth.py --ckpt $W8/model_step000918.safetensors --step 918 --shard $VAL10 \
    --block lm_head --mode small
setsid nohup bash scripts/run_all.sh > logs/run_all.txt 2>&1 < /dev/null &   # full sweep, ~4 h
python download_shards.py 1 6 8 10 11         # for run_data.sh
INIT_DIR=results/checkpoints STEPS=1530 setsid nohup bash scripts/run_data.sh \
    > logs/run_data_1530.txt 2>&1 < /dev/null &                                 # data dependence, ~85 min
setsid nohup bash scripts/run_groups.sh > logs/run_groups.txt 2>&1 < /dev/null & # layer-11 matrices, ~75 min
MODE=full setsid nohup bash scripts/run_opnorm.sh > logs/opnorm_full_1530.txt 2>&1 < /dev/null &
                                    # Muon's L_op; then MODE=kfac, nkp, cert, cert2 in this order, each after the last
```

`run_groups.sh` waits until no other experiment runs, so it can be queued behind `run_data.sh`; `INIT_DIR`
points at the sweep's `*_eigvec.npy` (not in the repository) for warm starts, otherwise runs start at random.

- `source <clone>/analysis/env.sh` works from any directory. To keep weights, shards or a venv
  elsewhere, set `VENV`, `W8`, `D10` or `VAL10` in `analysis/env.local.sh` (gitignored), e.g.
  `W8=/scratch/weights`, and download there (`--local-dir /scratch` for `hf download`).
- Without the Gnoto image, create the venv without `--system-site-packages` and install PyTorch first:
  `.venv/bin/pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128`.
- `val_check.py` reads the FineWeb-100B validation shard: `python cached_fineweb100B.py 0`.

What each result needs, how long it ran and where:

| result | run, in order | time | GPU, PyTorch |
|---|---|---|---|
| λ_max over checkpoints, windows, random starts | `scripts/run_all.sh`, `run_wstudy.sh`, `run_check_now.sh`; the step-918 random start is one `run_power.py --seed 1` run (`logs/logs_w128_random.txt`) | ≈ 4 h (sweep) | V100, 2.5.1 |
| data dependence | `scripts/run_data.sh` | ≈ 85 min | V100, 2.9.1 |
| layer-11 matrices | `scripts/run_groups.sh` | ≈ 75 min | V100, 2.9.1 |
| μ of lm_head | `mu_structure.py` (writes `spectrum.npz`), then `mu_by_frequency.py`, `lanczos_feasibility.py` | ≈ 7 + 3 + 28 min | RTX 5070 Ti, 2.9.1 |
| μ by iterative eigensolvers (superseded) | `mu_block.py` (971 products); `mu_float64.py` (stopped after 230) | ≈ 7 h (`mu_block.py`) | V100, not recorded |
| Jacobian rank | `jacobian_nullspace.py` | ≈ 76 min | RTX 5070 Ti, 2.9.1 |
| attention c_v | `cv_structure.py` (`--skip_lanczos` stops after the structure step), then `cv_float64_check.py` | ≈ 8 h (30 min), 2 min | RTX 5070 Ti, 2.9.1 |
| one step on the quadratic | `direction_curvature.py` (needs `full/`; `--split` for the split) | ≈ 4 min (10 min) | RTX 5070 Ti, 2.9.1 |
| L∞ and μ∞ | `linf_smooth.py --mode full`, `linf_bounds.py --mode full` (424 products), then `mu_structure.py`, `mu_by_frequency.py`, `muinf_rows.py --mode full` at step 918 | ≈ 5.1 h + 4.3 h, then 6 + 3 + 7 min | RTX 5070 Ti, 2.9.1 |
| Adam's geometry | `direction_curvature.py`, `mu_structure.py`, `mu_by_frequency.py` at step 918, then `adam_conditioning.py` (89 products) | ≈ 63 min | RTX 5070 Ti, 2.9.1 |
| Muon's L_op | `scripts/run_opnorm.sh` with `MODE=full`, `kfac`, `nkp`, `cert`, `cert2` | ≈ 4.8 h, 42 min, 22 min, 9.0 h, 6.6 h | V100, 2.9.1 |
| Muon's L_op, K-FAC only | `MODE=cert EXTRA="--cert_factors kfac"` (4 matrices of layer 11); `LAYER=5` with `MODE=full`, `kfac`, `cert` | ≈ 4.0 h; 27 h, 4.5 h, 31 h | V100, 2.9.1 |
| layer-11 c_k and c_proj, then the four lm_head analyses above at steps 459, 1224, 153, 765, 1530 (μ at 1530 reused) | `scripts/run_geometry_sweep.sh` (download the checkpoints first: see its header) | 440 min: 24 + 32 min, then 79 min per checkpoint (70 at step 1530) | RTX 5070 Ti, 2.9.1 |
| figures | `make_figures.py` | ≈ 10 s | none |

The sweep, window study and random starts used Python 3.12 and CUDA 12.1; the `mu_block.py` and `mu_float64.py`
runs recorded no versions; the other runs used Python 3.13 and CUDA 12.8. `direction_curvature.py`,
`mu_structure.py` and `mu_by_frequency.py` take the sweep's λ_max at their step (`--lam_max`), and
`direction_curvature.py --linf` takes `linf_smooth.py`'s value. `linf_bounds.py` and `adam_conditioning.py` keep a
12.4 GB Lanczos basis on disk while they run; `linf_bounds.py` reads `linf_smooth.py`'s sign vector, which is not
in the repository.

## Open points

- Data dependence (step 1530): settled for the smoothness, since any seen vs unseen effect is at most ≈ 1.5%,
  15× below the change over training. Optional: whether that 1.5% is real or noise would need window sets
  spread over each shard rather than shifted by one window.
- λ_max over checkpoints for the lm_head block only (lower bound on the full L); single matrices of
  layer 11 (all six) at step 1530 only. Next: joint blocks (whole MLP, whole attention), other layers, embedding
  blocks.
- Muon's L_op for layer 11 at step 1530 only, without momentum. Five brackets are within 1.7–4.3×; attention c_k's
  is 11.7×, and a model diagonal in the Kronecker eigenbasis does not help it: a per-head model would be the next
  step. Other layers and checkpoints are not covered.
- Adam's geometry (side analysis) at 6 of the 10 checkpoints with an Adam state (step 0 has none); steps 306,
  612, 1071 and 1377 would take one more night with `scripts/run_geometry_sweep.sh`. The sharpness is a lower
  bound, for lm_head alone with P frozen; like μ, λ_min(G̃) has only upper bounds.
- L∞ of lm_head is bracketed within 5.5×; the best diagonal certificate (the SDP dual, within π/2 of L∞) could
  close most of it. μ∞, like μ, has only upper bounds.
- μ of lm_head and of c_v has only an upper bound. A lower bound needs a preconditioned eigensolver
  (lm_head: diagonal row blocks plus a correction for the shift directions; c_v: per-head second moments of z).
- The quadratic model is a weak predictor of the dynamics before ≈ 50–60% of training (paper, Table 1).

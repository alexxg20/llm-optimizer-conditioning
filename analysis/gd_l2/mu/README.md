# μ and κ₂ of gradient descent

Paths are relative to `analysis/`, where every command runs (`source env.sh` goes there).

## Strong convexity μ and condition number κ at step 1530

μ = λ_min(G) is the strong-convexity constant of the quadratic model, and κ = L/μ sets the linear rate of
gradient descent on it.

### μ of lm_head at step 1530 (`gd_l2/mu/results/mu_structure/step001530`)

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
- **Jacobian** (`jacobian_nullspace.py`, `gd_l2/mu/results/jacobian_nullspace/step001530`): the Jacobian J of the capped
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
  6.4 × 10⁻⁷ relative (`gd_l2/mu/superseded/logs/mu_float64_1530.txt`), far above μ, so float32 cannot resolve it; `mu_block.py`'s
  2.77 × 10⁻⁷ (971 products) is not μ. On a model of the spectrum (row weights × hidden-state eigenvalues,
  38.6M eigenvalues, minimum 4.5 × 10⁻¹⁴), float64 Lanczos without reorthogonalization is at 3.0 × 10⁻¹⁰
  after 60,000 products; extrapolating the last two points (slope −2.7 in log–log) to the model's minimum
  gives about 1.5 × 10⁶ products. ARPACK on a 2M-eigenvalue sample of the model reports a false convergence
  at 5.8 × 10⁻⁷ after 93 products with `mu_block.py`'s settings, and does not converge in 25,528 products
  with `mu_float64.py`'s settings.

### L and μ of attention c_v, layer 11, at step 1530 (`gd_l2/mu/results/last_block/step001530_L11_attn-c-v`)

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


## Files

| file | role |
|---|---|
| `gd_l2/mu/mu_structure.py` | μ of lm_head from the structure of G: full-rank certificate, row-block and identical-row bounds, Rayleigh–Ritz, shift directions |
| `gd_l2/mu/experimental/mu_by_frequency.py` | experimental: upper bounds on μ of lm_head restricted to the rows of frequent tokens (`by_frequency.json` in `results/mu_structure/stepNNNNNN`) |
| `gd_l2/mu/experimental/lanczos_feasibility.py` | experimental: Lanczos and ARPACK on a matrix with the spectrum shape of lm_head's G and a known minimum (`lanczos_feasibility.json` in `results/mu_structure/step001530`) |
| `gd_l2/mu/cv_structure.py` | L and μ of one matrix of the last block (default attention `c_v`, layer 11): operator checks, power method, per-head structure of `c_v`, Lanczos with full reorthogonalization |
| `gd_l2/mu/experimental/cv_float64_check.py` | experimental: float32 against float64 Rayleigh quotients of G along `cv_structure.py`'s flattest directions |
| `gd_l2/mu/jacobian_nullspace.py` | exact rank of the lm_head Jacobian (before the softmax) from the eigenvalues of its 768 × 768 row blocks, and its null vectors (none at step 1530) |
| `gd_l2/mu/experimental/` | the work above that the report does not use; its results and logs stay in `gd_l2/mu/results/` and `gd_l2/mu/logs/` |
| `gd_l2/mu/superseded/` | iterative eigensolvers for μ, superseded by `mu_structure.py` ([README](superseded/README.md)) |
| `gd_l2/mu/results/` | `mu_structure/stepNNNNNN` (steps 153, 459, 765, 918, 1224, 1530): μ of lm_head; `last_block/step001530_L11_attn-c-v`: L and μ of attention c_v, layer 11; `jacobian_nullspace/step001530`: rank of the lm_head Jacobian |
| `gd_l2/mu/logs/` | raw logs of the runs |

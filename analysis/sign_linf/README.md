# L∞ and μ∞: the geometry of sign descent

Paths are relative to `analysis/`, where every command runs (`source env.sh` goes there).

## ℓ∞ geometry of lm_head at step 918 (`sign_linf/results/linf_bounds/step000918`)

L∞ = max of xᵀGx over x ∈ [−1, 1]ⁿ is the smoothness constant of sign descent (steepest descent in ℓ∞),
as λ_max is for gradient descent.

- **L∞ smoothness** (`sign_linf/results/linf`): max of xᵀGx over sign vectors x ∈ {±1}ⁿ is at least 4,963 (best of
  10 restarts of sign power iteration, `linf_smooth.py --mode full`). The trivial upper bound n·λ_max is 4.5 × 10⁸;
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
| `sign_linf/results/` | `linf`: one `.json` per run of `linf_smooth.py`; `linf_bounds/step000918`: L∞ and μ∞ of lm_head |
| `sign_linf/logs/` | raw logs of the runs |

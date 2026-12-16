# Adam's geometry (side analysis)

Paths are relative to `analysis/`, where every command runs (`source env.sh` goes there).

The report does not use this analysis, so its code is in [`experimental/`](experimental/); its results and logs stay in `adam/results/` and `adam/logs/`.

## Adam's geometry of lm_head at step 918 (`adam/results/adam_conditioning/step000918`)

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


## Adam over training (lm_head, steps 153–1530)

A side analysis: Adam's geometry is not one of the three norms above. The step-918 analyses of lm_head (μ and κ₂, one step on the quadratic with `--split`, Adam's geometry) at five
more checkpoints, with the same data and settings (`scripts/run_geometry_sweep.sh`; `gd_l2/mu/results/mu_structure/stepNNNNNN`,
`one_step/results/direction_curvature/stepNNNNNN_*.json`, `adam/results/adam_conditioning/stepNNNNNN`). lr is the learning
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

## Files

| file | role |
|---|---|
| `adam/experimental/adam_conditioning.py` | λ_max, μ and κ of lm_head in Adam's geometry, P^-½ G P^-½ with P Adam's denominator: Lanczos, row blocks, identical rows, per target count, ε = 0 |
| `adam/results/adam_conditioning/stepNNNNNN` | (steps 153, 459, 765, 918, 1224, 1530): lm_head in Adam's geometry |
| `adam/logs/` | raw logs of the runs |

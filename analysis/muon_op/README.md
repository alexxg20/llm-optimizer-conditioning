# L_op: the geometry of Muon

Paths are relative to `analysis/`, where every command runs (`source env.sh` goes there).

## Muon at step 1530 (the six Muon matrices of layer 11)

Muon's step without momentum is −η s polar(g) (s = max(1, m/n)^½), so its norm is the operator norm ‖D‖_op =
σ_max(D) (ℓ2 → ℓ2), and its smoothness constant is L_op = max ⟨D, GD⟩ over ‖D‖_op ≤ 1 (in Muon's RMS units,
s² L_op). The ball is not an ellipsoid, so L_op is not an eigenvalue: λ_max ≤ L_op ≤ min(m, n) λ_max, and we
bracket it. Same G and windows as for λ_max (validation, 128 windows × 4,096 tokens), one product = JVP + VJP through
block 11, final norm and lm_head from cached inputs, float32, 41–49 s on the V100. Everything is in
`opnorm_bounds.py`, one `--mode` per phase (`muon_op/run_opnorm.sh`).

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
  matrix (`muon_op/run_opnorm.sh` with `EXTRA="--cert_factors kfac"`, results in `cert_kfac.json`), no refit and
  no Phase 3b; for c_v and attention c_proj of layer 11 Phase 3 had already chosen K-FAC. Layer 5 (`LAYER=5`) runs Phases 1, 2 and 3 on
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

- Logs: `muon_op/logs/opnorm_{full,kfac,nkp,cert,cert2,cert_kfac}_1530.txt` (layer 11) and
  `muon_op/logs/opnorm_{full,kfac,cert}_L5_1530.txt` (layer 5). Results
  (`muon_op/results/opnorm/step001530_L<layer>_<matrix>/`: `full.json`, `kfac.json`, `nkp.json`, `cert.json`,
  `cert_kfac.json`, `cert2.json`; `small.json` for the two step-size checks, `synthetic.json` for the CPU tests) are in
  the repository; the `.npy` arrays (top eigenvectors, maximisers) are not (`.gitignore`).

## Muon on the unembedding (a counterfactual; `--mode lmhead`)

This run trains lm_head (50,304 × 768) with Adam, not Muon. `muon_op/run_lmhead.sh` asks what Muon's geometry would
give there, on the same block, checkpoint, windows and gradient as GD and sign descent (Adam without averaging), at
step 918 (where sign descent was compared with GD) and 1530.

- **Lower bound on L_op**: polar ascent from the top eigenvector, polar(g) and 2 random starts.
- **Rigorous upper bound** (no eigensolver): per token uᵀH_t u ≤ min(max_k p_tk, ½)‖u‖² (H_t ⪯ diag(p_t), and
  Popoviciu's inequality bounds the variance of a unit vector by ½), and the soft cap's slope is at most 1, so
  G ⪯ I ⊗ A_c with A_c = mean c_t h_t h_tᵀ and **L_op ≤ tr(A_c)**: one pass over the tokens.
- **Probabilistic upper bound**: a Lanczos certificate as in `--mode cert`, on I ⊗ A_c or on (diag(b) + d) ⊗ (A + d),
  b_k = mean p_tk (1 − T_tk²)², A = mean h_t h_tᵀ, at the best of a scout; Kuczyński–Woźniakowski, probability ≥ 99.9%.
- **Comparison**: the guaranteed one-step decrease ‖g‖²/(2L) in each geometry's dual norm (GD: Frobenius, λ_max;
  sign: ℓ1, L∞ from `sign_linf`; Muon: nuclear, L_op) over the brackets, and the best one-step decrease along g,
  sign(g) and polar(g). The script prints whether Muon's guarantee is below or above sign descent's over both
  brackets, or that they overlap.
- Checks: the CPU tests of the bound and the certificate on explicit lm_head operators (`--mode lmhead_check`,
  all pass), product symmetry and `<X, GX>` against `prox_hvp.lmhead_quadratic_forms`, λ_max against the
  `gd_l2/L` sweep, the gradient against central differences, and the whitened operator at the best Q.
- What it does and does not show: one step on the quadratic model at one checkpoint. A lower guarantee for Muon here
  is evidence about the geometry, consistent with Muon's authors keeping Adam for the embedding and the output
  layer; it is not a training comparison.
- **Results** (`muon_op/logs/opnorm_lmhead.txt`, `muon_op/results/opnorm/step00{0918,1530}_lm-head/lmhead.json`;
  128 windows × 4,096 validation tokens; all checks pass). The diagonal models scored worse than I ⊗ A_c at every
  damping in the scout at both steps, so the certificate is on I ⊗ A_c.

  | step | λ_max | L_op lower | L_op upper (99.9%) | tr(A_c) (rigorous) | ρ_M | L_op/λ_max | Muon/GD, guaranteed | Muon/GD, best step | sign/GD, best step |
  |---|---|---|---|---|---|---|---|---|---|
  | 918 | 11.706 | 14.745 | 72.77 | 229.8 | ≤ 0.3167 | 1.26–6.22 | 1.26–6.23 | 5.61 | 86.5 |
  | 1530 | 10.156 | 13.044 | 65.26 | 238.2 | ≤ 0.2740 | 1.28–6.43 | 6.9–34.6 | 32.3 | 491 |

  Muon's guaranteed decrease is below sign descent's over both brackets at both steps, also with the rigorous upper
  bounds (Muon/sign ≤ 0.28 at 918 and ≤ 0.17 at 1530), and its best step is 0.065–0.066 of sign descent's. Runtime on
  the V100: 3.6 h at step 918, 1.9 h at step 1530. `lmhead_synthetic.json`: the CPU tests (`--mode lmhead_check`).
  The `.npy` arrays and `factors.npz` stay on the cluster (`factors.npz` is recomputed in one pass).

## Files

| file | role |
|---|---|
| `muon_op/opnorm_bounds.py` | Muon's smoothness L_op of the matrices of one block (`--layer`, default 11): synthetic tests, lower bounds by polar ascent (`full`), K-FAC and refit Kronecker models (`kfac`, `nkp`), upper bounds by Kronecker (`cert`) and eigenbasis-diagonal (`cert2`) certificates; the unembedding (`lmhead`, `lmhead_check`) |
| `muon_op/run_lmhead.sh` | `--mode lmhead` at steps 918 and 1530 (`SMOKE=1`: a few-minute test on 2 windows); launch lines in its header |
| `muon_op/run_opnorm.sh` | runs one phase (`MODE=full`, `kfac`, `nkp`, `cert`, `cert2`) for the six matrices of a block (`LAYER`, default 11; `EXTRA` passes further arguments); launch lines in its header |
| `muon_op/logs/` | logs of every phase, layers 11 and 5, and of the unembedding (`opnorm_lmhead.txt`) |
| `muon_op/results/opnorm/` | results: `step001530_L<layer>_<matrix>/` (layers 11 and 5), `step00{0918,1530}_lm-head/lmhead.json`, CPU tests |

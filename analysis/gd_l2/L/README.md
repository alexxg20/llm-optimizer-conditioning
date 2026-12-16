# L of gradient descent: λ_max of the Gauss–Newton matrix

Paths are relative to `analysis/`, where every command runs (`source env.sh` goes there).

## Smoothness L of gradient descent over training (lm_head block, FineWeb-10B validation, 128 windows × 4,096 tokens)

| step | 0 | 153 | 306 | 459 | 612 | 765 | 918 | 1071 | 1224 | 1377 | 1530 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| λ_max | 0.0006 | 8.87 | 11.39 | 11.78 | 12.79 | **13.07** | 11.71 | 10.80 | 10.89 | 10.52 | 10.16 |

Curvature rises during the first half of training (progressive sharpening), peaks at 50% and decreases
afterwards. Step 0 is degenerate (lm_head is zero-initialized, so predictions are uniform).

How we know the numbers are reliable:
- **Number of windows** (`gd_l2/L/results/W_study_918`): at step 918, λ_max settles from W = 16 on
  (11.71–11.88, sampling noise ≈ ±1%); W = 128 (one optimizer step of tokens) is used for the sweep.
- **Warm starts** (`gd_l2/L/results/warm_check`, and seed 1 in `W_study_918`): independent random starts at
  steps 765, 918 and 1530 reproduce the warm-started values exactly (13.0665, 11.7062, 10.1562).
- **Pipeline checks** (development runs, not included here): two random starts agree, and the cached
  lm_head path matches the full-model computation.

Each run in `gd_l2/L/results/<experiment>/` has a `.json` with its settings, window positions and full convergence
history; `summary.csv` and the overview plots summarise each experiment; `gd_l2/L/results/index.csv` lists all runs.

### Data dependence at step 1530 (lm_head, `gd_l2/L/results/data_*`)

λ_max on text the model has and has not trained on, same settings as the sweep (128 windows × 4,096 tokens,
`gd_l2/L/run_data.sh`). Training read the shards in order, ≈ 190.7 steps per shard, so train01 was read at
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

### Sampling error on disjoint window sets (`gd_l2/L/run_sampling.sh`, `gd_l2/L/logs/run_sampling.txt`)

`--set 1` above is not an independent sample (it shares half its tokens with set 0), so the sampling error is
measured again with `run_power.py --K 4`: set j moves every window by j/4 of the spacing between windows
(≈ 787,000 tokens), so the four sets of the validation shard share no token. Set 0 is the usual batch
(128 windows); sets 1–3 drop the last window, which would run past the end of the shard (127 windows).
Layer 11 uses `gd_l2/mu/cv_structure.py --set j --K 4 --skip_lanczos`; its set 0 is `gd_l2/L/results/groups`.

| block | step | set 0 | set 1 | set 2 | set 3 | sd / mean |
|---|---|---|---|---|---|---|
| lm_head | 1530 | 10.156 | 10.296 | 9.954 | 10.365 | 1.8% |
| lm_head | 765 | 13.067 | 13.293 | 12.854 | 13.353 | 1.7% |
| `attn.c_q` | 1530 | 0.08310 | 0.08548 | 0.08237 | 0.08591 | 2.1% |
| `attn.c_v` | 1530 | 1.788 × 10⁻³ | 1.774 × 10⁻³ | 1.740 × 10⁻³ | 1.711 × 10⁻³ | 2.0% |
| `mlp.c_fc` | 1530 | 0.4955 | 0.4695 | 0.4677 | 0.4553 | 3.6% |
| `mlp.c_proj` | 1530 | 0.2799 | 0.2766 | 0.2819 | 0.2757 | 1.0% |

- **L(1530) = 10.16 ± 0.18** (sampling error σ_s ≈ 1.8% for lm_head, pooled over both steps; 1–4% for layer 11).
  The six shards above (set 0) spread by 1.0%, no more than one shard's sets: the text adds nothing detectable.
- **The fall over training does not depend on the batch**: 22.27%, 22.55%, 22.56%, 22.37% on the four sets
  (22.44% ± 0.14 points). A batch moves λ_max by the same percentage at steps 765 and 1530, so it cancels in
  the ratio.
- **The order of the blocks is the same on every set**; ratios to lm_head 20.5–22.8 (`mlp.c_fc`) to
  5,680–6,060 (`attn.c_v`).
- Set 0 reproduces 10.1562 and 13.0665 exactly; set 2 is the midpoint shift used by an earlier test and
  reproduces it to 9 × 10⁻⁵. All runs converge (relative residual < 10⁻³ in 15–44 products).

### L of single matrices of layer 11 at step 1530 (`gd_l2/L/results/groups`)

λ_max of G restricted to one weight matrix of the last block, validation data, 128 windows × 4,096 tokens
(`gd_l2/L/run_groups.sh`: `gd_l2/mu/cv_structure.py --skip_lanczos`, cached block inputs).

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
`opnorm_bounds.py --mode full` (`muon_op/README.md`; 0.02174 and 0.01251).

- Each value is a lower bound on L of the full model; lm_head's is 20× above every matrix of layer 11, so
  of these blocks it caps the step size of plain GD (η < 2/L ≤ 0.197). With that one step size the other blocks sit 20× to
  5,700× below their own stability limit: curvature differs by almost four orders of magnitude between
  blocks, the setting where per-block step sizes (Adam, Muon) help.
- The small values follow the architecture: q and k pass through QK-norm (the output does not change with
  their scale), and v is averaged by attention and mixed with the value embeddings (see the c_v section in `gd_l2/mu/README.md`).
- Checks: the cached product equals the full-model one exactly (2 windows × 1,024 tokens), symmetry error
  ≤ 1.5 × 10⁻⁶, float32 vs float64 ≤ 1.9 × 10⁻⁶; power method converged (relative residual < 10⁻³) in
  17–42 products, 30–50 s per product on the V100 (c_k and c_proj, run later by `scripts/run_geometry_sweep.sh`:
  64 and 44 s per product on the RTX 5070 Ti). c_v reproduces 1.7883 × 10⁻³ from `gd_l2/mu/results/last_block`.
- Not covered: joint blocks (all of the MLP or attention at once, whose λ_max can exceed the largest single
  matrix), other layers (no cached path; `run_power.py --params` runs the full model per window).


## Files

| file | role |
|---|---|
| `gd_l2/L/run_power.py` | driver for one checkpoint: data windows, parameter block, results + `gd_l2/L/results/index.csv` |
| `gd_l2/L/compare.py` | tables and plots of one experiment from the index |
| `gd_l2/L/run_all.sh` | the sweep over all 11 checkpoints |
| `gd_l2/L/run_resume.sh` | resume the sweep |
| `gd_l2/L/experimental/run_wstudy.sh` | window study (experimental: not used in the report; results in `gd_l2/L/results/W_study_918/`, log `gd_l2/L/logs/logs_wstudy.txt`) |
| `gd_l2/L/run_check_now.sh` | random-start checks |
| `gd_l2/L/run_data.sh` | seen vs unseen data |
| `gd_l2/L/run_groups.sh` | single matrices of layer 11 |
| `gd_l2/L/run_sampling.sh` | sampling error on 4 disjoint window sets (lm_head at 765 and 1530, layer 11 at 1530) |
| `gd_l2/L/results/<experiment>/` | `checkpoints` (main sweep), `W_study_918` (number of windows), `warm_check` (random starts): one `.json` per run, `summary.csv`, overview plots; `data_<source>` (`val`, `train01`, `train06`, `train08`, `train10`, `train11`): one `.json` per run at step 1530; `groups/step001530_L11_<matrix>`: L of one layer-11 matrix; `sampling_val` and `sampling_L11/step001530_L11_<matrix>_set<j>of4`: the disjoint window sets |
| `gd_l2/L/results/index.csv` | one row per run, all experiments |
| `gd_l2/L/logs/` | raw logs of the runs |

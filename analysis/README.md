# Optimizer conditioning in nanoGPT: curvature of the local quadratic model

We measure the conditioning of the loss landscape along a single training run of a modded-nanogpt
model, starting with the **smoothness constant of gradient descent**: the largest eigenvalue of the
Gauss–Newton matrix G, i.e. the Hessian of the *prox* loss (cross-entropy of the network linearized at
a checkpoint) from

> A. Meterez, P. A. Nair, D. Morwani, C. Pehlevan, S. Kakade, A. Damian,
> **A Defense of the Quadratic Model**, 2026. Paper: https://arxiv.org/pdf/2607.21716

Gradient descent on the local quadratic is stable iff η < 2/λ_max.

**The report and the `experimental/` folders.** The code in this folder supports the report. Work that the
report does not use is kept apart, in `experimental/` subfolders: so far `gd_l2/L/experimental/`,
`gd_l2/mu/experimental/`, `adam/experimental/` and `muon_op/experimental/`. It runs as the rest does, and its
results and logs stay in the `results/` and `logs/` folders next to it (in `muon_op/experimental/`, in its own
`results/` and `logs/`), but the report does not rest on it.

The model and checkpoints come from our single-GPU reproduction of modded-nanogpt record #14,
published on Hugging Face: `epfl-optimizer-conditioning/modded-nanogpt-1gpu` (625.8M parameters,
1,530 steps × 524,288 tokens, checkpoints every 153 steps).

## Checking the code without a GPU

The tests need neither a GPU, nor PyTorch, nor the checkpoints. From `analysis/`, with Python 3.13:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt                    # torch is not needed for these steps
python -m pytest                                   # 104 tests, about 15 s on a laptop CPU
python -m figures.make_figures --out /tmp/figures  # the six figures, from the results in the repository
ruff check .                                       # correctness lint (pyflakes rules)
```

- `tests/test_numerics.py`: the numerical claims behind the results, on small matrices with known answers. The
  power method and Lanczos find λ_max, and θ/(1 − ε) bounds it (ε = 0.0103 for the lm_head runs). Sign ascent
  never decreases and stops at a fixed point. Every diagonal certificate, and the structural one of the
  unembedding, bounds the exact maximum over all sign vectors. The Kronecker certificate bounds the exact L_op.
- `tests/test_self_checks.py`: the self-test of `sign_linf.muinf_rows --mode small` and the figures, run as a user
  would run them.
- `tests/test_results.py`: the committed results are complete and consistent: every λ_max run listed exists and
  converged, lower bounds are below upper bounds, and derived numbers follow from the stored inputs.

GitHub Actions runs these commands, and the pretraining tests, on every push
([`.github/workflows/tests.yml`](../.github/workflows/tests.yml)). From the repository's root, `python -m pytest`
runs both test suites (the pretraining ones only where PyTorch is installed).

The GPU computations themselves need the checkpoints and hours: see [Running](#running).

## Layout

One folder per geometry, each with its code, `results/`, `logs/` and a README with the results in detail.
Every script runs from `analysis/` as a module: `python -m <folder>.<script>` (e.g. `python -m sign_linf.linf_bounds`).

| folder | contents |
|---|---|
| [`gd_l2/`](gd_l2/README.md) | gradient descent (ℓ2): [`L/`](gd_l2/L/README.md) λ_max of G (lm_head over training, data dependence, layer-11 matrices); [`mu/`](gd_l2/mu/README.md) μ and κ₂ (lm_head, attention c_v) |
| [`sign_linf/`](sign_linf/README.md) | sign descent (ℓ∞): L∞ and μ∞ of lm_head, L∞ of the six layer-11 matrices |
| [`muon_op/`](muon_op/README.md) | Muon (operator norm): L_op of the matrices of layers 11 and 5 and of the unembedding; `muon_op/experimental/`: attempts not used in the report |
| [`adam/`](adam/README.md) | Adam's geometry P^-½ G P^-½ (side analysis, all in `adam/experimental/`), at step 918 and over training |
| [`one_step/`](one_step/README.md) | one step of GD, sign descent and Adam on the quadratic model |
| [`common/`](common/README.md) | model, checkpoint loading, G·v products, eigensolvers |
| [`checks/`](checks/README.md) | correctness checks of the products and checkpoints |
| [`data/`](data/README.md) | FineWeb shard downloads |
| [`figures/`](figures/README.md) | the figures below and the script that makes them |
| [`scripts/`](scripts/README.md) | `run_geometry_sweep.sh`, which runs analyses of several folders in one night |
| `env.sh`, `requirements.txt` | environment: venv, paths of weights and shards (`$W8`, `$D10`, `$VAL10`), pinned packages |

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
  settled. At step 1530, 6,328 ≤ L∞ ≤ 29,480 (within 4.7×, L∞/λ_max between 623 and 2,903) and κ∞ ≥ 7.54 × 10¹⁶.
  For the six layer-11 matrices at step 1530, L∞ is bracketed within 1.55× (attention c_proj) to 21× (c_v), the
  upper bounds with probability ≥ 99.8% each, and even the lower bounds are 0.25–47% of the trivial n·λ_max, against
  at most 0.0069% for lm_head (its probabilistic bound 26,892). With the step-1530 gradient, sign descent's
  guaranteed one-step decrease is 0.10–13.4× that of GD; given the upper bounds (probability ≥ 99.8% each), it is
  larger only for mlp.c_fc and mlp.c_proj, and smaller than Muon's for attention c_proj and mlp.c_proj. The
  large ℓ∞ gain is specific to lm_head (at least 208× GD's at step 1530).
- **Muon's smoothness** (step 1530, the six Muon matrices of layer 11): L_op = max ⟨D, GD⟩ over ‖D‖_op ≤ 1 is
  bracketed within 2.34× (c_q) to 5.75× (mlp.c_proj), 12.3× for attention c_k (upper bounds from a damped K-FAC
  certificate, probability ≥ 99.9% each), and is at least 1.25–2.7× λ_max, far below the trivial 768 λ_max. For
  the step-1530 gradient, Muon's guaranteed one-step decrease is at least 1.3× (c_v) to 14× (attention c_proj) that
  of GD. An experimental refit of the certificate (`muon_op/experimental/`, not in the report) narrows the brackets
  to 1.70–4.34×, 11.7× for c_k.
- **Adam's geometry** (lm_head, 6 checkpoints; Adam is not one of the three norms, it rescales GD's): in Adam's
  coordinates κ̃ ≥ 3.6 × 10⁸ to 4.0 × 10¹⁰, against κ₂ ≥ 9.1 × 10¹¹ to 6.9 × 10¹⁴ at the same checkpoints; both
  are lower bounds, so κ̃ < κ₂ is not proven. While lr = 0.008 (steps 153–918) the sharpness in Adam's
  coordinates is at 62–109% of Adam's stability threshold with momentum.
- **One step on the quadratic** (lm_head, steps 153–1530): with the best step size, Adam lowers the quadratic
  74–331× more than GD (at step 918, sign descent and Adam 80–104×). GD's decrease comes mostly from the rows of
  frequent tokens until step 918, Adam's and sign descent's from the rows of tokens seen 1–9 times.

### Where each finding comes from

Every run below is launched from `analysis/` (full commands and times in [Running](#running)); the result files and
logs are in the repository unless marked. "Test" names the test in `tests/` that checks the committed files.

| finding | run | results | log | test |
|---|---|---|---|---|
| λ_max over training (13.07 at step 765, 10.16 at 1530) | `gd_l2/L/run_all.sh` | `gd_l2/L/results/checkpoints/summary.csv` | `gd_l2/L/logs/logs_checkpoints.txt`, `logs_checkpoints_4.txt` | `test_results` |
| number of windows (±1.5% from W = 16 on) | `gd_l2/L/experimental/run_wstudy.sh` | `gd_l2/L/results/W_study_918/` | `gd_l2/L/logs/logs_wstudy.txt` | `test_results` |
| random starts (same value) | `gd_l2/L/run_check_now.sh` (steps 765, 1530); one `gd_l2.L.run_power --seed 1` run at step 918 | `gd_l2/L/results/warm_check/` | `gd_l2/L/logs/logs_w128_random.txt`, `logs_warm_check.txt` | `test_results` |
| evaluation data (10.01–10.50 at step 1530) | `gd_l2/L/run_data.sh` | `gd_l2/L/results/data_*/` | `gd_l2/L/logs/run_data_1530.txt` | `test_results` |
| sampling error of λ_max (±1.8% for lm_head, 1–4% for layer 11; 4 disjoint window sets) | `gd_l2/L/run_sampling.sh` | `gd_l2/L/results/sampling_val/`, `gd_l2/L/results/sampling_L11/` | `gd_l2/L/logs/run_sampling.txt` | |
| lm_head caps GD's step (the six layer-11 matrices) | `gd_l2/L/run_groups.sh`; c_k and c_proj by `scripts/run_geometry_sweep.sh` | `gd_l2/L/results/groups/` | `gd_l2/L/logs/run_groups.txt`, `cv_structure_1530_attn-c-{k,proj}.txt` | |
| μ and κ₂ of lm_head over training | `gd_l2.mu.mu_structure`, `gd_l2.mu.experimental.mu_by_frequency` | `gd_l2/mu/results/mu_structure/stepNNNNNN/` | `gd_l2/mu/logs/mu_structure_*.txt`, `mu_by_frequency_*.txt` | |
| G of lm_head is full rank | `gd_l2.mu.jacobian_nullspace` | `gd_l2/mu/results/jacobian_nullspace/step001530/` | `gd_l2/mu/logs/jacobian_nullspace_1530.txt` | |
| κ ≥ 7.1 × 10⁶ for attention c_v | `gd_l2.mu.cv_structure`, `gd_l2.mu.experimental.cv_float64_check` | `gd_l2/mu/results/last_block/step001530_L11_attn-c-v/` | `gd_l2/mu/logs/cv_structure_1530.txt`, `cv_float64_check_1530.txt` | |
| no eigensolver resolves μ (6.4 × 10⁻⁷; ~10⁶ products) | `gd_l2.mu.superseded.mu_float64`; `gd_l2.mu.experimental.lanczos_feasibility` | `gd_l2/mu/results/mu_structure/step001530/lanczos_feasibility.json` | `gd_l2/mu/superseded/logs/mu_float64_1530.txt`, `gd_l2/mu/logs/lanczos_feasibility_1530.txt` | |
| L∞ at step 918: [4,963, 28,974] | `sign_linf.linf_smooth --mode full`, then `sign_linf.linf_bounds --mode full` | `sign_linf/results/linf/`, `sign_linf/results/linf_bounds/step000918/linf_bounds.json` | `sign_linf/logs/linf_full_918.txt`, `linf_bounds_918.txt` | `test_results` |
| κ∞ ≥ 7.0 × 10¹⁶ at step 918 | `sign_linf.muinf_rows --mode full` | `sign_linf/results/linf_bounds/step000918/muinf_rows.json` | `sign_linf/logs/muinf_rows_918.txt` | |
| L∞ at step 1530: [6,328, 29,480] | `sign_linf.linf_smooth --mode full`, then `sign_linf.linf_bounds --mode full` | `sign_linf/results/linf/full_lm_head_20261211-175028.json`, `sign_linf/results/linf_bounds/step001530/linf_bounds.json` | `sign_linf/logs/linf_full_1530.txt`, `linf_bounds_1530.txt` | `test_results` |
| κ∞ ≥ 7.54 × 10¹⁶ at step 1530 | `sign_linf.muinf_rows --mode full` | `sign_linf/results/linf_bounds/step001530/muinf_rows.json` | `sign_linf/logs/muinf_rows_1530.txt` | |
| L∞ of the six layer-11 matrices at step 1530 (c_q: [245.9, 3,188]) and sign descent's guarantee against GD's | `PARAM=<matrix> sbatch --qos=academic sign_linf/run_linf_block.sbatch` (`PARAM` the full name, e.g. `attn.c_k.weight`) (`sign_linf.linf_block --mode small`, then `--mode full`); c_q's gradient from a short `--mode full` run | `sign_linf/results/linf_block/step001530_L11_*/`; `step001530_L11_attn-c-q/gradient_check.json` | `sign_linf/logs/linf_block_5337483.txt`, `linf_block_5342458.txt` to `linf_block_5342462.txt`, `linf_gradcheck_5342487.txt` | `test_results` |
| Muon's L_op, layers 11 and 5 | `muon_op/run_opnorm.sh` (`MODE=full`, `kfac`, `cert`; `LAYER=5`) | `muon_op/results/opnorm/step001530_L<layer>_<matrix>/` | `muon_op/logs/opnorm_*_1530.txt` | |
| Muon's L_op of the unembedding: [13.04, 65.26] at step 1530, [14.74, 72.77] at 918 | `muon_op/run_lmhead.sh` | `muon_op/results/opnorm/step00{0918,1530}_lm-head/lmhead.json` | `muon_op/logs/opnorm_lmhead.txt` | |
| Adam's geometry (κ̃, sharpness) | `adam.experimental.adam_conditioning` | `adam/results/adam_conditioning/stepNNNNNN/` | `adam/logs/adam_conditioning_*.txt` | |
| one step on the quadratic (74–331×) | `one_step.direction_curvature` | `one_step/results/direction_curvature/` | `one_step/logs/direction_curvature_*.txt` | `test_results` |
| the six figures | `figures.make_figures` | `figures/*.png` | | `test_self_checks` |

## Figures

Made by `figures/make_figures.py` from the results below (`figures/*.png`, and `.pdf` for print); it skips checkpoints
without results, so rerunning it after new runs updates them.

![λ_max of lm_head over training](figures/fig1_smoothness_over_training.png)
![λ_max of lm_head and of single layer-11 matrices at step 1530](figures/fig2_curvature_by_block.png)
![Lower bounds on κ at step 918 for gradient descent, sign descent and Adam](figures/fig3_condition_numbers_step918.png)
![Share of the one-step decrease by token frequency at step 918](figures/fig4_who_learns_what_step918.png)
![Adam's sharpness on lm_head against its stability thresholds over training](figures/fig5_adam_stability_over_training.png)
![Lower bounds on κ₂ and on Adam's κ̃ over training](figures/fig6_condition_numbers_over_training.png)

## How it works

For each checkpoint θ_ref and token window, G·v = Jᵀ H_ℓ J v is computed without forming J:
a JVP (forward mode) gives J v, the softmax Hessian gives u = (p ⊙ Jv − p (pᵀJv)) / S, and a VJP
(reverse mode) gives Jᵀ u. Products are averaged over windows and fed to a power method
(stop when ‖Gv − λv‖/λ < 1e-3, at least 15 iterations, warm start from the previous checkpoint).

The full 626M-parameter space does not fit on our 9.3 GiB V100, so `--params` selects a parameter
block (regular expression on parameter names); all other parameters stay frozen. λ_max of a block is a
lower bound on λ_max of the full G. For `lm_head`, hidden states are cached once per window (exact).

## Not in the repository

Eigenvectors (`*_eigvec.npy`, 154 MB each), `cv_structure.py`'s Ritz vector (`ritz_vector.npy`; without it
`cv_float64_check.py` skips that direction), the best sign vectors (`signs_*.npy`, `best_signs.npy`, 39 MB each;
`linf_bounds.py` and `muinf_rows.py` read them), `adam_conditioning.py`'s Ritz vector (`ritz_vector.npy`), data
shards and model weights are not in the repository. The sign vectors of the L∞ runs at steps 918 and 1530 are
on Hugging Face, at their paths under `analysis/` (the layer-11 runs' `best_signs.npy`, 0.6 and 2.4 MB, are not); from the clone's root:

```bash
hf download epfl-optimizer-conditioning/modded-nanogpt-1gpu --include "analysis/sign_linf/*" --local-dir .
```

## External code

`common/gpt_model.py` is the model part of modded-nanogpt's `train_gpt2.py`
([KellerJordan/modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt), MIT license, its text in
[`../pretraining/upstream/LICENSE`](../pretraining/upstream/LICENSE), record #14, the commit pinned in
`../pretraining/upstream/SOURCE.txt`), with explicit attention instead of `flex_attention` so that forward-mode
differentiation works through it; its header lists every change. `data/cached_fineweb100B.py` is
adapted from the same repository's FineWeb downloader. Everything else in `analysis/` is ours. Libraries: PyTorch,
NumPy, SciPy, pandas, matplotlib, safetensors and huggingface-hub (`requirements.txt`).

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
python -m data.download_shards 1 2 10 11         # validation shard + some training shards -> fineweb10B/
hf download epfl-optimizer-conditioning/modded-nanogpt-1gpu \
    weights/model_step000918.safetensors --local-dir .   # -> weights/ (public: no login needed)
hf download epfl-optimizer-conditioning/modded-nanogpt-1gpu \
    full/ckpt_step000918.pt --local-dir .   # with optimizer state: direction_curvature.py, adam_conditioning.py
# all 11 checkpoints (~15.4 GiB), needed by gd_l2/L/run_all.sh:
#   hf download epfl-optimizer-conditioning/modded-nanogpt-1gpu --include "weights/*" --local-dir .
python -m gd_l2.L.run_power --ckpt $W8/model_step000918.safetensors --step 918 --shard $VAL10 \
    --S 4096 --W 128 --params lm_head --exp my_test
python -m gd_l2.L.compare --exp my_test --x step
python -m sign_linf.linf_smooth --ckpt $W8/model_step000918.safetensors --step 918 --shard $VAL10 \
    --block lm_head --mode small
setsid nohup bash gd_l2/L/run_all.sh > gd_l2/L/logs/run_all.txt 2>&1 < /dev/null &   # full sweep, ~4 h
python -m data.download_shards 1 6 8 10 11       # for run_data.sh
INIT_DIR=gd_l2/L/results/checkpoints STEPS=1530 setsid nohup bash gd_l2/L/run_data.sh \
    > gd_l2/L/logs/run_data_1530.txt 2>&1 < /dev/null &                                 # data dependence, ~85 min
setsid nohup bash gd_l2/L/run_groups.sh > gd_l2/L/logs/run_groups.txt 2>&1 < /dev/null & # layer-11 matrices, ~75 min
MODE=full setsid nohup bash muon_op/run_opnorm.sh > muon_op/logs/opnorm_full_1530.txt 2>&1 < /dev/null &
                                    # Muon's L_op; then MODE=kfac, cert (launch lines in the script's header)
```

`run_groups.sh` waits until no other experiment runs, so it can be queued behind `run_data.sh`; `INIT_DIR`
points at the sweep's `*_eigvec.npy` (not in the repository) for warm starts, otherwise runs start at random.

- `source <clone>/analysis/env.sh` works from any directory. To keep weights, shards or a venv
  elsewhere, set `VENV`, `W8`, `D10` or `VAL10` in `analysis/env.local.sh` (gitignored), e.g.
  `W8=/scratch/weights`, and download there (`--local-dir /scratch` for `hf download`).
- Without the Gnoto image, create the venv without `--system-site-packages` and install PyTorch first:
  `.venv/bin/pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128`.
- `checks/val_check.py` reads the FineWeb-100B validation shard: `python -m data.cached_fineweb100B 0`.

What each result needs, how long it ran and where:

| result | run, in order | time | GPU, PyTorch |
|---|---|---|---|
| λ_max over checkpoints, windows, random starts | `gd_l2/L/run_all.sh`, `experimental/run_wstudy.sh`, `run_check_now.sh`; the step-918 random start is one `run_power.py --seed 1` run (`gd_l2/L/logs/logs_w128_random.txt`) | ≈ 4 h (sweep) | V100, 2.5.1 |
| data dependence | `gd_l2/L/run_data.sh` | ≈ 85 min | V100, 2.9.1 |
| layer-11 matrices | `gd_l2/L/run_groups.sh` | ≈ 75 min | V100, 2.9.1 |
| μ of lm_head | `mu_structure.py` (writes `spectrum.npz`), then `experimental/mu_by_frequency.py`, `experimental/lanczos_feasibility.py` | ≈ 7 + 3 + 28 min | RTX 5070 Ti, 2.9.1 |
| μ by iterative eigensolvers (superseded) | `mu_block.py` (971 products); `mu_float64.py` (stopped after 230) | ≈ 7 h (`mu_block.py`) | V100, not recorded |
| Jacobian rank | `jacobian_nullspace.py` | ≈ 76 min | RTX 5070 Ti, 2.9.1 |
| attention c_v | `cv_structure.py` (`--skip_lanczos` stops after the structure step), then `experimental/cv_float64_check.py` | ≈ 8 h (30 min), 2 min | RTX 5070 Ti, 2.9.1 |
| one step on the quadratic | `direction_curvature.py` (needs `full/`; `--split` for the split) | ≈ 4 min (10 min) | RTX 5070 Ti, 2.9.1 |
| L∞ and μ∞ | `linf_smooth.py --mode full`, `linf_bounds.py --mode full` (424 products), then `mu_structure.py`, `experimental/mu_by_frequency.py`, `muinf_rows.py --mode full` at step 918 | ≈ 5.1 h + 4.3 h, then 6 + 3 + 7 min | RTX 5070 Ti, 2.9.1 |
| L∞ and μ∞ at step 1530 | `linf_smooth.py --mode full`, `linf_bounds.py --mode full` (417 products), then `muinf_rows.py --mode full` | ≈ 5.4 h + 4.2 h, then 7 min | RTX 5070 Ti, 2.9.1 |
| L∞ of the six layer-11 matrices at step 1530 | `sign_linf/run_linf_block.sbatch` per matrix, in parallel (`linf_block.py --mode small`, then `--mode full`: 501–1,039 products) | ≈ 1 min, then 2.9–5.2 h per matrix | L40S (SCITAS Kuma), 2.9.1 |
| Adam's geometry | `direction_curvature.py`, `mu_structure.py`, `experimental/mu_by_frequency.py` at step 918, then `adam/experimental/adam_conditioning.py` (89 products) | ≈ 63 min | RTX 5070 Ti, 2.9.1 |
| Muon's L_op, layer 11 | `muon_op/run_opnorm.sh` with `MODE=full`, `kfac`, `cert` (c_q, c_k, c_fc, mlp.c_proj; then c_v and attention c_proj) | ≈ 4.8 h, 42 min, 4.0 h + 2.7 h | V100, 2.9.1 |
| Muon's L_op, layer 5 | `LAYER=5` with `MODE=full`, `kfac`, `cert` | ≈ 27 h, 4.5 h, 31 h | V100, 2.9.1 |
| Muon's L_op of the unembedding | `muon_op/run_lmhead.sh` (steps 918 and 1530) | ≈ 3.6 h + 1.9 h | V100, 2.9.1 |
| Muon's L_op, experimental (not in the report) | `MODE=nkp`, `cert_auto`, `cert2` | ≈ 22 min, 9.0 h, 6.6 h | V100, 2.9.1 |
| layer-11 c_k and c_proj, then the four lm_head analyses above at steps 459, 1224, 153, 765, 1530 (μ at 1530 reused) | `scripts/run_geometry_sweep.sh` (download the checkpoints first: see its header) | 440 min: 24 + 32 min, then 79 min per checkpoint (70 at step 1530) | RTX 5070 Ti, 2.9.1 |
| figures | `make_figures.py` | ≈ 10 s | none |

The sweep, window study and random starts used Python 3.12 and CUDA 12.1; the `mu_block.py` and `mu_float64.py`
runs recorded no versions; the other runs used Python 3.13 and CUDA 12.8. `direction_curvature.py`,
`mu_structure.py` and `mu_by_frequency.py` take the sweep's λ_max at their step (`--lam_max`), and
`direction_curvature.py --linf` takes `linf_smooth.py`'s value. `linf_bounds.py` and `adam_conditioning.py` keep a
12.4 GB Lanczos basis on disk while they run; `linf_bounds.py` reads `linf_smooth.py`'s sign vector, which is on
Hugging Face (see [Not in the repository](#not-in-the-repository)).

## Open points

- Data dependence (step 1530): settled for the smoothness, since any seen vs unseen effect is at most ≈ 1.5%,
  15× below the change over training. Optional: whether that 1.5% is real or noise would need window sets
  spread over each shard rather than shifted by one window.
- λ_max over checkpoints for the lm_head block only (lower bound on the full L); single matrices of
  layer 11 (all six) at step 1530 only. Next: joint blocks (whole MLP, whole attention), other layers, embedding
  blocks.
- Muon's L_op for layers 11 and 5 at step 1530 only, without momentum. With K-FAC, five layer-11 brackets are within
  2.3–5.8×; attention c_k's is 12.3×. The experimental certificates of `muon_op/experimental/` (not in the report)
  bring the five to 1.7–4.3× but not c_k: a per-head model would be the next step. Other layers and checkpoints are
  not covered.
- Adam's geometry (side analysis) at 6 of the 10 checkpoints with an Adam state (step 0 has none); steps 306,
  612, 1071 and 1377 would take one more night with `scripts/run_geometry_sweep.sh`. The sharpness is a lower
  bound, for lm_head alone with P frozen; like μ, λ_min(G̃) has only upper bounds.
- L∞ of lm_head is bracketed within 5.5× at step 918 and 4.7× at step 1530; the best diagonal certificate (the SDP dual, within π/2 of L∞) could
  close most of it. L∞ of the layer-11 matrices is bracketed within 1.55–21× at step 1530 only; for the four attention
  matrices the bracket leaves open whether sign descent's guarantee beats GD's, and for c_k, c_v and mlp.c_fc
  whether it beats Muon's. μ∞, like μ, has only upper bounds.
- μ of lm_head and of c_v has only an upper bound. A lower bound needs a preconditioned eigensolver
  (lm_head: diagonal row blocks plus a correction for the shift directions; c_v: per-head second moments of z).
- The quadratic model is a weak predictor of the dynamics before ≈ 50–60% of training (paper, Table 1).

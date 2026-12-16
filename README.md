# llm-optimizer-conditioning

[![tests](https://github.com/alexxg20/llm-optimizer-conditioning/actions/workflows/tests.yml/badge.svg)](https://github.com/alexxg20/llm-optimizer-conditioning/actions/workflows/tests.yml)

Studying optimizer selection in LLM pretraining through local quadratic approximations and
norm-dependent condition numbers.

EPFL CS-433 Machine Learning, Project 2 (ML4Science), Fall 2026, hosted by EPFL's Theory of Machine
Learning lab and mentored by Addison Kristanto Julistiono. Authors: Marc Sempere Ayala, Alex Garcia Silva
and Berta Solé Claur. The report, submitted on mlcourse.epfl.ch, is
[`report/measuring_smoothness_gd_adam_muon.pdf`](report/measuring_smoothness_gd_adam_muon.pdf).

At checkpoints along one training run, the loss is approximated by a convex local quadratic model
(following A. Meterez et al., ["A Defense of the Quadratic Model"](https://arxiv.org/abs/2607.21716),
2026). Its curvature (the largest eigenvalue and the condition number of the Gauss–Newton matrix, in
the geometry of each optimizer) is compared across gradient descent, Adam and Muon.

## Contents

- [`pretraining/`](pretraining/README.md): the training run the analysis uses. One complete run of
  [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt) record #14 on a single GPU, with a
  checkpoint every 10 % of training and the exact tokens consumed between checkpoints. Results in
  [`pretraining/RESULTS.md`](pretraining/RESULTS.md).
- [`analysis/`](analysis/README.md): curvature of the local quadratic model at those checkpoints,
  with matrix-free Gauss–Newton–vector products. The smoothness constant of gradient descent of the
  `lm_head` block at all 11 checkpoints (with checks on windows, random starts and data) and of the six
  layer-11 matrices; bounds on μ and κ of `lm_head` and attention `c_v`; the geometries of sign descent (ℓ∞)
  at steps 918 and 1530 and of Muon (operator norm) for the matrices of layers 11 and 5 at step 1530 and the
  unembedding; Adam's at six checkpoints.
  A summary of the findings opens its README. To check the code without a GPU (tests, figures from the
  committed results, lint, about a minute), see
  [Checking the code without a GPU](analysis/README.md#checking-the-code-without-a-gpu).

## Checkpoints and data

Published on Hugging Face at
[`epfl-optimizer-conditioning/modded-nanogpt-1gpu`](https://huggingface.co/epfl-optimizer-conditioning/modded-nanogpt-1gpu)
(public; downloading needs no account, e.g.
`hf download epfl-optimizer-conditioning/modded-nanogpt-1gpu weights/model_step001530.safetensors --local-dir .`):

- `weights/`: model weights at steps 0, 153, …, 1530 (safetensors, 1.40 GiB each).
- `full/`: the same checkpoints with the state of all optimizers, e.g. Adam's second moments (3.87 GiB each).
- `data/`: every token window consumed between consecutive checkpoints, in training order.

## Reproducing the results

1. **Without a GPU, in about a minute**: the tests, the figures from the committed results and the lint
   ([Checking the code without a GPU](analysis/README.md#checking-the-code-without-a-gpu)). GitHub Actions
   runs the same checks on every push.
2. **The training run** ([`pretraining/`](pretraining/README.md)): 7.6 h on one RTX 5070 Ti Laptop GPU
   (12 GB). Its checkpoints are on Hugging Face (above), so the analysis does not need it to be rerun.
3. **The analysis** ([`analysis/`](analysis/README.md)): for every finding, the command, the results file,
   the log and the test that checks it are in
   [Where each finding comes from](analysis/README.md#where-each-finding-comes-from); the runtime and GPU
   of every run are in [Running](analysis/README.md#running). The runs used a Tesla V100 (EPFL Gnoto) and
   the same laptop GPU.

Training and analysis together took about 150 GPU-hours, and about 21 more on an NVIDIA L40S (SCITAS Kuma) for
the L∞ bounds of the six layer-11 matrices.

## License

The model code copied from [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt) is under its MIT
license ([`pretraining/upstream/LICENSE`](pretraining/upstream/LICENSE)); the FineWeb data is under ODC-By 1.0.

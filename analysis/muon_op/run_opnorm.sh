#!/bin/bash
# Muon's smoothness: L_op = max <D, G D> over ||D||_op <= 1 for the six Muon matrices of the last block (layer 11),
# validation data, 128 windows x 4096 tokens (muon_op/opnorm_bounds.py). Waits until no other experiment is running.
#   MODE=full (Phase 1, default): per matrix power method, gradient, polar ascent from the top eigenvector,
#     polar(g) and 2 random starts. About 50 min per matrix on the V100. Results: full.json.
#   MODE=kfac (Phase 2, after Phase 1): K-FAC factors of all six matrices in one sampled-target pass (~2 min),
#     checked against the exact G; then per matrix 1 product and polar ascent from U_B V_A^T. About 20 min per
#     matrix. Results: kfac.json, A.npy, B.npy.
#   MODE=nkp (Phase 2b, after Phase 2): refit B, A as the nearest Kronecker product of the exact G, one sampled
#     pass (~2-4 min) per power iteration, up to 15; then 2 products per matrix and the comparison with K-FAC.
#     About 1 h in total. Results: nkp.json, A_nkp.npy, B_nkp.npy.
#   MODE=cert (Phase 3, after Phase 2b): upper bounds on L_op. Per matrix a Lanczos scout over dampings (6-10 x 10
#     products) and 60 Lanczos steps on the whitened G at the best damping: about 1.2-1.6 h per matrix, 7-9 h in
#     total. Results: cert.json.
#   MODE=cert2 (Phase 3b, after Phase 3): tighter upper bounds from models diagonal in the factors' eigenbasis, one
#     sampled pass (~3 min), then per matrix a Lanczos scout (4-8 x 10 products), the final 60 Lanczos steps only
#     where the scout beats Phase 3 by > 5%, and polar ascent from the new model's maximiser (<= 30 products):
#     about 1-2 h per matrix, 6-12 h in total. Results: cert2.json, E_diag.npy.
# LAYER=5 (default 11): the matrices of another block. Every product then runs that block and all later ones, about
#   3-4x the time per product of layer 11 for LAYER=5 (estimate; Phase 1: ~3 h per matrix, ~18 h for six). The
#   first product logs its time and peak GPU memory.
# EXPANDABLE=0: run with PyTorch's default CUDA allocator instead of env.sh's expandable_segments:True. With
#   expandable segments, running out of GPU memory inside a backward pass shows up as 'CUDA driver error: invalid
#   device context' (the first kfac attempt, and the first LAYER=5 attempt); the default allocator reports it as
#   'CUDA out of memory' with the numbers.
# EXTRA: further arguments for muon_op/opnorm_bounds.py, e.g. EXTRA="--cert_factors kfac" (MODE=cert with K-FAC factors
#   for every matrix; results in cert_kfac.json, cert.json is kept).
# Results in muon_op/results/opnorm/stepNNNNNN_L<layer>_<matrix>/; a rerun skips what is done, so it can be relaunched.
# Launch from analysis/: setsid nohup bash muon_op/run_opnorm.sh > muon_op/logs/opnorm_full_1530.txt 2>&1 < /dev/null &
#                       MODE=kfac setsid nohup bash muon_op/run_opnorm.sh > muon_op/logs/opnorm_kfac_1530.txt 2>&1 < /dev/null &
#                       MODE=nkp setsid nohup bash muon_op/run_opnorm.sh > muon_op/logs/opnorm_nkp_1530.txt 2>&1 < /dev/null &
#                       MODE=cert setsid nohup bash muon_op/run_opnorm.sh > muon_op/logs/opnorm_cert_1530.txt 2>&1 < /dev/null &
#                       MODE=cert2 setsid nohup bash muon_op/run_opnorm.sh > muon_op/logs/opnorm_cert2_1530.txt 2>&1 < /dev/null &
#                       MODE=cert EXTRA="--cert_factors kfac" PARAMS="attn.c_q.weight attn.c_k.weight mlp.c_fc.weight mlp.c_proj.weight" \
#                         setsid nohup bash muon_op/run_opnorm.sh > muon_op/logs/opnorm_cert_kfac_1530.txt 2>&1 < /dev/null &
#                       LAYER=5 setsid nohup bash muon_op/run_opnorm.sh > muon_op/logs/opnorm_full_L5_1530.txt 2>&1 < /dev/null &
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh" || exit 1
[ "${EXPANDABLE:-1}" = 0 ] && unset PYTORCH_CUDA_ALLOC_CONF
MODE=${MODE:-full}
STEP=${STEP:-1530}
LAYER=${LAYER:-11}
EXTRA=${EXTRA:-}
PARAMS=${PARAMS:-"attn.c_q.weight attn.c_k.weight attn.c_v.weight attn.c_proj.weight mlp.c_fc.weight mlp.c_proj.weight"}
s6=$(printf "%06d" $STEP)
[ -f "$W8/model_step${s6}.safetensors" ] || { echo "missing weights for step $STEP"; exit 1; }

while pgrep -f "gd_l2.L.run_power|gd_l2.mu.cv_structure|muon_op.opnorm_bounds" > /dev/null; do sleep 60; done

echo "===== $MODE, layer $LAYER, step $STEP, allocator ${PYTORCH_CUDA_ALLOC_CONF:-default}  $(date) ====="
python -m muon_op.opnorm_bounds --mode $MODE --ckpt $W8/model_step${s6}.safetensors --step $STEP --shard $VAL10 \
  --layer $LAYER --params $PARAMS $EXTRA
echo "===== done (exit $?) $(date) ====="

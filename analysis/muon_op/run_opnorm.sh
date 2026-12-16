#!/bin/bash
# Muon's smoothness L_op = max <D, G D> over ||D||_op <= 1 for the six Muon matrices of one block (default layer 11),
# validation data, 128 windows x 4096 tokens. One phase per launch; waits until no other experiment is running.
# The phases of the report, in this order (times on the V100):
#   MODE=full: Phase 1, muon_op/polar_ascent.py. Power method, gradient, polar ascent from the top eigenvector,
#     polar(g) and 2 random starts: lower bounds. About 50 min per matrix. Results: full.json.
#   MODE=kfac: Phase 2, muon_op/kfac.py. K-FAC factors of all six matrices in one sampled-target pass (~2 min), checked
#     against the exact G; then per matrix 1 product and polar ascent from U_B V_A^T. About 20 min per matrix.
#     Results: kfac.json, A.npy, B.npy.
#   MODE=cert: Phase 3, muon_op/certificate.py. Upper bounds from the damped K-FAC model: per matrix a Lanczos scout
#     over dampings (6-10 x 10 products) and 60 Lanczos steps at the best damping, 1.2-1.6 h. Results: cert.json.
# Experimental phases, not used in the report (muon_op/experimental/, see muon_op/README.md). They read the report's
# results and write theirs to muon_op/experimental/results/opnorm/stepNNNNNN_L<layer>_<matrix>/:
#   MODE=nkp (after kfac): nearest-Kronecker refit of the factors, ~1 h. Results: nkp.json, A_nkp.npy, B_nkp.npy.
#   MODE=cert_auto (after nkp): Phase 3 with K-FAC's or the refit's factors, whichever has the smaller floor.
#     Results: cert_auto.json.
#   MODE=cert2 (after cert_auto): eigenbasis-diagonal certificate, 1-2 h per matrix. Results: cert2.json, E_diag.npy.
# LAYER=5 (default 11): the matrices of another block (Phases 1-3 only). Every product then runs that block and all
#   later ones, about 3-4x the time per product of layer 11 (Phase 1: ~3 h per matrix).
# PARAMS: the matrices (default all six). The random starts and Lanczos seeds depend on a matrix's position in PARAMS,
#   so to reproduce the committed numbers use the PARAMS of the launch lines below.
# EXPANDABLE=0: PyTorch's default CUDA allocator instead of env.sh's expandable_segments:True, which reports running
#   out of GPU memory inside a backward pass as 'CUDA driver error: invalid device context'.
# EXTRA: further arguments for the phase's script.
# Report results in muon_op/results/opnorm/stepNNNNNN_L<layer>_<matrix>/; a rerun skips what is done, so it can be
# relaunched. Launch from analysis/, one after the other (the runs of the report; log names as in muon_op/logs/):
#   MODE=full setsid nohup bash muon_op/run_opnorm.sh > muon_op/logs/opnorm_full_1530.txt 2>&1 < /dev/null &
#   MODE=kfac setsid nohup bash muon_op/run_opnorm.sh > muon_op/logs/opnorm_kfac_1530.txt 2>&1 < /dev/null &
#   MODE=nkp setsid nohup bash muon_op/run_opnorm.sh > muon_op/experimental/logs/opnorm_nkp_1530.txt 2>&1 < /dev/null &
#     (experimental, but it ran before cert in layer 11: its two exact directions are among the probes that pick the
#      damping candidates, muon_op/directions.py; skipping it can change which dampings are scouted)
#   MODE=cert PARAMS="attn.c_q.weight attn.c_k.weight mlp.c_fc.weight mlp.c_proj.weight" \
#     setsid nohup bash muon_op/run_opnorm.sh > muon_op/logs/opnorm_cert_1530.txt 2>&1 < /dev/null &
#   MODE=cert setsid nohup bash muon_op/run_opnorm.sh > muon_op/logs/opnorm_cert_c-v_c-proj_1530.txt 2>&1 < /dev/null &
#     (the second cert launch skips the four matrices done by the first and certifies c_v and attn.c_proj; in our run
#      these two came from the cert_auto run, which chose K-FAC for them: same computation and seeds)
#   MODE=full LAYER=5 setsid nohup bash muon_op/run_opnorm.sh > muon_op/logs/opnorm_full_L5_1530.txt 2>&1 < /dev/null &
#   MODE=kfac LAYER=5 setsid nohup bash muon_op/run_opnorm.sh > muon_op/logs/opnorm_kfac_L5_1530.txt 2>&1 < /dev/null &
#   MODE=cert LAYER=5 setsid nohup bash muon_op/run_opnorm.sh > muon_op/logs/opnorm_cert_L5_1530.txt 2>&1 < /dev/null &
# The other experimental phases (layer 11, after nkp):
#   MODE=cert_auto setsid nohup bash muon_op/run_opnorm.sh > muon_op/experimental/logs/opnorm_cert_auto_1530.txt 2>&1 < /dev/null &
#   MODE=cert2 setsid nohup bash muon_op/run_opnorm.sh > muon_op/experimental/logs/opnorm_cert2_1530.txt 2>&1 < /dev/null &
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh" || exit 1
[ "${EXPANDABLE:-1}" = 0 ] && unset PYTORCH_CUDA_ALLOC_CONF
MODE=${MODE:-full}
STEP=${STEP:-1530}
LAYER=${LAYER:-11}
EXTRA=${EXTRA:-}
PARAMS=${PARAMS:-"attn.c_q.weight attn.c_k.weight attn.c_v.weight attn.c_proj.weight mlp.c_fc.weight mlp.c_proj.weight"}
case $MODE in
  full)      MODULE=muon_op.polar_ascent ;;
  kfac)      MODULE=muon_op.kfac ;;
  cert)      MODULE=muon_op.certificate ;;
  nkp)       MODULE=muon_op.experimental.nkp_refit ;;
  cert_auto) MODULE=muon_op.experimental.cert_auto ;;
  cert2)     MODULE=muon_op.experimental.diag_basis_cert ;;
  *)         echo "unknown MODE=$MODE (full, kfac, cert; experimental: nkp, cert_auto, cert2)"; exit 1 ;;
esac
s6=$(printf "%06d" $STEP)
[ -f "$W8/model_step${s6}.safetensors" ] || { echo "missing weights for step $STEP"; exit 1; }

while pgrep -f "gd_l2.L.run_power|gd_l2.mu.cv_structure|muon_op\." > /dev/null; do sleep 60; done

echo "===== $MODE ($MODULE), layer $LAYER, step $STEP, allocator ${PYTORCH_CUDA_ALLOC_CONF:-default}  $(date) ====="
python -m $MODULE --ckpt $W8/model_step${s6}.safetensors --step $STEP --shard $VAL10 --layer $LAYER --params $PARAMS $EXTRA
echo "===== done (exit $?) $(date) ====="

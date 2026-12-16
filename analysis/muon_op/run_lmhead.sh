#!/bin/bash
# Muon's smoothness L_op on the unembedding (lm_head), which this run trains with Adam, and the one-step comparison of
# GD, sign descent (Adam without averaging) and Muon on that block (muon_op/lmhead.py). Validation data, 128 windows x
# 4096 tokens, the windows of gd_l2/L/run_power.py. Waits until no other experiment runs.
#   STEPS (default "918 1530"): 918 is where sign descent was compared with GD. The L_inf brackets are passed with
#     --linf (918: sign_linf/results/linf_bounds/step000918/linf_bounds.json; 1530: sign_linf/README.md).
#   Per step: 2 product checks, power method (warm start from gd_l2/L/results/checkpoints if the eigenvector is
#   there), gradient, polar ascent (4 starts), one pass for tr(A_c) and 60 Lanczos steps: about 130 products of
#   ~22 s, 1-1.5 h per step on the V100.
#   EXPERIMENTAL=1: afterwards also muon_op/experimental/lmhead_diag_models.py (not used in the report), a scout over
#     diagonal Kronecker models, 50 products per step. Results:
#     muon_op/experimental/results/opnorm/stepNNNNNN_lm-head/lmhead_diag_models.json.
# Results: muon_op/results/opnorm/stepNNNNNN_lm-head/lmhead.json (a rerun skips what is done) and a table at the end.
# Launch from analysis/: setsid nohup bash muon_op/run_lmhead.sh > muon_op/logs/opnorm_lmhead.txt 2>&1 < /dev/null &
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh" || exit 1
STEPS=${STEPS:-"918 1530"}

while pgrep -f "gd_l2.L.run_power|gd_l2.mu.cv_structure|muon_op\." > /dev/null; do sleep 60; done

for step in $STEPS; do
  s6=$(printf "%06d" $step)
  [ -f "$W8/model_step${s6}.safetensors" ] || { echo "missing weights for step $step"; exit 1; }
  case $step in
    918)  LINF="--linf 4963.94 26931.56 --linf_rigorous 28973.87" ;;  # sign_linf/results/linf_bounds/step000918
    1530) LINF="--linf 6328 26892 --linf_rigorous 29480" ;;        # sign_linf/README.md
    *)    echo "no L_inf bracket for step $step"; exit 1 ;;
  esac
  init=$(ls -t gd_l2/L/results/checkpoints/step${s6}_*_eigvec.npy 2>/dev/null | head -n 1)   # warm start, if any
  ARGS="--ckpt $W8/model_step${s6}.safetensors --step $step --shard $VAL10 ${init:+--init $init}"
  echo "===== lm_head, step $step  $(date) ====="
  python -m muon_op.lmhead $ARGS $LINF || echo "FAILED: step $step"
  if [ "${EXPERIMENTAL:-0}" = 1 ]; then
    echo "===== lm_head, step $step, experimental diagonal models  $(date) ====="
    python -m muon_op.experimental.lmhead_diag_models $ARGS || echo "FAILED: step $step (experimental)"
  fi
done
echo "===== done $(date) ====="

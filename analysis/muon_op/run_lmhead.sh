  #!/bin/bash
  # Muon's smoothness L_op on the unembedding (lm_head), which this run trains with Adam, and the one-step comparison
  # of GD, sign descent (Adam without averaging) and Muon on that block (muon_op/opnorm_bounds.py --mode lmhead).
  # Validation data, 128 windows x 4096 tokens, the windows of gd_l2/L/run_power.py. Waits until no other experiment runs.
  #   STEPS (default "918 1530"): 918 is where sign descent was compared with GD. The L_inf brackets are passed with
  #     --linf (918: sign_linf/results/linf_bounds/step000918/linf_bounds.json; 1530: sign_linf/README.md).
  # Needs only analysis/common/ and analysis/muon_op/ (plus env.sh), so it also runs in a copy of analysis/ that still
  #   has the old flat layout: upload those two folders next to the old files.
  #   Per step: CPU tests, 2 product checks, power method (warm start from gd_l2/L/results/checkpoints if the
  #   eigenvector is there), gradient, polar ascent (4 starts), one pass for tr(A_c), a Lanczos scout over 5 models
  #   (10 products each) and 60 Lanczos steps: about 180 products of ~22 s, 1-1.5 h per step on the V100.
  #   SMOKE=1: the whole pipeline on 2 windows of 1024 tokens with few steps (a few minutes), results in
  #     muon_op/results/opnorm_smoke/: run this first after a change.
  # Results: muon_op/results/opnorm/stepNNNNNN_lm-head/lmhead.json (a rerun skips what is done) and a table at the end.
  # Launch from analysis/: SMOKE=1 bash muon_op/run_lmhead.sh 2>&1 | tail -n 30
  #                       setsid nohup bash muon_op/run_lmhead.sh > muon_op/logs/opnorm_lmhead.txt 2>&1 < /dev/null &
  source "$(dirname "${BASH_SOURCE[0]}")/../env.sh" || exit 1
  STEPS=${STEPS:-"918 1530"}
  
  while pgrep -f "gd_l2.L.run_power|gd_l2.mu.cv_structure|muon_op.opnorm_bounds" > /dev/null; do sleep 60; done
  
  for step in $STEPS; do
    s6=$(printf "%06d" $step)
    [ -f "$W8/model_step${s6}.safetensors" ] || { echo "missing weights for step $step"; exit 1; }
    case $step in
      918)  LINF="--linf 4963.94 26931.56 --linf_rigorous 28973.87" ;;  # sign_linf/results/linf_bounds/step000918
      1530) LINF="--linf 6328 26892 --linf_rigorous 29480" ;;        # sign_linf/README.md
      *)    echo "no L_inf bracket for step $step"; exit 1 ;;
    esac
    # warm start: the sweep eigenvector, in the new layout or the old flat one (INIT_DIR overrides)
    init=$(for d in ${INIT_DIR:-gd_l2/L/results/checkpoints results/checkpoints}; do ls -t $d/step${s6}_*_eigvec.npy 2>/dev/null; done | head -n 1)
    if [ "${SMOKE:-0}" = 1 ]; then
      SIZE="--W 2 --S 1024 --random 0 --iters 3 --scout_steps 3 --lanczos_steps 20 --lm_dampings 1 --out muon_op/results/opnorm_smoke"
      init=""
    else
      SIZE=""
    fi
    echo "===== lm_head, step $step ${SMOKE:+(smoke)}  $(date) ====="
    python -m muon_op.opnorm_bounds --mode lmhead --ckpt $W8/model_step${s6}.safetensors --step $step --shard $VAL10 \
      ${init:+--init $init} $LINF $SIZE || echo "FAILED: step $step"
  done
  echo "===== done $(date) ====="

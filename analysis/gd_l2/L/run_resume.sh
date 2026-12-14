#!/bin/bash
source "$(dirname "${BASH_SOURCE[0]}")/../../env.sh" || exit 1
S=4096; W=128
while pgrep -f "gd_l2.L.run_power" > /dev/null; do sleep 60; done
prev="--init $(ls -t gd_l2/L/results/checkpoints/step000153_*_eigvec.npy | head -n 1)"
for step in 306 459 612 765 918 1071 1224 1377 1530; do
  s6=$(printf "%06d" $step)
  echo "===== step $step  $(date) ====="
  python -m gd_l2.L.run_power --ckpt $W8/model_step${s6}.safetensors --step $step \
    --shard $VAL10 --S $S --W $W --iters 300 --tol 1e-3 --min_iters 15 \
    --params lm_head --exp checkpoints $prev || break
  prev="--init $(ls -t gd_l2/L/results/checkpoints/step${s6}_*_eigvec.npy | head -n 1)"
done
python -m gd_l2.L.compare --exp checkpoints --x step
echo "===== done $(date) ====="

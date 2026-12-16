#!/bin/bash
source "$(dirname "${BASH_SOURCE[0]}")/../../../env.sh" || exit 1
prev=""
for W in 8 16 32 64 128; do
  python -m gd_l2.L.run_power --ckpt $W8/model_step000918.safetensors --step 918 \
    --shard $VAL10 --S 4096 --W $W --iters 300 --params lm_head --exp W_study_918 $prev || break
  prev="--init $(ls -t gd_l2/L/results/W_study_918/*_eigvec.npy | head -n 1)"
done
python -m gd_l2.L.compare --exp W_study_918 --x W

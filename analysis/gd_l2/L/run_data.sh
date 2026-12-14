#!/bin/bash
# lambda_max (lm_head) at the late checkpoints on seen vs unseen data.
# Training read the shards in order, ~190.7 steps per 100M-token shard:
#   seen: train01 (steps 0-191), train06 (~953-1144), train08 (~1335-1526, seen only at 1530)
#   unseen: train10, train11, val
# Needs:  python -m data.download_shards 1 6 8 10 11
# Launch: INIT_DIR=<folder with the main sweep's *_eigvec.npy> STEPS=1530 \
#           setsid nohup bash gd_l2/L/run_data.sh > gd_l2/L/logs/run_data_1530.txt 2>&1 < /dev/null &
source "$(dirname "${BASH_SOURCE[0]}")/../../env.sh" || exit 1
S=4096; W=128
STEPS=${STEPS:-"1530 1377 1224"}

SOURCES=(
  "val         $VAL10"
  "train01     $D10/fineweb_train_000001.bin"
  "train06     $D10/fineweb_train_000006.bin"
  "train08     $D10/fineweb_train_000008.bin"
  "train10     $D10/fineweb_train_000010.bin"
  "train11     $D10/fineweb_train_000011.bin"
)
for src in "${SOURCES[@]}"; do
  set -- $src; [ -f "$2" ] || { echo "missing shard $2 (run python -m data.download_shards)"; exit 1; }
done

while pgrep -f "gd_l2.L.run_power" > /dev/null; do sleep 60; done

for step in $STEPS; do
  s6=$(printf "%06d" $step)
  [ -f "$W8/model_step${s6}.safetensors" ] || { echo "missing weights for step $step"; exit 1; }
  # first source at each step: warm start from the main sweep's eigenvector if INIT_DIR has it
  init=$(ls -t ${INIT_DIR:-gd_l2/L/results/checkpoints}/step${s6}_*_eigvec.npy 2>/dev/null | head -n 1)
  prev=${init:+--init $init}
  for src in "${SOURCES[@]}"; do
    set -- $src; name=$1; shard=$2
    for set_ in 0 1; do      # two window sets per shard (each window shifted by S tokens)
      echo "===== step $step  $name  set $set_  $(date) ====="
      python -m gd_l2.L.run_power --ckpt $W8/model_step${s6}.safetensors --step $step --shard $shard \
        --set $set_ --S $S --W $W --iters 300 --tol 1e-3 --min_iters 15 \
        --params lm_head --exp data_$name $prev || exit 1
      prev="--init $(ls -t gd_l2/L/results/data_$name/step${s6}_*_eigvec.npy | head -n 1)"
    done
  done
done

# one table: step x source x set
python - <<'EOF'
import json, glob, collections
rows = collections.defaultdict(dict)
for f in sorted(glob.glob("gd_l2/L/results/data_*/*.json")):
    c = json.load(open(f))["config"]
    rows[(c["step"], c["exp"][5:])][c["set"]] = (c["lambda_max"], c["converged"])
print(f"{'step':>5} {'source':<8} {'set 0':>10} {'set 1':>10}")
for (step, src), v in sorted(rows.items()):
    cell = lambda s: f"{v[s][0]:10.4f}{'' if v[s][1] else '*'}" if s in v else f"{'-':>10}"
    print(f"{step:>5} {src:<8} {cell(0)} {cell(1)}")
print("* = not converged")
EOF
echo "===== done $(date) ====="

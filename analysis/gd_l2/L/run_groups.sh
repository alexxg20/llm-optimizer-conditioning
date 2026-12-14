#!/bin/bash
# L = lambda_max of G for single weight matrices of the last block (layer 11), validation data.
# Uses cv_structure.py (cached block inputs, checked against the full model) and stops after the
# power method (--skip_lanczos). Waits until no other experiment is running, so it can be queued
# behind run_data.sh.
# Launch from analysis/: setsid nohup bash gd_l2/L/run_groups.sh > gd_l2/L/logs/run_groups.txt 2>&1 < /dev/null &
source "$(dirname "${BASH_SOURCE[0]}")/../../env.sh" || exit 1
STEPS=${STEPS:-"1530"}
PARAMS=${PARAMS:-"attn.c_q.weight attn.c_v.weight mlp.c_fc.weight mlp.c_proj.weight"}
OUT=gd_l2/L/results/groups      # not gd_l2/mu/results/last_block: keeps the c_v Lanczos result there untouched

while pgrep -f "run_data.sh|gd_l2.L.run_power|gd_l2.mu.cv_structure" > /dev/null; do sleep 60; done

for step in $STEPS; do
  s6=$(printf "%06d" $step)
  [ -f "$W8/model_step${s6}.safetensors" ] || { echo "missing weights for step $step"; exit 1; }
  for p in $PARAMS; do
    echo "===== step $step  layer 11 $p  $(date) ====="
    python -m gd_l2.mu.cv_structure --ckpt $W8/model_step${s6}.safetensors --step $step --shard $VAL10 \
      --S 4096 --W 128 --param $p --skip_lanczos --out $OUT || echo "FAILED: step $step $p"
  done
done

# one table: step x matrix
python - <<'EOF'
import json, glob
print(f"{'step':>5} {'matrix':<28} {'n':>10} {'lambda_max':>12} {'products':>9} {'cached_vs_full':>15}")
for f in sorted(glob.glob("gd_l2/L/results/groups/*/summary.json")):
    s = json.load(open(f))
    print(f"{s['config']['step']:>5} {s['param']:<28} {s['n']:>10,} {s['L']['lambda_max']:12.4e} "
          f"{s['L']['iterations']:>9} {s['checks']['cached_vs_full']:15.1e}")
EOF
echo "===== done $(date) ====="

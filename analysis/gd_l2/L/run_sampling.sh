#!/bin/bash
# Sampling error of lambda_max on K disjoint window sets of the validation shard (gd_l2/L/run_power.py --K).
# The --set 1 of run_data.sh is not a second sample: it keeps the last window fixed, so window i moves by only
# S (1 - i/(W-1)) tokens and sets 0 and 1 share half their tokens. Here set j moves every window by j/K of the
# spacing between windows (~787,000 tokens), so the K sets share no token; set 0 is the usual batch.
#   1. lm_head, step 1530, sets 0..K-1        (set 0 must reproduce 10.1562; ~7 min each)
#   2. lm_head, step 765, sets 0..K-1         (the fall 765 -> 1530 on K batches; set 0 reproduces 13.07)
#   3. layer 11 attn.c_q, attn.c_v, mlp.c_fc, mlp.c_proj, step 1530, sets 1..K-1 (gd_l2/mu/cv_structure.py, power
#      method only; set 0 is gd_l2/L/results/groups; ~75 min per set for the four). L11=0 skips this part.
# Results: gd_l2/L/results/sampling_val/ (lm_head), gd_l2/L/results/sampling_L11/ (layer 11); a table at the end.
# A rerun skips every run whose result file exists, so after an interruption relaunch it with >> to keep the log.
# Launch from analysis/: setsid nohup bash gd_l2/L/run_sampling.sh > gd_l2/L/logs/run_sampling.txt 2>&1 < /dev/null &
source "$(dirname "${BASH_SOURCE[0]}")/../../env.sh" || exit 1
K=${K:-4}; S=4096; W=128
L11=${L11:-1}
PARAMS=${PARAMS:-"attn.c_q.weight attn.c_v.weight mlp.c_fc.weight mlp.c_proj.weight"}
for step in 1530 765; do
  [ -f "$W8/model_step$(printf %06d $step).safetensors" ] || { echo "missing weights for step $step"; exit 1; }
done

while pgrep -f "gd_l2.L.run_power|gd_l2.mu.cv_structure|muon_op.opnorm_bounds" > /dev/null; do sleep 60; done

for step in 1530 765; do
  s6=$(printf "%06d" $step)
  # warm start from the sweep's eigenvector at this step, if it is here (only changes the number of products)
  init=$(ls -t ${INIT_DIR:-gd_l2/L/results/checkpoints}/step${s6}_*_eigvec.npy 2>/dev/null | head -n 1)
  for set_ in $(seq 0 $((K - 1))); do
    if ls gd_l2/L/results/sampling_val/step${s6}_lm-head_*_set${set_}of${K}_*.json > /dev/null 2>&1; then
      echo "===== lm_head  step $step  set $set_ of $K: done before, skipped"; continue
    fi
    echo "===== lm_head  step $step  set $set_ of $K  $(date) ====="
    python -m gd_l2.L.run_power --ckpt $W8/model_step${s6}.safetensors --step $step --shard $VAL10 \
      --set $set_ --K $K --S $S --W $W --iters 300 --tol 1e-3 --min_iters 15 \
      --params lm_head --exp sampling_val ${init:+--init $init} || echo "FAILED: lm_head step $step set $set_"
  done
done

if [ "$L11" = 1 ]; then
  for set_ in $(seq 1 $((K - 1))); do
    for p in $PARAMS; do
      tag=$(echo "${p%.weight}" | sed 's/[^A-Za-z0-9]\+/-/g')
      if [ -f "gd_l2/L/results/sampling_L11/step001530_L11_${tag}_set${set_}of${K}/summary.json" ]; then
        echo "===== layer 11 $p  set $set_ of $K: done before, skipped"; continue
      fi
      echo "===== layer 11 $p  step 1530  set $set_ of $K  $(date) ====="
      python -m gd_l2.mu.cv_structure --ckpt $W8/model_step001530.safetensors --step 1530 --shard $VAL10 \
        --S $S --W $W --set $set_ --K $K --param $p --skip_lanczos --out gd_l2/L/results/sampling_L11 \
        || echo "FAILED: $p set $set_"
    done
  done
fi

# one table: block x set, with the spread over sets (sd / mean)
python - <<'EOF'
import json, glob, collections, statistics as st
rows = collections.defaultdict(dict)
for f in glob.glob("gd_l2/L/results/sampling_val/*.json"):
    c = json.load(open(f))["config"]
    rows[(f"lm_head step {c['step']}", c["step"])][c["set"]] = c["lambda_max"]
for f in glob.glob("gd_l2/L/results/groups/step001530_L11_*/summary.json") + glob.glob("gd_l2/L/results/sampling_L11/*/summary.json"):
    s = json.load(open(f))
    if s["param"].split(".")[-2] == "c_k" or "c_proj" in s["param"] and "attn" in s["param"]:
        continue
    rows[(s["param"].replace("transformer.h.11.", "L11 ").replace(".weight", ""), 1530)][s["config"].get("set", 0)] = s["L"]["lambda_max"]
K = 1 + max(k for v in rows.values() for k in v)
print(f"{'block':<22}" + "".join(f"{'set ' + str(j):>12}" for j in range(K)) + f"{'sd/mean':>10}")
for (name, _), v in sorted(rows.items()):
    vals = [v[j] for j in range(K) if j in v]
    sd = f"{100 * st.stdev(vals) / st.mean(vals):9.2f}%" if len(vals) > 1 else f"{'-':>10}"
    print(f"{name:<22}" + "".join(f"{v[j]:12.6g}" if j in v else f"{'-':>12}" for j in range(K)) + sd)
fall = [1 - rows[("lm_head step 1530", 1530)][j] / rows[("lm_head step 765", 765)][j]
        for j in range(K) if j in rows.get(("lm_head step 1530", 1530), {}) and j in rows.get(("lm_head step 765", 765), {})]
if fall:
    print("fall of lm_head lambda_max from step 765 to 1530, per set: " + ", ".join(f"{100 * x:.1f}%" for x in fall))
EOF
echo "===== done $(date) ====="

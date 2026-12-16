#!/bin/bash
# Overnight run on one GPU. First L of the layer-11 matrices not measured yet (attention c_k and c_proj, step
# 1530, as gd_l2/L/run_groups.sh), then the step-918 lm_head analyses at other checkpoints with the same settings:
# mu_structure.py, mu_by_frequency.py, direction_curvature.py --split, adam_conditioning.py (80 Lanczos steps).
# A stage whose output exists is skipped, so existing results are never overwritten; a failed stage skips the
# rest of its checkpoint, and a rerun redoes it (adam_conditioning's file marked "partial" does not count as done).
# No checkpoint starts after START_LIMIT_H hours (whole hours; 79 min per checkpoint on an RTX 5070 Ti).
#
# Needs weights/model_stepNNNNNN.safetensors and full/ckpt_stepNNNNNN.pt for every step, downloaded beforehand:
#   hf download epfl-optimizer-conditioning/modded-nanogpt-1gpu weights/model_step000459.safetensors \
#       full/ckpt_step000459.pt --local-dir .
# Launch from analysis/ (systemd-inhibit keeps the machine awake, also with the lid closed):
#   setsid nohup systemd-inhibit --what=sleep:idle:handle-lid-switch --why="analysis run" \
#       bash scripts/run_geometry_sweep.sh > scripts/logs/run_geometry_sweep.txt 2>&1 < /dev/null &
# Smoke test outside the repo, on disk (not /tmp, often in RAM: Lanczos keeps a 12.4 GB basis whatever W is):
#   RES=$HOME/sweep_smoke W=16 STEPS="153 1530" bash scripts/run_geometry_sweep.sh
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh" || exit 1
STEPS=${STEPS:-"459 1224 153 765 1530"}
MATRICES=${MATRICES:-"attn.c_k.weight attn.c_proj.weight"}
MATRIX_STEP=1530
W=${W:-128}
RES=${RES:-}   # unset: each result and log goes to its folder of the repository; set (smoke test): all under $RES
if [ -z "$RES" ]; then
  OUT_GROUPS=gd_l2/L/results/groups;         LOG_GROUPS=gd_l2/L/logs
  OUT_MU=gd_l2/mu/results/mu_structure;      LOG_MU=gd_l2/mu/logs
  OUT_DC=one_step/results/direction_curvature; LOG_DC=one_step/logs
  OUT_ADAM=adam/results/adam_conditioning;   LOG_ADAM=adam/logs
else
  OUT_GROUPS=$RES/groups;                    LOG_GROUPS=$RES/logs
  OUT_MU=$RES/mu_structure;                  LOG_MU=$RES/logs
  OUT_DC=$RES/direction_curvature;           LOG_DC=$RES/logs
  OUT_ADAM=$RES/adam_conditioning;           LOG_ADAM=$RES/logs
fi
START_LIMIT_H=${START_LIMIT_H:-7}
SWEEP=gd_l2/L/results/checkpoints/summary.csv     # lambda_max of lm_head per step (gd_l2/L/run_all.sh)
T0=$(date +%s)
s6() { printf "%06d" "$1"; }

# ---------------------------------------------------------------- preflight: everything before the GPU work
fail=0
[[ $START_LIMIT_H =~ ^[0-9]+$ ]] || { echo "START_LIMIT_H must be whole hours, got $START_LIMIT_H"; exit 1; }
[ -z "$RES" ] || mkdir -p "$RES"
[ -f "$VAL10" ] || { echo "missing validation shard $VAL10"; fail=1; }
python -c "import torch; assert torch.cuda.is_available()" 2> /dev/null || { echo "no CUDA in $(command -v python)"; fail=1; }
busy=$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader)
[ -z "$busy" ] || { echo "GPU in use: $busy"; fail=1; }
avail=$(df --output=avail -BG "${RES:-.}" | tail -1 | tr -dc 0-9)
[ "$avail" -ge 30 ] || { echo "only ${avail} GB free for ${RES:-.}, need 30"; fail=1; }
[ -f "$W8/model_step$(s6 $MATRIX_STEP).safetensors" ] || { echo "missing weights for step $MATRIX_STEP"; fail=1; }
declare -A LAM
for step in $STEPS; do
  [ -f "$W8/model_step$(s6 $step).safetensors" ] || { echo "missing weights for step $step"; fail=1; }
  [ -f "full/ckpt_step$(s6 $step).pt" ] || { echo "missing full/ckpt_step$(s6 $step).pt"; fail=1; }
  LAM[$step]=$(awk -F, -v s="$step" '$3 == s {gsub(/\r/, ""); print $10}' $SWEEP)
  [ -n "${LAM[$step]}" ] || { echo "no lambda_max for step $step in $SWEEP"; fail=1; }
done
[ $fail -eq 0 ] || { echo "preflight failed, nothing run"; exit 1; }
mkdir -p "$LOG_GROUPS" "$LOG_MU" "$LOG_DC" "$LOG_ADAM"
echo "===== start $(date); steps: $STEPS; matrices: $MATRICES; W = $W; results in ${RES:-the repository} ====="

stage() {  # stage <log folder> <log name> <file that exists once the stage is done> <command ...>
  local logs=$1 name=$2 done_file=$3; shift 3
  if [ -e "$done_file" ] && ! grep -q '"partial"' "$done_file"; then
    echo "   $name: $done_file exists, skipped"; return 0
  fi
  echo "   $name: start $(date +%T)"
  if "$@" > "$logs/$name.txt" 2>&1; then
    echo "   $name: done $(date +%T)"
  else
    echo "   $name: FAILED, see $logs/$name.txt"; return 1
  fi
}

# ---------------------------------------------------------------- 1. single layer-11 matrices
for p in $MATRICES; do
  tag=$(echo "${p%.weight}" | sed 's/[^A-Za-z0-9]\+/-/g')
  echo "===== step $MATRIX_STEP  layer 11 $p  $(date +%T) ====="
  stage $LOG_GROUPS "cv_structure_${MATRIX_STEP}_$tag" "$OUT_GROUPS/step$(s6 $MATRIX_STEP)_L11_$tag/summary.json" \
    python -m gd_l2.mu.cv_structure --ckpt $W8/model_step$(s6 $MATRIX_STEP).safetensors --step $MATRIX_STEP --shard $VAL10 \
      --S 4096 --W $W --param $p --skip_lanczos --out $OUT_GROUPS
done

# ---------------------------------------------------------------- 2. lm_head analyses per checkpoint
for step in $STEPS; do
  elapsed=$(( $(date +%s) - T0 ))
  if [ $elapsed -gt $(( START_LIMIT_H * 3600 )) ]; then
    echo "===== $((elapsed / 60)) min elapsed: past the ${START_LIMIT_H} h start limit, steps from $step on not run ====="
    break
  fi
  S6=$(s6 $step)
  CK="--ckpt $W8/model_step$S6.safetensors --step $step --shard $VAL10 --S 4096 --W $W"
  echo "===== step $step (lambda_max ${LAM[$step]})  $(date +%T) ====="
  stage $LOG_MU "mu_structure_$step" "$OUT_MU/step$S6/summary.json" \
    python -m gd_l2.mu.mu_structure $CK --lam_max ${LAM[$step]} --out $OUT_MU || continue
  stage $LOG_MU "mu_by_frequency_$step" "$OUT_MU/step$S6/by_frequency.json" \
    python -m gd_l2.mu.experimental.mu_by_frequency $CK --lam_max ${LAM[$step]} --out $OUT_MU || continue
  # the newest result with the frequency split (file names end in their start time)
  split_json() { grep -l '^  "split": \[' $OUT_DC/step${S6}_*.json 2> /dev/null | sort | tail -1; }
  dc=$(split_json)
  stage $LOG_DC "direction_curvature_${step}_split" "${dc:-/nonexistent}" \
    python -m one_step.direction_curvature $CK --full full/ckpt_step$S6.pt --lam_max ${LAM[$step]} --split \
      --out $OUT_DC || continue
  dc=$(split_json)
  stage $LOG_ADAM "adam_conditioning_$step" "$OUT_ADAM/step$S6/adam_conditioning.json" \
    python -m adam.experimental.adam_conditioning $CK --full full/ckpt_step$S6.pt --dc_json $dc --mu_dir $OUT_MU \
      --out $OUT_ADAM || continue
done

# ---------------------------------------------------------------- summary
OUT_ADAM=$OUT_ADAM OUT_GROUPS=$OUT_GROUPS python - <<'EOF'
import glob, json, os
print(f"\n{'step':>5} {'lr':>8} {'lam_max(G~)':>12} {'x^T H x':>9} {'% limit':>8} {'kappa~ >=':>10} {'kappa_2 >=':>10}")
for f in sorted(glob.glob(f"{os.environ['OUT_ADAM']}/step*/adam_conditioning.json")):
    a = json.load(open(f))
    if "partial" in a:
        print(f"{a['config']['step']:>5} stopped during Lanczos")
        continue
    lr, b1 = a["adam"]["lr"], a["adam"]["betas"][0]
    h = a["hessian_at_ritz_direction"]["hessian"]
    pct = f"{100 * h * lr * (1 - b1) / (2 + 2 * b1):.0f}%" if lr > 0 else "n/a"
    c0 = next(c for c in a["cutoffs"] if c["min_count"] == 0)
    print(f"{a['config']['step']:>5} {lr:8.5f} {a['lanczos']['ritz_rayleigh_quotient']:12.1f} {h:9.1f} {pct:>8} "
          f"{c0['kappa_adam_lower_bound']:10.2e} {c0['kappa_2_lower_bound']:10.2e}")
for f in sorted(glob.glob(f"{os.environ['OUT_GROUPS']}/*/summary.json")):
    s = json.load(open(f))
    print(f"{s['param']:<32} lambda_max {s['L']['lambda_max']:.4e}")
EOF
echo "===== done $(date), $(( ($(date +%s) - T0) / 60 )) min ====="

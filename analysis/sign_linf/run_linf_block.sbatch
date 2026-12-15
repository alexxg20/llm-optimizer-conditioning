#!/bin/bash
# L_inf of one matrix of the last block (sign_linf/linf_block.py) on one L40S of SCITAS Kuma (course accounts: the
# academic QOS, which the h100 partition does not accept): --mode small (a few
# minutes; stops the job if a check fails), then --mode full (attn.c_q at step 1530: 501 products, 3.0 h; the json is
# rewritten after the restarts and after each certificate). The clone, venv, weights and validation shard are set up as
# in analysis/README.md (Running); env.local.sh is needed only if the weights or shards are outside analysis/.
# Submit from analysis/:
#   sbatch --qos=academic sign_linf/run_linf_block.sbatch
#   PARAM=attn.c_k.weight sbatch --qos=academic sign_linf/run_linf_block.sbatch          # another matrix
#SBATCH --job-name=linf-block
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=12:00:00
#SBATCH --output=sign_linf/logs/linf_block_%j.txt
set -eo pipefail
source ./env.sh
PARAM=${PARAM:-attn.c_q.weight}
STEP=${STEP:-1530}
CKPT=$W8/model_step$(printf %06d "$STEP").safetensors
echo "job $SLURM_JOB_ID on $(hostname): $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)"
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda)"
python -m sign_linf.linf_block --ckpt "$CKPT" --step "$STEP" --shard "$VAL10" --param "$PARAM" --mode small
python -m sign_linf.linf_block --ckpt "$CKPT" --step "$STEP" --shard "$VAL10" --param "$PARAM" --mode full

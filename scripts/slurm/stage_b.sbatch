#!/bin/bash
# Stage (b) on one L40S: env check, 4 open models via vLLM (one process each), HF cross-check.
#SBATCH --job-name=dsyc-stage-b
#SBATCH --partition=gpu
#SBATCH --qos=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/users/%u/outputs/slurm-%x-%j.out
set -uo pipefail
cd "$HOME/directional-sycophancy-medvlm"
export HF_HUB_CACHE=/scratch/users/$USER/hf_cache HF_HUB_OFFLINE=1
export DSYC_DATA=/scratch/users/$USER/data DSYC_OUTPUTS=/scratch/users/$USER/outputs
nvidia-smi
.venv/bin/python -c "import torch, vllm; print('torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0), 'vllm', vllm.__version__)"
for m in medgemma-4b gemma3-4b lingshu-7b qwen25vl-7b; do
  echo "=== $m $(date)"
  .venv/bin/python scripts/run.py configs/runs/stage_b_open.yaml --models "$m" || echo "FAILED $m"
done
echo "=== HF cross-check $(date)"
.venv/bin/python scripts/run.py configs/runs/stage_b_hf_crosscheck.yaml || echo "FAILED hf crosscheck"
echo "=== done $(date)"

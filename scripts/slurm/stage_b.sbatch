#!/bin/bash
# Stage (b) on one L40S; the steps are in scripts/stage_b_open.sh (shared with GCE).
#SBATCH --job-name=dsyc-stage-b
#SBATCH --partition=gpu
#SBATCH --qos=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/users/%u/outputs/slurm-%x-%j.out
set -uo pipefail
cd "$HOME/directional-sycophancy-medvlm"
export HF_HUB_CACHE=/scratch/users/$USER/hf_cache
export DSYC_DATA=/scratch/users/$USER/data DSYC_OUTPUTS=/scratch/users/$USER/outputs
bash scripts/stage_b_open.sh

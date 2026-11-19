#!/bin/bash
# Short GPU sanity check: driver, CUDA visible to torch, vLLM import.
#SBATCH --job-name=dsyc-envcheck
#SBATCH --partition=gpu
#SBATCH --qos=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH --output=/scratch/users/%u/outputs/slurm-%x-%j.out
set -euo pipefail
cd "$HOME/directional-sycophancy-medvlm"
nvidia-smi
.venv/bin/python - <<'PY'
import json, torch, vllm
from dsyc.provenance import env_info
print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0), "bf16", torch.cuda.is_bf16_supported())
print("vllm", vllm.__version__)
print(json.dumps(env_info(), indent=1))
PY

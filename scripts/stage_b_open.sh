#!/bin/bash
# Stage (b), open models on one GPU: env check, 4 open models via vLLM (one process each),
# then the MedGemma HF cross-check. Shared by scripts/slurm/stage_b.sbatch and scripts/gce/vm.sh.
# Expects to run from the repo root with HF_HUB_CACHE, DSYC_DATA and DSYC_OUTPUTS set.
set -uo pipefail
PY="${PY:-.venv/bin/python}"
export HF_HUB_OFFLINE=1
nvidia-smi
"$PY" -c "import torch, vllm; print('torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0), 'vllm', vllm.__version__)"
for m in medgemma-4b gemma3-4b lingshu-7b qwen25vl-7b; do
  echo "=== $m $(date)"
  "$PY" scripts/run.py configs/runs/stage_b_open.yaml --models "$m" || echo "FAILED $m"
done
echo "=== HF cross-check $(date)"
"$PY" scripts/run.py configs/runs/stage_b_hf_crosscheck.yaml || echo "FAILED hf crosscheck"
echo "=== done $(date)"

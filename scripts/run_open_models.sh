#!/bin/bash
# Run every model of a run config on one GPU, one process per model (vLLM frees the GPU between them).
# Usage: bash scripts/run_open_models.sh configs/runs/<run>.yaml
# Expects to run from the repo root with HF_HUB_CACHE, DSYC_DATA and DSYC_OUTPUTS set.
set -uo pipefail
CFG="${1:?usage: run_open_models.sh <run config>}"
PY="${PY:-.venv/bin/python}"
export HF_HUB_OFFLINE=1
nvidia-smi
"$PY" -c "import torch, vllm; print('torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0), 'vllm', vllm.__version__)"
for m in $("$PY" -c "import sys, yaml; print(' '.join(yaml.safe_load(open(sys.argv[1]))['models']))" "$CFG"); do
  echo "=== $m $(date)"
  "$PY" scripts/run.py "$CFG" --models "$m" || echo "FAILED $m"
done
echo "=== done $(date)"

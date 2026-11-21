#!/bin/bash
# Stage (b), open models on one GPU: the 4 open models via vLLM, then the MedGemma HF cross-check.
# Shared by scripts/slurm/stage_b.sbatch and scripts/gce/vm.sh.
# Expects to run from the repo root with HF_HUB_CACHE, DSYC_DATA and DSYC_OUTPUTS set.
set -uo pipefail
PY="${PY:-.venv/bin/python}"
export HF_HUB_OFFLINE=1
bash scripts/run_open_models.sh configs/runs/stage_b_open.yaml | sed '/^=== done/d'
echo "=== HF cross-check $(date)"
"$PY" scripts/run.py configs/runs/stage_b_hf_crosscheck.yaml || echo "FAILED hf crosscheck"
echo "=== done $(date)"

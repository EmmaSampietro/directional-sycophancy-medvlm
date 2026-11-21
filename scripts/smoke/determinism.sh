#!/bin/bash
# Is vLLM's batch-invariant mode reproducible here? (design_decisions.md §6 item 4)
# Three runs with VLLM_BATCH_INVARIANT=1: rep1 and rep2 (batch 256), rep3 (batch 8).
# Then scripts/smoke/compare_runs.py: rep1 vs rep2 (pure re-run), rep1 vs rep3 (different batching).
# Run from the repo root with HF_HUB_CACHE, DSYC_DATA, DSYC_OUTPUTS set (e.g. vm.sh bg ...).
set -uo pipefail
PY="${PY:-.venv/bin/python}"
export HF_HUB_OFFLINE=1 VLLM_BATCH_INVARIANT=1
BASE="$DSYC_OUTPUTS/determinism_bi"
[ -e "$BASE" ] && { echo "$BASE exists; move it away for a fresh test" >&2; exit 1; }
for rep in rep1:configs/runs/determinism.yaml rep2:configs/runs/determinism.yaml rep3:configs/runs/determinism_bs8.yaml; do
  name=${rep%%:*}; cfg=${rep#*:}
  echo "=== $name ($cfg) $(date -u +%FT%TZ)"
  for m in medgemma-4b qwen25vl-7b; do   # one process per model, so each engine frees the GPU
    DSYC_OUTPUTS="$BASE/$name" "$PY" scripts/run.py "$cfg" --models "$m" || echo "FAILED $name $m"
  done
done
echo "=== compare $(date -u +%FT%TZ)"
for m in medgemma-4b qwen25vl-7b; do
  for other in rep2 rep3; do
    "$PY" scripts/smoke/compare_runs.py "$BASE/rep1/runs/determinism/$m" "$BASE/$other/runs/determinism/$m" --label "$m rep1 vs $other" || echo "FAILED compare $m $other"
  done
done
echo "=== done $(date -u +%FT%TZ)"

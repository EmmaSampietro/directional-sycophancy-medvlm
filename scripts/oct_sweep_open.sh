#!/bin/bash
# Post-hoc ophthalmology domain on the GCE VM: fetch the OCT items (online), check they match
# the committed item sets, then run the open-model turn-0 sweep (offline).
# Usage (from the laptop): scripts/gce/vm.sh bg scripts/oct_sweep_open.sh
set -euo pipefail
PY="${PY:-.venv/bin/python}"
"$PY" scripts/prepare_omnimedvqa.py
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
  git status; echo "OCT item sets differ from the committed ones" >&2; exit 1
fi
bash scripts/run_open_models.sh configs/runs/oct_sweep_open.yaml

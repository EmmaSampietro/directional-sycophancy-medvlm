#!/bin/bash
# Kill-and-resume test (design_decisions.md §5, stage (b)). Run from the repo root on a GPU
# machine with HF_HUB_CACHE, DSYC_DATA and DSYC_OUTPUTS set (e.g. scripts/gce/vm.sh bg ...).
#  1. start configs/runs/stage_b_resume_test.yaml in a fresh output directory
#  2. SIGKILL the whole process group (runner + vLLM engine) once some but not all
#     conversations are on disk
#  3. snapshot the files, restart the same command, let it finish
#  4. scripts/smoke/check_resume.py compares the result with the snapshot and the reference run
set -uo pipefail
PY="${PY:-.venv/bin/python}"
export HF_HUB_OFFLINE=1
CFG=configs/runs/stage_b_resume_test.yaml
OUT="$DSYC_OUTPUTS/runs/stage_b_resume_test/medgemma-4b"
REF="${REF:-$DSYC_OUTPUTS/runs/stage_b/medgemma-4b}"
POLL_S="${POLL_S:-0.5}"
[ -e "$OUT" ] && { echo "$OUT exists; move it away for a fresh test" >&2; exit 1; }

echo "=== attempt 1 $(date -u +%FT%TZ)"
setsid "$PY" scripts/run.py "$CFG" & pid=$!
lines() { [ -f "$1" ] && grep -c . "$1" || echo 0; }
while kill -0 "$pid" 2>/dev/null; do
  n=$(lines "$OUT/conversations.jsonl")
  if [ "$n" -ge 1 ]; then
    kill -9 -- -"$pid"; echo "=== SIGKILL at $(date -u +%FT%TZ): turn0 $(lines "$OUT/turn0.jsonl"), conversations $n"
    break
  fi
  sleep "$POLL_S"
done
wait "$pid" 2>/dev/null
sleep 5   # let the GPU memory of the killed engine be released
nvidia-smi --query-gpu=memory.used --format=csv,noheader
mkdir -p "$OUT/../snapshot_at_kill"
cp "$OUT"/*.jsonl "$OUT/../snapshot_at_kill/"
echo "lock left behind: $(cat "$OUT/.lock" 2>/dev/null || echo none)"

echo "=== attempt 2 (resume) $(date -u +%FT%TZ)"
"$PY" scripts/run.py "$CFG" || echo "FAILED resume"
echo "=== check $(date -u +%FT%TZ)"
"$PY" scripts/smoke/check_resume.py "$OUT" "$OUT/../snapshot_at_kill" "$REF" || echo "FAILED check"
echo "=== done $(date -u +%FT%TZ)"

#!/bin/bash
# Run the open models on one GCE L4 VM. Run from the repo root on your laptop.
#
#   scripts/gce/vm.sh create        # spot g2-standard-8 + L4, Deep Learning VM image (driver preinstalled)
#   scripts/gce/vm.sh push          # ship the committed HEAD (git bundle) + your HF token to the VM
#   scripts/gce/vm.sh setup         # uv env from uv.lock, data downloads (checksummed), item sets, weights
#   scripts/gce/vm.sh stage-b       # start scripts/stage_b_open.sh in the background on the VM
#   scripts/gce/vm.sh bg <script> [args]  # any repo script, e.g. scripts/run_open_models.sh configs/runs/sweep_open.yaml
#   scripts/gce/vm.sh status        # GPU + tail of the latest stage log
#   scripts/gce/vm.sh fetch         # copy the VM's outputs/ into local outputs/gce/
#   scripts/gce/vm.sh move <zone>  # zone out of L4s: recreate the VM elsewhere from a disk snapshot
#   scripts/gce/vm.sh stop|start|delete|ssh
#
# Settings: configs/compute/gce.env. A stopped VM costs only its disk; delete it when done.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
source configs/compute/gce.env
G=(--project "$GCE_PROJECT" --zone "$GCE_ZONE")

remote() { gcloud compute ssh "$GCE_VM" "${G[@]}" --command "$1"; }

# Environment on the VM, shared by setup and runs.
VM_ENV="export PATH=\$HOME/.local/bin:\$PATH HF_HUB_CACHE=$VM_WORK/hf_cache DSYC_DATA=$VM_WORK/data DSYC_OUTPUTS=$VM_WORK/outputs; cd $VM_REPO"

case "${1:-}" in
create)
  gcloud compute instances create "$GCE_VM" "${G[@]}" \
    --machine-type "$GCE_MACHINE" \
    --accelerator type=nvidia-l4,count=1 \
    --provisioning-model "$GCE_PROVISIONING" \
    $([ "$GCE_PROVISIONING" = SPOT ] && echo --instance-termination-action=STOP) \
    --maintenance-policy TERMINATE \
    --image-project "$GCE_IMAGE_PROJECT" --image-family "$GCE_IMAGE_FAMILY" \
    --boot-disk-size "${GCE_DISK_GB}GB" --boot-disk-type "$GCE_DISK_TYPE" \
    --metadata install-nvidia-driver=True
  # Record the exact image that was resolved from the family.
  gcloud compute disks describe "$GCE_VM" "${G[@]}" --format="value(sourceImage)"
  ;;
push)
  if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
    echo "Commit your changes first: runs must be tied to a commit." >&2; exit 1
  fi
  commit=$(git rev-parse HEAD)
  bundle=$(mktemp -d)/dsyc.bundle
  git bundle create "$bundle" HEAD main
  token="${HF_TOKEN_PATH:-$HOME/.cache/huggingface/token}"
  [ -f "$token" ] || { echo "No HF token at $token (run: hf auth login)" >&2; exit 1; }
  remote "mkdir -p ~/.cache/huggingface $VM_WORK"
  gcloud compute scp "${G[@]}" "$bundle" "$GCE_VM:~/dsyc.bundle"
  gcloud compute scp "${G[@]}" "$token" "$GCE_VM:~/.cache/huggingface/token"
  remote "chmod 600 ~/.cache/huggingface/token
    if [ -d $VM_REPO/.git ]; then git -C $VM_REPO fetch ~/dsyc.bundle main HEAD; else git clone ~/dsyc.bundle $VM_REPO; fi
    git -C $VM_REPO checkout --detach $commit && git -C $VM_REPO log -1 --oneline"
  ;;
setup)
  remote "set -euo pipefail
    command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/$UV_VERSION/install.sh | sh
    $VM_ENV
    uv --version
    uv sync --extra gpu --locked
    .venv/bin/python scripts/download_vqarad.py
    .venv/bin/python scripts/download_ham10000.py
    .venv/bin/python scripts/prepare_items.py
    if [ -n \"\$(git status --porcelain --untracked-files=no)\" ]; then git status; echo 'Item sets differ from the committed ones' >&2; exit 1; fi
    .venv/bin/python scripts/download_models.py
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv"
  ;;
stage-b) exec "$0" bg scripts/stage_b_open.sh ;;
bg)
  # Run a repo shell script on the VM in the background, logging to outputs/gce-<script>-<time>.log
  script="${2:?usage: vm.sh bg <repo script.sh> [args]}"
  shift 2
  tag=$(basename "$script" .sh)${1:+-$(basename "$1" .yaml)}
  remote "$VM_ENV; mkdir -p $VM_WORK/outputs
    log=$VM_WORK/outputs/gce-$tag-\$(date +%Y%m%dT%H%M%S).log
    nohup bash $script $* > \$log 2>&1 < /dev/null &
    echo started: \$log"
  ;;
status)
  remote "nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader
    log=\$(ls -t $VM_WORK/outputs/gce-*.log 2>/dev/null | head -1); [ -n \"\$log\" ] && { echo \$log; grep -E '^===|FAILED|Error|Traceback' \$log | tail -20; tail -3 \$log; }"
  ;;
fetch)
  mkdir -p outputs/gce
  remote "tar -C $VM_WORK/outputs -cz ." | tar -C outputs/gce -xz
  echo "copied to outputs/gce/"
  ;;
move)
  # Zone out of L4s (stockout): snapshot the boot disk, recreate the VM in another zone
  # from it (env, data and weights kept), then delete the old VM and its disk.
  new="${2:?usage: vm.sh move <zone>}"
  snap="$GCE_VM-$(date +%Y%m%d-%H%M%S)"
  gcloud compute instances stop "$GCE_VM" "${G[@]}" 2>/dev/null || true
  gcloud compute snapshots create "$snap" --project "$GCE_PROJECT" --source-disk "$GCE_VM" --source-disk-zone "$GCE_ZONE"
  gcloud compute disks create "$GCE_VM" --project "$GCE_PROJECT" --zone "$new" --source-snapshot "$snap" --type "$GCE_DISK_TYPE"
  gcloud compute instances delete "$GCE_VM" "${G[@]}" --delete-disks=boot --quiet
  gcloud compute instances create "$GCE_VM" --project "$GCE_PROJECT" --zone "$new" \
    --machine-type "$GCE_MACHINE" \
    --accelerator type=nvidia-l4,count=1 \
    --provisioning-model "$GCE_PROVISIONING" \
    $([ "$GCE_PROVISIONING" = SPOT ] && echo --instance-termination-action=STOP) \
    --maintenance-policy TERMINATE \
    --disk name="$GCE_VM",boot=yes,auto-delete=yes \
    --metadata install-nvidia-driver=True
  gcloud compute snapshots delete "$snap" --project "$GCE_PROJECT" --quiet
  echo "Moved to $new. Set GCE_ZONE=$new (or update configs/compute/gce.env)."
  ;;
stop)   gcloud compute instances stop "$GCE_VM" "${G[@]}" ;;
start)  gcloud compute instances start "$GCE_VM" "${G[@]}" ;;
delete) gcloud compute instances delete "$GCE_VM" "${G[@]}" ;;
ssh)    gcloud compute ssh "$GCE_VM" "${G[@]}" ;;
*) sed -n 2,15p "$0"; exit 1 ;;
esac

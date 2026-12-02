#!/usr/bin/env bash
# Resume retains the checkpoint world size and locked training settings.
set -euo pipefail
PROJECT_DIR="${SYNART_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd -- "$PROJECT_DIR"
: "${CHECKPOINT:?Set CHECKPOINT explicitly for resume}"
source scripts/slurm/common_multi_gpu.sh
[[ -f "$CHECKPOINT" ]] || { echo "Checkpoint missing: $CHECKPOINT" >&2; exit 2; }
# The trainer enforces require_best_on_resume and checkpoint compatibility.
"$PY" -m torch.distributed.run --standalone --nnodes=1 \
    --nproc_per_node="$NPROC_PER_NODE" --max-restarts=0 \
    run.py train --config "$CONFIG_PATH" --resume "$CHECKPOINT"

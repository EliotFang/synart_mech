#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="${SYNART_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd -- "$PROJECT_DIR"
: "${CHECKPOINT:?Set CHECKPOINT explicitly for validation}"
source scripts/slurm/common_multi_gpu.sh
: "${VALIDATION_MANIFEST:?Set validation_manifest in config or VALIDATION_MANIFEST}"
synart_evaluate_multi_gpu validation "$CHECKPOINT" "$VALIDATION_MANIFEST" \
    "${REPORT:-$RUN_DIR/validation_full.json}" "${SELECT_BEST:-0}"

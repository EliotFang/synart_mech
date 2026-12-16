#!/usr/bin/env bash
# Test is an independent evaluation and never selects a checkpoint.
set -euo pipefail
PROJECT_DIR="${SYNART_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd -- "$PROJECT_DIR"
: "${CHECKPOINT:?Set CHECKPOINT explicitly for test}"
: "${TEST_MANIFEST:?Set TEST_MANIFEST explicitly to a held-out test manifest}"
source scripts/slurm/common_multi_gpu.sh
synart_evaluate_multi_gpu test "$CHECKPOINT" "$TEST_MANIFEST" \
    "${REPORT:-$RUN_DIR/test_full.json}" 0

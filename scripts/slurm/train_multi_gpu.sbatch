#!/usr/bin/env bash
# Resource flags are supplied explicitly at submission; no site-specific defaults.
set -euo pipefail
PROJECT_DIR="${SYNART_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd -- "$PROJECT_DIR"
source scripts/slurm/common_multi_gpu.sh
# Scratch must not silently reuse a populated run directory.
if [[ -d "$RUN_DIR" ]] && [[ -n "$(find "$RUN_DIR" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
    echo 'Scratch training requires a new or empty output_dir.' >&2
    exit 2
fi
"$PY" -m torch.distributed.run --standalone --nnodes=1 \
    --nproc_per_node="$NPROC_PER_NODE" --max-restarts=0 \
    run.py train --config "$CONFIG_PATH"

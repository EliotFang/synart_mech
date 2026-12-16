#!/usr/bin/env bash
# Resources are supplied by submit_slurm.py or explicit sbatch/environment options.
: "${CONFIG_PATH:?Set CONFIG_PATH to your local training JSON}"
: "${NPROC_PER_NODE:?Set NPROC_PER_NODE to the allocated GPU count}"
: "${SLURM_CPUS_PER_TASK:?Submit with an explicit --cpus-per-task allocation}"
[[ "$NPROC_PER_NODE" =~ ^[1-9][0-9]*$ ]] || { echo 'Invalid NPROC_PER_NODE.' >&2; return 2; }
[[ "$SLURM_CPUS_PER_TASK" =~ ^[1-9][0-9]*$ ]] || { echo 'Invalid CPU allocation.' >&2; return 2; }
[[ -f "$CONFIG_PATH" ]] || { echo "Config missing: $CONFIG_PATH" >&2; return 2; }
source ./gpu_env.sh || return $?
export PYTHONUNBUFFERED=1
# Do not infer a GPU count from machine inventory: it may exceed this job's quota.
"$PY" - "$NPROC_PER_NODE" "$SLURM_CPUS_PER_TASK" "$CONFIG_PATH" <<'PYCODE'
import json
import sys
from pathlib import Path
import torch
processes, cpus = map(int, sys.argv[1:3])
config = json.loads(Path(sys.argv[3]).read_text(encoding='utf-8-sig'))
if torch.cuda.device_count() != processes:
    raise SystemExit('Visible CUDA device count must equal NPROC_PER_NODE; check Slurm GPU allocation/isolation.')
if cpus < processes or int(config['cpu_threads']) * processes > cpus:
    raise SystemExit('CPU allocation is smaller than GPU processes * cpu_threads in config.')
if str(config.get('device', 'cpu')) != 'cuda':
    raise SystemExit('GPU Slurm jobs require device="cuda" in the selected config.')
PYCODE
[[ $? -eq 0 ]] || return 2
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-$((SLURM_CPUS_PER_TASK / NPROC_PER_NODE))}"
mapfile -t _synart_fields < <("$PY" - "$CONFIG_PATH" <<'PYCODE'
import json
import sys
from pathlib import Path
path = Path(sys.argv[1]).expanduser().resolve()
config = json.loads(path.read_text(encoding='utf-8-sig'))
def absolute(value):
    return str((path.parent / Path(value).expanduser()).resolve())
print(absolute(config['output_dir']))
print(absolute(config['validation_manifest']) if config.get('validation_manifest') else '')
print(int(config.get('max_atoms', 256)))
print(int(config.get('ddp_timeout_seconds', 1800)))
print(int(config.get('evaluation_batch_size', 1)))
print(int(config.get('evaluation_center_top_k', 32)))
PYCODE
)
[[ ${#_synart_fields[@]} -eq 6 ]] || { echo 'Cannot resolve config fields.' >&2; return 2; }
RUN_DIR="${_synart_fields[0]}"
VALIDATION_MANIFEST="${VALIDATION_MANIFEST:-${_synart_fields[1]}}"
EVAL_MAX_ATOMS="${EVAL_MAX_ATOMS:-${_synart_fields[2]}}"
TIMEOUT_SECONDS="${TIMEOUT_SECONDS:-${_synart_fields[3]}}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-${_synart_fields[4]}}"
EVAL_CENTER_TOP_K="${EVAL_CENTER_TOP_K:-${_synart_fields[5]}}"
unset _synart_fields
synart_evaluate_multi_gpu() {
    local split="$1" checkpoint="$2" manifest="$3" report="$4" select_best="$5"
    [[ -f "$checkpoint" && -f "$manifest" ]] || { echo 'Checkpoint and manifest must exist.' >&2; return 2; }
    local args=(run.py evaluate --distributed --all --split "$split"
        --checkpoint "$checkpoint" --manifest "$manifest" --output "$report"
        --device cuda --batch-size "$EVAL_BATCH_SIZE" --max-atoms "$EVAL_MAX_ATOMS"
        --center-top-k "$EVAL_CENTER_TOP_K" --timeout-seconds "$TIMEOUT_SECONDS")
    if [[ "$select_best" == 1 ]]; then
        [[ "$split" == validation ]] || { echo 'Test cannot select best.pt.' >&2; return 2; }
        args+=(--select-best-dir "$RUN_DIR")
    fi
    "$PY" -m torch.distributed.run --standalone --nnodes=1 \
        --nproc_per_node="$NPROC_PER_NODE" --max-restarts=0 "${args[@]}"
}

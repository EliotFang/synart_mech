#!/usr/bin/env bash
#SBATCH --job-name=synart-preprocess
#SBATCH --nodes=1
#SBATCH --ntasks=1

# Submit from the repository root. Choose CPU count, memory, partition and time
# on the sbatch command line; they are not tied to one machine or account.
set -euo pipefail
if [[ $# -lt 3 ]]; then
  echo "Usage: sbatch [resources] scripts/slurm/preprocess_cpu.sbatch CONFIG INPUT OUTPUT_DIR [prepare options]" >&2
  exit 2
fi
CONFIG=$1
INPUT=$2
OUTPUT=$3
shift 3
PYTHON_BIN=${PYTHON_BIN:-python}
# Slurm may spool this script elsewhere, so BASH_SOURCE is not the project root.
cd "${SLURM_SUBMIT_DIR:?Submit this script using sbatch from the repository root}"
if [[ ! -f run.py ]]; then
  echo "Submit from the synart_mech repository root (run.py is required)." >&2
  exit 2
fi
srun --ntasks=1 "$PYTHON_BIN" run.py prepare --config "$CONFIG" --input "$INPUT" --output-dir "$OUTPUT" "$@"

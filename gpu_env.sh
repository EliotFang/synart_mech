#!/usr/bin/env bash
# Source only. Select an existing Python/CUDA environment; never install software.
if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
    echo 'Use: source ./gpu_env.sh' >&2
    exit 2
fi
if [[ -n ${CUDA_MODULE:-} ]]; then
    type module >/dev/null 2>&1 || { echo 'CUDA_MODULE requires the site module command.' >&2; return 2; }
    module load "$CUDA_MODULE" || return $?
fi
if [[ -n ${PYTHON_BIN:-} ]]; then
    PY="$(command -v -- "$PYTHON_BIN")" || { echo 'PYTHON_BIN is not executable.' >&2; return 2; }
elif command -v python >/dev/null 2>&1; then
    PY="$(command -v python)"
elif command -v python3 >/dev/null 2>&1; then
    PY="$(command -v python3)"
else
    echo 'Activate a compatible environment or set PYTHON_BIN.' >&2
    return 2
fi
[[ -x "$PY" ]] || { echo "Python is not executable: $PY" >&2; return 2; }
export PY PYTHON_BIN="$PY"
# NVIDIA wheel libraries can be namespace packages with no __file__.
_synart_vendor_libs="$("$PY" - <<'PYCODE'
import importlib.util
from pathlib import Path
paths = []
for name in ('nvidia.cudnn', 'nvidia.nccl'):
    try:
        spec = importlib.util.find_spec(name)
    except (ImportError, ModuleNotFoundError, ValueError):
        spec = None
    for root in ([] if spec is None else list(spec.submodule_search_locations or [])):
        library = Path(root) / 'lib'
        if library.is_dir():
            paths.append(str(library))
print(':'.join(paths))
PYCODE
)" || return $?
_synart_cuda_root="${CUDA_HOME:-${CUDA_PATH:-}}"
if [[ -z "$_synart_cuda_root" ]] && command -v nvcc >/dev/null 2>&1; then
    _synart_cuda_root="$(cd -- "$(dirname -- "$(command -v nvcc)")/.." && pwd)"
fi
_synart_extra_libs="$_synart_vendor_libs"
for _synart_lib in "$_synart_cuda_root/extras/CUPTI/lib64" "$_synart_cuda_root/lib64"; do
    if [[ -n "$_synart_cuda_root" && -d "$_synart_lib" ]]; then
        _synart_extra_libs="${_synart_extra_libs:+$_synart_extra_libs:}$_synart_lib"
    fi
done
if [[ -n "$_synart_extra_libs" ]]; then
    export LD_LIBRARY_PATH="$_synart_extra_libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
unset _synart_vendor_libs _synart_cuda_root _synart_extra_libs _synart_lib

#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

if [[ -z "${PY:-}" ]]; then
    PY=python
    if [[ -x .venv/bin/python ]]; then PY=.venv/bin/python; fi
fi

for arg in "$@"; do
    case "$arg" in
        --dry-run|-h|--help) exec "$PY" -u -m scripts.prism_recovery_grid "$@" ;;
    esac
done

source scripts/grid_lock.sh
acquire_grid_lock "PRISM recovery grid"
exec "$PY" -u -m scripts.prism_recovery_grid "$@"

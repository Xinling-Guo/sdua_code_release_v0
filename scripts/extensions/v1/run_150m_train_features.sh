#!/usr/bin/env bash
set -euo pipefail
p=reports/expansion_execution_2026-11-20
export PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.60
for stage in train validation; do
    flock -x "$p/gpu.lock" /usr/bin/time -v .venv-esm-gpu/bin/python "$p/extract_150m_bounded.py" "$stage"
done

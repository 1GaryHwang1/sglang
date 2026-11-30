#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../../../python"

POLICY="${1:-fcfs}"
MODEL_PATH="${2:-/models/Qwen3-0.6B}"
if [[ "$POLICY" == shortest_prefill_first ]]; then
  POLICY=shortest-prefill-first
fi

export SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python
unset SGLANG_SCHEDULE_SWITCH_TRACE

exec python -m sglang.launch_server \
  --model-path "$MODEL_PATH" \
  --host 0.0.0.0 \
  --port "${PORT:-30000}" \
  --schedule-policy "$POLICY" \
  --mem-fraction-static 0.704 \
  --max-total-tokens 131072 \
  --chunked-prefill-size 4096 \
  --max-prefill-tokens 16384 \
  --enable-metrics \
  --load-snapshot-publish-interval 1 \
  "${@:3}"

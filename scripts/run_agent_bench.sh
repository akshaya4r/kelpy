#!/usr/bin/env bash
# Run every agent-bench condition, then evaluate. Meant to run overnight.
# Resumable: if it stops, run it again and it continues where it left off.
#
#   ollama pull qwen2.5:7b && ollama pull qwen2.5:3b
#   bash scripts/run_agent_bench.sh
set -euo pipefail

MODEL="${MODEL:-ollama_chat/qwen2.5:7b}"
SWAP_MODEL="${SWAP_MODEL:-ollama_chat/qwen2.5:3b}"
N="${N:-350}"
DRIFT_AT="${DRIFT_AT:-250}"
OUT="${OUT:-runs}"

for kind in none tool_failure tool_schema input_shift prompt_edit model_swap; do
  python -m kelpy.bench.agent.run --drift "$kind" --n "$N" --drift-at "$DRIFT_AT" \
    --model "$MODEL" --drift-model "$SWAP_MODEL" --out "$OUT/$kind.jsonl"
done

python -m kelpy.bench.agent.evaluate "$OUT"/*.jsonl --out results/agent

#!/bin/bash
# vLLM static LoRA modules: https://docs.vllm.ai/en/stable/features/lora/
set -euo pipefail
action=$1 py=$2 bundle=$3 output=$4
case "$action" in
  start)
    base=Qwen/Qwen3.5-4B
    revision=$("$py" -c 'from prepare import BASE_REVISION; print(BASE_REVISION)')
    printf '%s\n' "$(date +%s.%N)" > "$output/server-start.txt"
    exec "${py%/*}/vllm" serve "$base" --revision "$revision" \
      --host 127.0.0.1 --port 8000 --disable-uvicorn-access-log --tokenizer "$bundle/tokenizer" \
      --chat-template "$bundle/tokenizer/chat_template.jinja" --chat-template-content-format string \
      --language-model-only --max-model-len 4096 --max-num-seqs 64 \
      --disable-prefix-caching --generation-config vllm \
      --enable-lora --max-lora-rank 16 --max-loras 1 --max-cpu-loras 2 \
      --lora-modules "json-extraction=$bundle/adapters/json-extraction" \
        "document-type-classification=$bundle/adapters/document-type-classification"
    ;;
  smoke)
    task=$5 rate=$6 server_pid=$7
    timing=()
    if [[ $task == json-extraction ]]; then
      until [[ -s "$output/server-start.txt" ]]; do
        kill -0 "$server_pid"
        sleep 1
      done
      timing=(--server-started "$(cat "$output/server-start.txt")")
    fi
    "$py" -B -u "$bundle/load.py" "$task" "$bundle/$task/requests.jsonl" \
      --model "$task" --rate-cents "$rate" --smoke --wait-ready 900 --server-pid "$server_pid" \
      --check-template --rendered "$bundle/$task/rendered.txt" \
      --out "$output/$task/smoke.json" "${timing[@]}"
    ;;
  *) exit 64 ;;
esac

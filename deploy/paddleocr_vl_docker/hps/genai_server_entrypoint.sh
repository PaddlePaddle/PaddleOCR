#!/usr/bin/env sh

set -eu

CONFIG="${PIPELINE_CONFIG:-/config/pipeline_config.yaml}"
VLM_SERVER_CONFIG="${1:-}"

VLM_NAME=$(
    grep -A5 'module_name: vl_recognition' "$CONFIG" \
        | grep 'model_name:' \
        | head -1 \
        | awk '{print $2}'
)

if [ -z "$VLM_NAME" ]; then
    echo "Failed to read VLM name from ${CONFIG}" >&2
    exit 1
fi

set -- \
    --model_name "$VLM_NAME" \
    --host 0.0.0.0 \
    --port 8080 \
    --backend vllm

if [ "$VLM_NAME" = "PaddleOCR-VL-1.8-0.9B" ] && [ -n "$VLM_SERVER_CONFIG" ]; then
    set -- "$@" --backend_config "$VLM_SERVER_CONFIG"
fi

exec paddleocr genai_server "$@"

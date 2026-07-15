#!/usr/bin/env bash
# Build a TensorRT FP16 engine from the exported ONNX model.
#
# Usage:
#   ./scripts/build_engine.sh [onnx_path] [engine_path]
#
# Shape profile is configurable via env vars and must stay in sync with
# the server (MAX_BATCH_SIZE / MAX_LENGTH in docker-compose.yml).

set -euo pipefail

ONNX_PATH="${1:-/models/model.onnx}"
ENGINE_PATH="${2:-/models/model.plan}"

MAX_BATCH_SIZE="${MAX_BATCH_SIZE:-32}"
MAX_LENGTH="${MAX_LENGTH:-512}"
OPT_BATCH_SIZE="${OPT_BATCH_SIZE:-8}"
OPT_LENGTH="${OPT_LENGTH:-128}"
WORKSPACE_MB="${WORKSPACE_MB:-4096}"

if [[ ! -f "${ONNX_PATH}" ]]; then
  echo "ONNX model not found at ${ONNX_PATH}; run scripts/export_onnx.py first" >&2
  exit 1
fi

trtexec \
  --onnx="${ONNX_PATH}" \
  --saveEngine="${ENGINE_PATH}" \
  --fp16 \
  --minShapes=input_ids:1x8,attention_mask:1x8 \
  --optShapes=input_ids:${OPT_BATCH_SIZE}x${OPT_LENGTH},attention_mask:${OPT_BATCH_SIZE}x${OPT_LENGTH} \
  --maxShapes=input_ids:${MAX_BATCH_SIZE}x${MAX_LENGTH},attention_mask:${MAX_BATCH_SIZE}x${MAX_LENGTH} \
  --memPoolSize=workspace:${WORKSPACE_MB}

echo "Engine saved to ${ENGINE_PATH}"
echo "Profile: batch 1-${MAX_BATCH_SIZE}, sequence 8-${MAX_LENGTH} (opt ${OPT_BATCH_SIZE}x${OPT_LENGTH})"

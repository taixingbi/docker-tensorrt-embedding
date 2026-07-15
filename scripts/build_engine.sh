#!/usr/bin/env bash
# Build a TensorRT FP16 engine from the exported ONNX model.
#
# Usage:
#   ./scripts/build_engine.sh [onnx_path] [engine_path]
#
# Defaults match the container layout (/models).

set -euo pipefail

ONNX_PATH="${1:-/models/model.onnx}"
ENGINE_PATH="${2:-/models/model.plan}"

trtexec \
  --onnx="${ONNX_PATH}" \
  --saveEngine="${ENGINE_PATH}" \
  --fp16 \
  --minShapes=input_ids:1x8,attention_mask:1x8 \
  --optShapes=input_ids:8x128,attention_mask:8x128 \
  --maxShapes=input_ids:32x512,attention_mask:32x512 \
  --memPoolSize=workspace:4096

echo "Engine saved to ${ENGINE_PATH}"

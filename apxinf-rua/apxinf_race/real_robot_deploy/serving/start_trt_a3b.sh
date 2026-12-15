#!/usr/bin/env bash
# start_trt_a3b.sh - TensorRT-Edge-LLM Qwen3.6-35B-A3B baseline server WITHOUT speculative decoding on Jetson Thor.
# Usage:
#   EDGELLM_ROOT=/path/to/edgellm TRT_MODEL_DIR=/path/to/Qwen3.6-35B-A3B-NVFP4 \
#     bash serving/start_trt_a3b.sh [port=18800]
set -uo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
DEPLOY_ROOT=$(cd "$SCRIPT_DIR/.." && pwd)

PORT=${1:-18800}
EL=${EDGELLM_ROOT:-}
MODEL=${TRT_MODEL_DIR:-${APXINF_MODEL_DIR:-${MODEL_DIR:-}}}
X=${TRT_WORK_DIR:-$DEPLOY_ROOT/trt_cache}

if [ -z "$EL" ] || [ ! -d "$EL" ]; then
  echo "start_trt_a3b: set EDGELLM_ROOT to your TensorRT-Edge-LLM installation directory" >&2
  exit 2
fi
if [ -z "$MODEL" ] || [ ! -d "$MODEL" ]; then
  echo "start_trt_a3b: set TRT_MODEL_DIR to your local Qwen3.6-35B-A3B-NVFP4 checkpoint directory" >&2
  exit 2
fi

mkdir -p "$X/cache" "$X/logs"
export VENV="${TRT_VENV:-$EL/venv-0.12}"
export TRT_PACKAGE_DIR="${TRT_PACKAGE_DIR:-$EL/sdk-7.2}"
export CUDA_HOME="${CUDA_HOME:-$TRT_PACKAGE_DIR/root/usr/local/cuda-13.2}"
export PATH="$VENV/bin:$PATH"
export LD_LIBRARY_PATH="$TRT_PACKAGE_DIR/lib:$CUDA_HOME/targets/sbsa-linux/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$TRT_PACKAGE_DIR/root/usr/lib/python3.12/dist-packages"
export PYTHONDONTWRITEBYTECODE=1 NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
unset EDGELLM_PLUGIN_PATH BUILD_DIR

if [ -n "${THOR_GPU_GUARD_LOCK:-}" ] && [ -f "$THOR_GPU_GUARD_LOCK" ]; then
  exec 9<"$THOR_GPU_GUARD_LOCK"
  flock -n 9 || { echo "start_trt_a3b: Thor GPU guard is held; not starting"; exit 1; }
fi
ss -Hltn "sport = :$PORT" | grep -q . && { echo "start_trt_a3b: port $PORT is busy"; exit 3; }

cd "$X"
LOG=$X/logs/trtedge_$(date -u +%Y%m%dT%H%M%SZ).log
echo "$LOG" > "$X/logs/current_log"
exec "$VENV/bin/trtedge" serve "$MODEL" --served-model-name "${SERVED_MODEL_NAME:-qwen3.6-35b-a3b-nvfp4}" --host 127.0.0.1 --port "$PORT" \
  --cache-dir "$X/cache" --max-batch-size 1 --max-input-len 131072 --max-kv-cache-capacity 131072 --max-image-tokens 40960 \
  --max-image-tokens-per-image 1024 --enable-context-reuse --enable-auto-tool-choice --tool-call-parser qwen3_xml > "$LOG" 2>&1

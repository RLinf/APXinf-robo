#!/usr/bin/env bash
# start_apxinf_a3b.sh - Optimized ApxInf Qwen3.6-35B-A3B server for FR3 real-robot & E2E serving on Jetson Thor.
# Usage:
#   APXINF_MODEL_DIR=/path/to/Qwen3.6-35B-A3B-NVFP4 bash serving/start_apxinf_a3b.sh [port=18801]
#
# Optional environment variables:
#   APXINF_BIN          Path to compiled `apxinf` release binary (defaults to repo submodule build `apxinf/target/release/apxinf`)
#   APXINF_RECIPES_DIR  Autotuned kernel recipe directory (defaults to `$DEPLOY_ROOT/work/recipes`)
#   APXINF_PYTHON       Python binary for tokenizer/vision processor helpers (defaults to `python3`)
#   THOR_GPU_GUARD_LOCK Optional flock file path for shared-GPU mutual exclusion
set -uo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
DEPLOY_ROOT=$(cd "$SCRIPT_DIR/.." && pwd)
REPO_ROOT=$(cd "$DEPLOY_ROOT/../../.." && pwd)

PORT=${1:-18801}
MODEL=${APXINF_MODEL_DIR:-${MODEL_DIR:-}}
if [ -z "$MODEL" ] || [ ! -d "$MODEL" ]; then
  echo "start_apxinf_a3b: set APXINF_MODEL_DIR to your local Qwen3.6-35B-A3B-NVFP4 checkpoint directory" >&2
  exit 2
fi

SERVER=${APXINF_BIN:-$REPO_ROOT/apxinf/target/release/apxinf}
if [ ! -x "$SERVER" ]; then
  echo "start_apxinf_a3b: apxinf binary not found at $SERVER (build submodule or set APXINF_BIN)" >&2
  exit 2
fi

WORK_DIR=${APXINF_WORK_DIR:-$DEPLOY_ROOT/work}
REC=${APXINF_RECIPES_DIR:-${RECIPES:-$WORK_DIR/recipes}}

if [ -n "${THOR_GPU_GUARD_LOCK:-}" ] && [ -f "$THOR_GPU_GUARD_LOCK" ]; then
  exec 8<"$THOR_GPU_GUARD_LOCK"
  flock -n 8 || { echo "start_apxinf_a3b: Thor GPU guard is held; not starting"; exit 1; }
fi

ss -Hltn "sport = :$PORT" | grep -q . && { echo "start_apxinf_a3b: port $PORT is busy"; exit 3; }
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null | awk -F', ' '$2+0 > 1000' | grep -q . && {
  echo "start_apxinf_a3b: another model process is on the GPU; not starting"
  exit 4
}

mkdir -p "$WORK_DIR/logs" "$REC"
LOG=$WORK_DIR/logs/apxinf_fr3_$(date -u +%Y%m%dT%H%M%SZ).log
echo "$LOG" > "$WORK_DIR/logs/current_log_fr3"

export PATH="/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH"
export APXINF_PYTHON=${APXINF_PYTHON:-$(command -v python3)}
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

# Verified Jetson Thor low-latency configuration (MTP depth=3, 4-row batched verification, high-budget vision patches)
export APXINF_AIOS_TIMELINE=1
export APXINF_TOOL_CALL_LENIENT=1
export APXINF_MAX_IMAGES=${APXINF_MAX_IMAGES:-32}
export APXINF_IMAGE_PATCH_BUDGET=${APXINF_IMAGE_PATCH_BUDGET:-32768}
export APXINF_QWEN35_CUDA_GRAPHS=1 APXINF_QWEN35_GRAPH_GDN=full
export APXINF_NVFP4_A16_WMMA=1 APXINF_NVFP4_A16_WMMA_TILE_N=128
export APXINF_NVFP4_A16_WMMA_MIN_ROWS=4 APXINF_NVFP4_A16_M1_STAGE_ALL=1
export APXINF_FA2_PACKED_GQA=0 APXINF_QWEN35_W4A16_SHARED=0
export APXINF_QWEN35_MTP_FIXED_DEPTH=3 APXINF_NVTX=0
export APXINF_QWEN35_MTP_SPLIT_KV=1
export APXINF_QWEN35_MTP_DRAFT_KV_SUFFIX_SYNC=1
export APXINF_QWEN35_MTP_KV_ONLY_MATERIALIZE=1
export APXINF_QWEN35_CHUNK_LONG_PREFILL=0
export APXINF_QWEN35_GDN_SEGMENT_LONG_PREFILL=0
export APXINF_QWEN35_GDN_PROJECTION_CHUNKS=0
export APXINF_REQUIRE_RECIPES=0

exec "$SERVER" serve --model "$MODEL" --model-name qwen3_5_moe \
  --served-model-name "${SERVED_MODEL_NAME:-qwen3.6-35b-a3b-nvfp4}" --device cuda:0 --dtype bf16 \
  --qwen35-moe-activation nvfp4 --qwen35-kv-cache fp8_dynamic \
  --host 127.0.0.1 --port "$PORT" --queue-capacity 16 \
  --max-input-tokens "${MAX_INPUT_TOKENS:-60000}" \
  --max-output-tokens "${MAX_OUTPUT_TOKENS:-8192}" \
  --enable-context-reuse --tuning-dir "$REC" > "$LOG" 2>&1

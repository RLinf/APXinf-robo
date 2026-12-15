#!/usr/bin/env bash
# run_fr3_task.sh <mode> <task_id> <out_dir> [plan K N] - launch one RPent episode on the Franka FR3 from Jetson Thor.
#   mode ecc   : On-device Qwen3.6-35B-A3B (worker) + Cloud GPT-6 (senior) with routing rule (plan 0/1, check-in every K, N consecutive errors)
#   mode qwen  : On-device Qwen3.6-35B-A3B alone
#   mode gpt   : Cloud GPT-6 alone (reasoning effort low)
#
# Prerequisites:
#   - FR3 RPC backend listening on 127.0.0.1:18910 (or FR3_ENV_ENDPOINT)
#   - Edge VLM proxy listening on 127.0.0.1:18800 (or LOCAL_VLM_BASE_URL) when mode != gpt
#   - secrets/relay.env (copied from secrets/relay.env.example) when mode != qwen
#   - RPENT_ROOT pointing to your RPent checkout
set -uo pipefail
set +xv

R=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
MODE=${1:?mode}; TASK=${2:?task id}; OUT=${3:?output dir}; PLAN=${4:-0}; K=${5:-6}; N=${6:-4}

CODE=${RPENT_ROOT:-$R/../../../../RPent}
if [ ! -d "$CODE/rpent" ]; then
  echo "run_fr3_task: RPent checkout not found at $CODE (set RPENT_ROOT=/path/to/RPent)" >&2
  exit 98
fi

if [ -n "${RPENT_PYTHON:-}" ]; then PY="$RPENT_PYTHON"
elif [ -x "$R/venv/bin/python" ]; then PY="$R/venv/bin/python"
elif [ -x "$CODE/.venv/bin/python" ]; then PY="$CODE/.venv/bin/python"
else PY=$(command -v python3); fi

CFG=${FR3_ROBOT_CONFIG:-$R/configs/fr3_thor.yaml}
ENV_ENDPOINT=${FR3_ENV_ENDPOINT:-http://127.0.0.1:18910}
LOCAL_VLM_URL=${LOCAL_VLM_BASE_URL:-http://127.0.0.1:18800/v1}
LOCAL_VLM_MODEL=${LOCAL_VLM_MODEL:-openai-chat:qwen3.6-35b-a3b-nvfp4}

case "$MODE" in ecc|qwen|gpt) ;; *) echo "mode must be ecc, qwen or gpt" >&2; exit 96 ;; esac
[[ "$PLAN" =~ ^[01]$ && "$K" =~ ^[1-9][0-9]{0,3}$ && "$N" =~ ^[1-9][0-9]{0,3}$ ]] || { echo "rule must be plan 0/1, K >= 1, N >= 1" >&2; exit 96; }
[ -f "$CFG" ] || { echo "no robot config $CFG" >&2; exit 97; }

RELAY_ENV_FILE=${FR3_RELAY_ENV:-$R/secrets/relay.env}
if [ "$MODE" != qwen ]; then
  [ -r "$RELAY_ENV_FILE" ] || { echo "no $RELAY_ENV_FILE (copy secrets/relay.env.example -> secrets/relay.env)" >&2; exit 97; }
fi

for v in $(compgen -v | grep -E '^(RPENT_|OPENAI_|ANTHROPIC_|CODEX_|SGD_|CLOUD_)' || true); do unset "$v"; done
if [ -r "$RELAY_ENV_FILE" ]; then
  set -a; . "$RELAY_ENV_FILE"; set +a
fi

RAW_CLOUD_URL="${CLOUD_API_BASE_URL:-${SGD_ASTRA_BASE_URL:-}}"
RAW_CLOUD_KEY="${CLOUD_API_KEY:-${SGD_ASTRA_API_KEY:-}}"
SENIOR_MODEL="${CLOUD_MODEL:-openai:gpt-6-astra}"
unset CLOUD_API_BASE_URL CLOUD_API_KEY CLOUD_MODEL SGD_ASTRA_BASE_URL SGD_ASTRA_API_KEY

RELAY_URL=""
if [ -n "$RAW_CLOUD_URL" ]; then
  u="${RAW_CLOUD_URL%/}"
  case "$u" in */v1) RELAY_URL="$u" ;; *) RELAY_URL="$u/v1" ;; esac
fi
unset RAW_CLOUD_URL u

export RPENT_API_KEY="$RAW_CLOUD_KEY"
unset RAW_CLOUD_KEY
export OPENAI_API_KEY=local-dummy-key
export RPENT_ESCALATION=1 RPENT_ESCALATION_MODEL="$SENIOR_MODEL" RPENT_ESCALATION_BASE_URL="$RELAY_URL" RPENT_ESCALATION_KEY_ENV=RPENT_API_KEY \
  RPENT_ESCALATION_REASONING_EFFORT=low RPENT_ESCALATION_CHECKIN=12 RPENT_ESCALATION_MAX_SHARE="${FR3_MAX_SHARE:-0.2}"
export RPENT_COERCE_TOOL_ARGS=1 RPENT_API_RETRY_BASE_S=0.5 PYTHONUNBUFFERED=1 RPENT_REPO_ROOT="$CODE" PYTHONPATH="$CODE" PYTHONDONTWRITEBYTECODE=1
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost TZ=UTC

QWEN=(--planner api --model "$LOCAL_VLM_MODEL" --base-url "$LOCAL_VLM_URL" --reasoning-effort none)
case "$MODE" in
  gpt)  unset RPENT_ESCALATION; export OPENAI_API_KEY="$RPENT_API_KEY"; MODEL_ARGS=(--planner api --model "$SENIOR_MODEL" --base-url "$RELAY_URL" --reasoning-effort low) ;;
  qwen) unset RPENT_ESCALATION; MODEL_ARGS=("${QWEN[@]}") ;;
  ecc)  export RPENT_ESCALATION_PLAN="$PLAN" RPENT_ESCALATION_CHECKIN="$K" RPENT_ESCALATION_ERRORS="$N" RPENT_ESCALATION_ARM=ecc; MODEL_ARGS=("${QWEN[@]}") ;;
esac
[ "$MODE" != ecc ] && export RPENT_CALL_LOG="$OUT/escalation.jsonl"
unset RELAY_URL SENIOR_MODEL

mkdir -p "$OUT"
cd "$CODE" || exit 98
exec "$PY" -B "$R/fr3_main.py" --output-dir "$OUT" --robot "${FR3_ROBOT:-fr3}" --task-id "$TASK" --env-endpoint "$ENV_ENDPOINT" --robot-config "$CFG" \
  "${MODEL_ARGS[@]}" --planner-timeout-s "${FR3_TIMEOUT_S:-1200}" --max-turns "${FR3_MAX_TURNS:-100}" \
  --memory-profile local --memory-dir "$R/memory_fr3"

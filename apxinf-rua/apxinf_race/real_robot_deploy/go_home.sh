#!/usr/bin/env bash
# go_home.sh [--recover] - interactively return the Franka FR3 to its episode start pose (5% guarded speed, opens gripper).
# Must be run in an interactive terminal with the physical E-stop within reach:
#     ssh -t <user>@<thor-host> 'bash /path/to/real_robot_deploy/go_home.sh'
# Status check without motion:
#     python3 -B /path/to/real_robot_deploy/go_home.py --check
set -uo pipefail

R=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
if [ -n "${RPENT_PYTHON:-}" ]; then PY="$RPENT_PYTHON"
elif [ -x "$R/venv/bin/python" ]; then PY="$R/venv/bin/python"
elif [ -n "${RPENT_ROOT:-}" ] && [ -x "$RPENT_ROOT/.venv/bin/python" ]; then PY="$RPENT_ROOT/.venv/bin/python"
else PY=$(command -v python3); fi

RECOVER=0; [ "${1:-}" = --recover ] && RECOVER=1
[ -t 0 ] && [ -t 1 ] || { echo "go_home: 请在交互终端里运行（需要键盘确认）。"; exit 9; }
if pgrep -u "$(id -u)" -f '[l]ive_episode\.sh [0-9]|[r]un_fr3_task\.sh (ecc|qwen|gpt) |[f]r3_main\.py --output-dir' > /dev/null; then
  echo "go_home: 有一个回合脚本正在运行（可能在另一个终端里）。等它结束，或在那边按 Ctrl-C，再归位。"; exit 9
fi
confirmed() {
  case "$(printf '%s' "$1" | tr '[:upper:]' '[:lower:]' | tr -d '[:space:]')" in
    go|ok|ｇｏ|ＧＯ|ｏｋ|ＯＫ|开始) return 0 ;;
    *) return 1 ;;
  esac
}
ask() {
  local ans; read -r -p "$1" ans
  confirmed "$ans" && return 0
  printf '已取消：收到的输入是 %q。什么都没有发给机械臂。\n' "$ans"; return 1
}

"$PY" -B "$R/go_home.py" --check; rc=$?
ARGS=()
case $rc in
  0) exit 0 ;;
  1) ask "输入 ok 并回车开始归位（直接回车＝取消）: " || exit 0 ;;
  3) ask "夹爪里夹着东西。请用手拿住它，然后输入 ok 并回车：会先原地张开夹爪，再归位（直接回车＝取消）: " || exit 0
     ARGS+=(--release-first) ;;
  6) if [ "$RECOVER" = 1 ]; then
       ask "确认急停已松开、机械臂周围没有人和障碍？输入 ok 并回车：清除报错，然后归位（直接回车＝取消）: " || exit 0
       ARGS+=(--recover)
       "$PY" -B "$R/go_home.py" --check > /dev/null 2>&1; [ $? = 3 ] && ARGS+=(--release-first)
     else exit 6; fi ;;
  *) exit "$rc" ;;
esac
"$PY" -B "$R/go_home.py" "${ARGS[@]}"

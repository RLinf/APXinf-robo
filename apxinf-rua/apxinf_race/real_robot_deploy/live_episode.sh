#!/bin/bash
# live_episode.sh [--check] [--big] [--word WORD] <task_id> [mode] [plan K N]   - ONE LIVE episode on the FR3.
# Run it yourself, at the arm, with the emergency stop in reach, from a terminal: either on the Thor, or via SSH with
#     ssh -t <user>@<thor-host> 'bash /path/to/real_robot_deploy/live_episode.sh 0'
# It never starts on its own: it checks the services, shows the task and how to lay out the scene, and waits until you type GO.
# Every episode starts from the same start pose: if the arm is not there, it goes there first (after your GO; path shown before).
#   --check : preflight only (services, models, task card). Needs no terminal and can never start an episode.
#   --big   : enable bundled manipulation skills: one move_to may be up to 0.60 m long (default 0.30 m), and the
#             planner gets two bundled actions: grasp_here (descend, close, lift) and place_here (lower until contact, open, lift).
#             Same backend, same speed, same limits and contact stops; only what one decision may ask for is larger.
#   --word W: the word of the spelling task (task 3): 1 to 6 different letters A-Z, default DAI. Ignored by the other tasks.
#   Task 3 (spelling) always runs with its flat-object actions: pick_flat (look with the wrist camera, centre the
#             fingers on the letter by at most 2 cm, set the finger gap, lower to the board, close, lift) and place_flat; one move_to
#             up to 0.60 m; limits 30 min / 150 decisions (FR3_TIMEOUT_S / FR3_MAX_TURNS override them). --big is ignored for it.
#   mode    : ecc = A3B on the Thor + GPT-6 check-ins (default)   |   qwen = A3B alone   |   gpt = GPT-6 alone
#   rule for mode ecc: plan 0/1 (default 1), a GPT-6 check-in every K small-model turns (default 6), GPT-6 after N tool errors in a row (default 3)
# After the episode it asks for your verdict (success / failure / invalid) and stores it next to the run (operator_verdict.json).
# Ctrl-C stops the planner (the arm completes at most the small move in progress); the emergency stop overrides everything.
# Before the first live episode:  bash services.sh stop;  bash services.sh start --live
R=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
CHECK=0; BIG=0
WORD=""
while :; do case "${1:-}" in --check) CHECK=1; shift ;; --big) BIG=1; shift ;; --word) WORD=${2:-}; [ -n "$WORD" ] || { echo "--word needs a word, for example --word DAI"; exit 9; }; shift 2 ;; *) break ;; esac; done
unset FR3_WORD
if [ -n "$WORD" ]; then
  WORD=$(python3 -B -c 'import sys; sys.path.insert(0, sys.argv[1]); import word_task; print(word_task.check(sys.argv[2]))' "$R/robots_fr3/fr3" "$WORD" 2>/dev/null) \
    || { echo "--word: 单词只能是 1–6 个不重复的英文字母（板上每个字母只有一个），例如 DAI"; exit 9; }
  export FR3_WORD=$WORD
fi
unset FR3_ACTIONS_PER_REPLY
if [ "$BIG" = 1 ]; then export FR3_MAX_MOVE_TO_M=0.60 FR3_SKILLS=1; else unset FR3_MAX_MOVE_TO_M FR3_SKILLS; fi
unset FR3_FINGER_GAP      # the tool that narrows the fingers; turned on below for the tasks that need it
TASK=${1:?usage: live_episode.sh [--check] [--big] [--word WORD] <task_id> [ecc|qwen|gpt] [plan K N]}; MODE=${2:-ecc}; PLAN=${3:-1}; K=${4:-6}; N=${5:-3}
if [ -n "${RPENT_PYTHON:-}" ]; then PY="$RPENT_PYTHON"
elif [ -x "$R/venv/bin/python" ]; then PY="$R/venv/bin/python"
elif [ -n "${RPENT_ROOT:-}" ] && [ -x "$RPENT_ROOT/.venv/bin/python" ]; then PY="$RPENT_ROOT/.venv/bin/python"
else PY=$(command -v python3); fi
if [ "$CHECK" = 0 ]; then
  [ -t 0 ] && [ -t 1 ] || { echo "live_episode: run this in a terminal (it needs your keyboard). Preflight without a terminal: live_episode.sh --check <task_id>"; exit 9; }
fi
case "$MODE" in ecc|qwen|gpt) ;; *) echo "mode must be ecc, qwen or gpt"; exit 9 ;; esac
unset FR3_FLAT
if [ "$TASK" = 3 ]; then
  # the spelling task: finger-gap command + the bundled actions for flat objects + long moves; the cube actions of --big do not fit letters
  export FR3_FINGER_GAP=1 FR3_FLAT=1 FR3_MAX_MOVE_TO_M=0.60 FR3_TIMEOUT_S="${FR3_TIMEOUT_S:-1800}" FR3_MAX_TURNS="${FR3_MAX_TURNS:-150}"
  unset FR3_SKILLS; BIG=0
fi
ACTIONS=standard; [ "$BIG" = 1 ] && ACTIONS=big; [ "$TASK" = 3 ] && ACTIONS=flat
[[ "$TASK" =~ ^[0-9]+$ && "$PLAN" =~ ^[01]$ && "$K" =~ ^[1-9][0-9]{0,3}$ && "$N" =~ ^[1-9][0-9]{0,3}$ ]] || { echo "the task id must be a number; the rule must be plan 0/1, K >= 1, N >= 1"; exit 9; }
call() { curl -s --noproxy '*' -m 8 http://127.0.0.1:18910/call -H 'Content-Type: application/json' -d "{\"method\": \"$1\", \"args\": [], \"kwargs\": {}}"; }
READY=1

# ---- 1. the backend must be LIVE and the arm free of errors
dry=$(call env.get_env_meta | python3 -c 'import sys, json; print(json.load(sys.stdin)["result"].get("dry_run"))' 2>/dev/null)
if [ "$dry" != "False" ]; then
  echo "backend: NOT live (dry_run=${dry:-no answer}).  Start it with:  bash $R/services.sh stop;  bash $R/services.sh start --live"
  READY=0
else
  call env.get_robot_state | python3 -c '
import sys, json
s = json.load(sys.stdin)["result"]["raw_base_state"]
p = s["tcp_pose"]
print("arm: tool point x %.3f  y %.3f  z %.3f m | gripper %s (%.3f m) | robot mode %s | errors %s" % (p[0], p[1], p[2], "open" if s["gripper_open"] else "closed", s["gripper_position"], s.get("robot_mode"), s["has_errors"]))
sys.exit(3 if s["has_errors"] else 0)' || { echo "arm: reports an error (or the state could not be read). Clear it at the arm first."; READY=0; }
fi

if [ "${FR3_FINGER_GAP:-0}" = 1 ] && [ -n "$dry" ]; then
  if call env.get_env_meta | grep -q '"gripper_width_command": true'; then echo "gripper: 可以收窄到指定宽度（这个任务下降前会收到比字母长约 1.2 cm）"
  else echo "gripper: 后端还是旧版，不能收窄夹爪。先运行:  bash $R/services.sh restart-backend --live"; READY=0; fi
fi

# ---- 2. the models
if [ "$MODE" != gpt ]; then
  if curl -s --noproxy '*' -m 5 http://127.0.0.1:18800/health/ready | grep -q ready; then
    case "$(bash "$R/services.sh" mode 2>/dev/null)" in
      apxinf) echo "small model (A3B on the Thor): ready | ApxInf 优化版（MTP 3 步贪心 + 高速视觉 + 批量4行验证 + 强制工具续写）" ;;
      mtp) echo "small model (A3B on the Thor): ready | MTP 开（一次猜 3 个词元；TensorRT 此时按贪心解码，采样参数不生效）" ;;
      *)   echo "small model (A3B on the Thor): ready | MTP 关（按 0.3 / 0.8 / 20 采样）" ;;
    esac
  else echo "small model: NOT ready on 127.0.0.1:18800  (bash $R/services.sh status)"; READY=0; fi
fi
if [ "$MODE" != qwen ]; then
  r=$(bash "$R/check_relay.sh" 2>&1 | tail -1)
  case "$r" in
    '{"ok": true'*) echo "GPT-6 through the relay: ok ($(printf '%s' "$r" | grep -o '"latency_s": [0-9.]*' | grep -o '[0-9.]*$') s)" ;;
    *) echo "GPT-6 through the relay: FAILED: ${r:0:200}"; READY=0 ;;
  esac
fi

# ---- 2b. has the fixed camera moved? (four printed tags stuck on the table; skipped until a reference picture is stored)
#      Only a positive finding blocks the start: all visible tags shifted in the picture = the camera or the table moved, so the
#      calibration no longer holds. FR3_SKIP_CAMERA_CHECK=1 overrides it. 'Cannot judge' and 'one tag was moved' only warn.
CV_PY=${CV_PYTHON:-$R/venv_cv/bin/python}
if [ ! -x "$CV_PY" ]; then CV_PY="$PY"; fi
if [ -n "$dry" ] && [ -f "$R/tags/reference.json" ] && [ -x "$CV_PY" ]; then
  "$CV_PY" -B "$R/tags/tags_check.py" check; trc=$?
  if [ "$trc" = 1 ] && [ "${FR3_SKIP_CAMERA_CHECK:-0}" != 1 ]; then READY=0; fi
fi

# ---- 3. the task
"$PY" -B - "$TASK" "$R" <<'EOF' || exit 9
import os, sys, textwrap, yaml
deploy_root = sys.argv[2]
path = os.environ.get("FR3_TASKS_FILE") or os.path.join(deploy_root, "robots_fr3", "fr3", "tasks.yaml")
task = (yaml.safe_load(open(path)).get("tasks") or {}).get(int(sys.argv[1]))
if not task:
    sys.exit(f"live_episode: no task {sys.argv[1]} in {path}")
sys.path.insert(0, os.path.join(deploy_root, "robots_fr3", "fr3"))
import word_task  # the word of the spelling task: fills {WORD}, {LETTERS}, {SLOTS} in the texts; other tasks are unchanged
uses_word = "{WORD}" in str(task.get("instruction"))
try:
    task = {k: (word_task.fill(" ".join(str(v).split())) if isinstance(v, str) else v) for k, v in task.items()}
except ValueError as exc:
    sys.exit(f"live_episode: {exc}")
def wrap(s):   # Chinese text is twice as wide per character
    s = " ".join(str(s).split())
    return textwrap.fill(s, 52 if any(ord(ch) > 0x2E80 for ch in s) else 110, subsequent_indent="             ")
print("\n" + "=" * 112)
print(f"TASK {sys.argv[1]}: {task['name']}" + (f"   单词: {word_task.word_from_env()}（用 --word 换单词）" if uses_word else ""))
if task.get("operator_zh"):
    print("  做什么   :", textwrap.fill(" ".join(str(task["operator_zh"]).split()), 52, subsequent_indent="             "))
print("  asked    :", wrap(task["instruction"]))
print("  SET UP   :", wrap(task.get("setup") or "(nothing special)"))
print("  SUCCESS  :", wrap(task["success_criteria"]))
print("=" * 112)
EOF
if [ "$MODE" = ecc ]; then echo "mode: small model + GPT-6  | rule: opening plan by GPT-6 = $PLAN, check-in every $K small-model turns, GPT-6 after $N tool errors in a row"
else echo "mode: $MODE alone"; fi
if [ "$ACTIONS" = flat ]; then echo "动作: 字母任务专用（一次移动最长 60 cm；“对准＋夹起”和“放下”各用一个动作完成；上限 $(( ${FR3_TIMEOUT_S} / 60 )) 分钟、${FR3_MAX_TURNS} 次决策）"
elif [ "$BIG" = 1 ]; then echo "动作: 大步（一次移动最长 60 cm；抓取、放下各用一个动作完成：下降＋合爪＋抬起 / 下放到接触＋松爪＋抬起）"
else echo "动作: 标准（一次移动最长 30 cm；每次决策一个小动作）"; fi

# ---- 3b. the start pose: every episode starts from the same pose (go_home.py restores position and orientation)
NEED_HOME=0
if [ "$READY" = 1 ]; then
  "$PY" -B "$R/go_home.py" --check; hrc=$?
  case $hrc in
    0) ;;
    1) NEED_HOME=1 ;;
    3) echo "夹爪里夹着东西：请先运行  bash $R/go_home.sh  把它取下并归位，再开始回合。"; READY=0 ;;
    *) READY=0 ;;
  esac
fi
if [ "$READY" = 0 ]; then echo "NOT READY: fix the lines marked above. Nothing was started."; exit 9; fi
if [ "$CHECK" = 1 ]; then echo "preflight passed. Nothing was started."; exit 0; fi
echo "The models decide the motions. The backend limits stay in force: workspace box, 5% speed, stop on contact. Your emergency stop overrides everything."
[ "$NEED_HOME" = 1 ] && echo "机械臂不在起始位：确认后会先按上面的“归位路径”回到起始位，然后回合开始。"
read -r -p "场景已按 SET UP 摆好、急停在手边？输入 GO（或 ok / 开始）并回车就开始；直接回车或输入别的＝取消: " ans
confirmed() {   # a deliberately typed word: GO / ok / 开始 (any case, half or full width); an empty line never starts anything
  case "$(printf '%s' "$1" | tr '[:upper:]' '[:lower:]' | tr -d '[:space:]')" in
    go|ok|ｇｏ|ＧＯ|ｏｋ|ＯＫ|开始) return 0 ;;
    *) return 1 ;;
  esac
}
confirmed "$ans" || { printf '已取消：收到的输入是 %q，不是 GO / ok / 开始。什么都没有发给机械臂；重新运行同一条命令即可。\n' "$ans"; exit 0; }

if [ "$NEED_HOME" = 1 ]; then
  "$PY" -B "$R/go_home.py" || { echo "归位没有完成，回合没有开始。"; exit 9; }
fi

# ---- 4. the episode (full log in <run>.console; the screen shows a compact view)
OUT=$R/runs/live_t${TASK}_${MODE}_$(date +%Y%m%d_%H%M%S)
echo "$ACTIONS" > "$OUT.actions"
# video: the backend films both cameras during the episode into <run>_video (skipped when the backend has no recorder)
REC=$(curl -s --noproxy '*' -m 8 http://127.0.0.1:18910/call -H 'Content-Type: application/json' \
  -d "{\"method\": \"env.record_start\", \"args\": [], \"kwargs\": {\"path\": \"${OUT}_video\", \"fps\": 5}}" \
  | python3 -c 'import sys, json; d = json.load(sys.stdin); print("on" if d.get("ok") and (d.get("result") or {}).get("ok") else "off (" + str(d.get("error"))[:70] + ")")' 2>/dev/null)
echo "录像: ${REC:-off}"
START=$(date +%s)
"$PY" -u -B - "$OUT/escalation.jsonl" <<'EOF' 2>/dev/null &
import json, os, sys, time
path = sys.argv[1]; t0 = time.time()
while not os.path.exists(path):
    if time.time() - t0 > 180:
        sys.exit(0)
    time.sleep(0.3)
with open(path) as f:
    buf = ""
    while True:
        chunk = f.readline()
        if not chunk:
            time.sleep(0.3); continue
        buf += chunk
        if not buf.endswith("\n"):
            continue
        line, buf = buf, ""
        try:
            r = json.loads(line)
        except Exception:
            continue
        if "request" in r and "role" in r and "tools" in r:
            why = f", reason: {r.get('reason')}" if r.get("reason") else ""
            who = "GPT-6 (cloud)" if "gpt" in str(r.get("model", "")).lower() else "A3B (on the Thor)"
            print(f"      >> decision {r['request']} by {who}{why}, {float(r.get('latency_s') or 0):.1f} s -> {', '.join(r.get('tools') or []) or 'text only'}", flush=True)
EOF
FOLLOW=$!
trap 'echo; echo "interrupted from the keyboard"' INT
bash "$R/run_fr3_task.sh" "$MODE" "$TASK" "$OUT" "$PLAN" "$K" "$N" 2>&1 | tee -i "$OUT.console" | "$PY" -u -B -c '
import re, signal, sys
signal.signal(signal.SIGINT, signal.SIG_IGN)
pat = re.compile(r"=== turn|\[model\]|\[tool>\]|\[tool<\]|FINISH called|\[agent\] elapsed|Traceback|rror")
for line in sys.stdin:
    if pat.search(line):
        print(line.rstrip()[:(150 if "[tool<]" in line else 190)], flush=True)'
RC=${PIPESTATUS[0]}
trap - INT
kill "$FOLLOW" 2>/dev/null
[ "$REC" = on ] && curl -s --noproxy '*' -m 12 http://127.0.0.1:18910/call -H 'Content-Type: application/json' -d '{"method": "env.record_stop", "args": [], "kwargs": {}}' \
  | python3 -c 'import sys, json; r = json.load(sys.stdin).get("result") or {}; print("录像结束: %s 秒, 帧数 %s%s" % (r.get("seconds"), r.get("frames"), "" if r.get("ok") else " | 录像出错: " + str(r.get("error"))))' 2>/dev/null
SECS=$(( $(date +%s) - START ))
echo; echo "episode ended after ${SECS} s (planner exit code $RC). The arm stays where it stopped."
CLAIM=$(tr -d '\r' < "$OUT.console" 2>/dev/null | grep -a -o "FINISH called: {'_finish': True, 'status': '[A-Za-z_]*'" | tail -1 | grep -o "'[A-Za-z_]*'\$" | tr -d "'")
echo "规划器自己报告的结果: ${CLAIM:-（没有调用 finish）}    <- 这是模型的说法；下面请按你看到的实际情况判断"

# ---- 5. your verdict
while :; do
  read -r -p "成败: s = 成功（达到上面 SUCCESS 一栏的标准） | f = 失败 | x = 无效（摆放或系统问题，不计入）: " v
  case "$v" in s) VERDICT=success; break ;; f) VERDICT=failure; break ;; x) VERDICT=invalid; break ;; esac
done
read -r -p "备注（可不填，一行）: " NOTE
mkdir -p "$OUT"
"$PY" -B - "$OUT" "$TASK" "$MODE" "$PLAN" "$K" "$N" "$VERDICT" "$NOTE" "$RC" "$SECS" "$CLAIM" "$ACTIONS" "$([ "$TASK" = 3 ] && echo "${FR3_WORD:-DAI}")" <<'EOF'
import json, sys, time
out, task, mode, plan, k, n, verdict, note, rc, secs, claim = sys.argv[1:12]
actions = sys.argv[12] if len(sys.argv) > 12 else "standard"
word = sys.argv[13] if len(sys.argv) > 13 else ""
rec = {"task_id": int(task), "mode": mode, "rule": {"plan": int(plan), "checkin": int(k), "errors": int(n)} if mode == "ecc" else None,
       "actions": actions, "word": word or None, "verdict": verdict, "note": note, "planner_claim": claim or None, "planner_exit_code": int(rc), "wall_time_s": int(secs), "judged_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
json.dump(rec, open(out + "/operator_verdict.json", "w"), indent=1, ensure_ascii=False)
print("saved", out + "/operator_verdict.json:", json.dumps(rec, ensure_ascii=False))
EOF
[ -f "$OUT/escalation.jsonl" ] && "$PY" -B "$R/summarize_run.py" "$OUT" 2>/dev/null | tail -30
echo "run folder: $OUT"

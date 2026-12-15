#!/usr/bin/env bash
# services.sh start [--live] [--apxinf|--mtp] | stop | status | mode | restart-backend [--live]
# Manages the three local services an FR3 episode needs on the Jetson Thor:
#   1. Edge VLM server on 127.0.0.1:18801 (--apxinf for ApxInf, --mtp for TensorRT-Edge-LLM MTP, or plain TensorRT-Edge-LLM)
#   2. Sampling / protocol proxy on 127.0.0.1:18800
#   3. FR3 + RealSense HTTP RPC backend on 127.0.0.1:18910 (dry-run by default unless --live is passed)
set -uo pipefail

X=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
L=$X/logs

up() { curl -s --noproxy '*' -m 3 "$1" 2>/dev/null; }
a3b_mode() {   # how the VLM listening on 18801 was started
  local p; p=$(ss -Hltnp 'sport = :18801' 2>/dev/null | grep -o 'pid=[0-9]*' | head -1 | cut -d= -f2)
  [ -z "$p" ] && { echo none; return; }
  local cmd; cmd=$(tr '\0' ' ' < "/proc/$p/cmdline" 2>/dev/null)
  if printf '%s' "$cmd" | grep -q -- 'apxinf serve'; then echo apxinf
  elif printf '%s' "$cmd" | grep -q -- '--speculative-config'; then echo mtp
  else echo plain; fi
}

case "${1:-status}" in
  start)
    mkdir -p "$L"
    LIVE=0; WANT=apxinf
    for opt in "${@:2}"; do
      case "$opt" in
        --live) LIVE=1 ;;
        --apxinf) WANT=apxinf ;;
        --mtp) WANT=mtp ;;
        --plain) WANT=plain ;;
        *) echo "unknown option $opt (use --live, --apxinf, --mtp, or --plain). Nothing was started."; exit 9 ;;
      esac
    done
    HAVE=$(a3b_mode)
    if [ "$HAVE" != none ] && [ "$HAVE" != "$WANT" ]; then
      echo "the edge VLM is already running in mode '$HAVE' but '$WANT' was asked. Run  bash $X/services.sh stop  first. Nothing was started."
      exit 5
    fi
    if ! up http://127.0.0.1:18801/health/ready | grep -q ready; then
      if [ "$WANT" = apxinf ]; then setsid -f bash "$X/serving/start_apxinf_a3b.sh" 18801 > "$L/apxinf_launcher.out" 2>&1 < /dev/null
      elif [ "$WANT" = mtp ]; then setsid -f bash "$X/serving/start_trt_a3b_mtp.sh" 18801 3 > "$L/trt_launcher.out" 2>&1 < /dev/null
      else setsid -f bash "$X/serving/start_trt_a3b.sh" 18801 > "$L/trt_launcher.out" 2>&1 < /dev/null; fi
    fi
    PROXY_EXTRA=(); [ "$WANT" = apxinf ] && PROXY_EXTRA+=(--greedy)
    if ! pgrep -u "$(id -u)" -f "[s]ampling_proxy.py.*--listen 18800" >/dev/null; then
      setsid -f python3 -B "$X/sampling_proxy.py" --listen 18800 --upstream 18801 "${PROXY_EXTRA[@]}" > "$L/sampling_proxy.out" 2>&1 < /dev/null
    fi
    if ! ss -Hltn "sport = :18910" | grep -q .; then
      if [ "$LIVE" = 1 ]; then setsid -f bash "$X/start_env_server.sh" --port 18910 > "$L/env_server.out" 2>&1 < /dev/null
      else setsid -f bash "$X/start_env_server.sh" --dry-run --port 18910 > "$L/env_server.out" 2>&1 < /dev/null; fi
    fi
    for i in $(seq 100); do
      a=$(up http://127.0.0.1:18800/health/ready | grep -c ready); b=$(grep -c "listening" "$L/env_server.out" 2>/dev/null || echo 0)
      [ "$a" = 1 ] && [ "$b" -ge 1 ] && break; sleep 3
    done
    echo "Edge VLM via proxy ready: $a (mode $(a3b_mode)) | backend: $(tail -1 "$L/env_server.out" 2>/dev/null | cut -c1-110) | waited $((i * 3)) s" ;;
  stop)
    for pat in '[s]ampling_proxy.py' '[f]r3_env_server.py' '[t]rtedge serve' '[a]pxinf serve'; do pkill -TERM -u "$(id -u)" -f "$pat" 2>/dev/null; done
    sleep 4
    echo "left: proxy $(pgrep -u "$(id -u)" -fc '[s]ampling_proxy.py'), backend $(pgrep -u "$(id -u)" -fc '[f]r3_env_server.py'), VLM $(pgrep -u "$(id -u)" -fc '[t]rtedge serve|[a]pxinf serve'); GPU processes $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l)" ;;
  restart-backend)
    if pgrep -u "$(id -u)" -f '[l]ive_episode\.sh [0-9]|[r]un_fr3_task\.sh (ecc|qwen|gpt) |[f]r3_main\.py --output-dir' > /dev/null; then
      echo "an episode is running: the backend was NOT restarted"; exit 3
    fi
    mkdir -p "$L"
    pid=$(ss -Hltnp 'sport = :18910' 2>/dev/null | grep -o 'pid=[0-9]*' | head -1 | cut -d= -f2)
    if [ -n "$pid" ]; then
      kill -TERM "$pid"
      for i in $(seq 40); do kill -0 "$pid" 2>/dev/null || break; sleep 0.5; done
      sleep 1
    fi
    if { [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; } || ss -Hltn 'sport = :18910' | grep -q .; then
      echo "the old backend (pid $pid) did not stop; nothing was started"; exit 4
    fi
    : > "$L/env_server.out"
    if [ "${2:-}" = --live ]; then setsid -f bash "$X/start_env_server.sh" --port 18910 > "$L/env_server.out" 2>&1 < /dev/null
    else setsid -f bash "$X/start_env_server.sh" --dry-run --port 18910 > "$L/env_server.out" 2>&1 < /dev/null; fi
    for i in $(seq 40); do grep -q "listening" "$L/env_server.out" 2>/dev/null && break; sleep 1; done
    echo "backend (old pid ${pid:-none}): $(tail -1 "$L/env_server.out" 2>/dev/null | cut -c1-150)" ;;
  mode) a3b_mode ;;
  status)
    echo "VLM (18801): $(up http://127.0.0.1:18801/health/ready | cut -c1-60) [mode $(a3b_mode)] | proxy (18800): $(up http://127.0.0.1:18800/health/ready | cut -c1-40) | backend (18910): $(ss -Hltn 'sport = :18910' | wc -l) listener(s), $(tail -1 "$L/env_server.out" 2>/dev/null | grep -o 'dry_run=[A-Za-z]*')" ;;
esac

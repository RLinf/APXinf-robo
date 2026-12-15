#!/usr/bin/env bash
# start_env_server.sh [--dry-run] [--port N] [...] - run the FR3 + RealSense HTTP RPC backend on Jetson Thor.
# Environment variables (optional when Franky + pyrealsense2 are already installed in FRANKA_PYTHON):
#   FRANKA_PYTHON  Python interpreter with numpy, scipy, franky, and pyrealsense2 (defaults to $FRANKA_ROOT/env/bin/python3 or python3)
#   FRANKA_ROOT    Optional prefix containing custom libfranka 0.21.3 / ruckig / franky / pyrealsense2 builds
set -uo pipefail

DEPLOY_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

if [ -n "${FRANKA_ROOT:-}" ] && [ -d "$FRANKA_ROOT" ]; then
  export LD_LIBRARY_PATH="$FRANKA_ROOT/install-0.21.3/lib:$FRANKA_ROOT/install-ruckig/lib:$FRANKA_ROOT/env/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  export PYTHONPATH="$FRANKA_ROOT/pytest_franky:${REALSENSE_PYLIB:-$FRANKA_ROOT/../cams/pylib}${PYTHONPATH:+:$PYTHONPATH}"
  PY=${FRANKA_PYTHON:-$FRANKA_ROOT/env/bin/python3}
else
  PY=${FRANKA_PYTHON:-$(command -v python3)}
fi

cd "$DEPLOY_ROOT" || exit 2
CFG=$DEPLOY_ROOT/configs/backend_thor.json
case " $* " in *" --config "*) ;; *) [ -f "$CFG" ] && set -- --config "$CFG" "$@" ;; esac
exec "$PY" -B "$DEPLOY_ROOT/fr3_env_server.py" "$@"

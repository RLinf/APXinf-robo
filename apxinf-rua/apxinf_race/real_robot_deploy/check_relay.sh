#!/usr/bin/env bash
# check_relay.sh - verify connectivity to the cloud senior planner using a tiny streamed Responses API request.
# Prints status only (never echoes the API key or endpoint URL).
set -uo pipefail

R=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
RELAY_ENV_FILE=${FR3_RELAY_ENV:-$R/secrets/relay.env}
if [ ! -r "$RELAY_ENV_FILE" ]; then
  echo '{"ok": false, "status": "missing_relay_env"} | error: copy secrets/relay.env.example to secrets/relay.env'
  exit 1
fi

if [ -n "${RPENT_PYTHON:-}" ]; then PY="$RPENT_PYTHON"
elif [ -x "$R/venv/bin/python" ]; then PY="$R/venv/bin/python"
elif [ -n "${RPENT_ROOT:-}" ] && [ -x "$RPENT_ROOT/.venv/bin/python" ]; then PY="$RPENT_ROOT/.venv/bin/python"
else PY=$(command -v python3); fi

set -a; . "$RELAY_ENV_FILE"; set +a
export PYTHONDONTWRITEBYTECODE=1
exec "$PY" -B - <<'EOF'
import json, os, re, sys, time
import openai

base = (os.environ.get("CLOUD_API_BASE_URL") or os.environ.get("SGD_ASTRA_BASE_URL") or "").rstrip("/")
key = os.environ.get("CLOUD_API_KEY") or os.environ.get("SGD_ASTRA_API_KEY") or ""
raw_model = os.environ.get("CLOUD_MODEL") or "openai:gpt-6-astra"
model_name = raw_model.split(":", 1)[-1]
if not base or not key:
    print(json.dumps({"ok": False, "status": "missing_credentials"}))
    sys.exit(1)
if not base.endswith("/v1"):
    base += "/v1"


def clean(t):
    t = str(t).replace(base, "<relay>").replace(base.rsplit("/v1", 1)[0], "<relay>").replace(key, "<key>")
    return re.sub(r"sk-[A-Za-z0-9_\-]+", "<key>", re.sub(r"https?://\S+", "<url>", t))


client = openai.OpenAI(api_key=key, base_url=base, timeout=60, max_retries=0)
last = ("no_attempt", ""); t0 = time.time()
for attempt in (1, 2):
    t0 = time.time(); text = ""
    try:
        for ev in client.responses.create(model=model_name, input="Reply with the single word: ok", max_output_tokens=64,
                                          reasoning={"effort": "low"}, stream=True):
            if ev.type == "response.output_text.delta":
                text += ev.delta
        if text.strip():
            print(json.dumps({"ok": True, "status": "ok", "planner": "api", "model": f"openai:{model_name}", "reply": text.strip()[:20],
                              "latency_s": round(time.time() - t0, 3), "attempt": attempt, "streamed": True}), "| error:", None)
            sys.exit(0)
        last = ("empty_reply", "the stream ended without text")
    except openai.APIStatusError as e:
        last = (f"http_{e.status_code}", clean(e.response.text)[:300])
    except Exception as e:  # noqa: BLE001
        last = (type(e).__name__, clean(e)[:300])
    time.sleep(2)
print(json.dumps({"ok": False, "status": last[0], "planner": "api", "model": f"openai:{model_name}", "latency_s": round(time.time() - t0, 3),
                  "attempts": 2, "streamed": True}), "| error:", last[1])
sys.exit(1)
EOF

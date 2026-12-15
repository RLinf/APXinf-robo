#!/usr/bin/env python3
"""Local HTTP proxy normalizing OpenAI chat-completion sampling defaults for on-device VLM servers.

RPent's API planner omits ``temperature`` / ``top_p`` / ``top_k`` when issuing chat-completion requests.
This lightweight proxy supplies deterministic or configured sampling defaults (``--greedy`` sets
``temperature=0.0`` for ApxInf MTP serving; default sets ``temperature=0.3, top_p=0.8, top_k=20``) and
normalizes ``stream=False`` before forwarding to the local VLM server.

Usage:
    python3 sampling_proxy.py [--listen 18800] [--upstream 18801] [--greedy]
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

DEFAULTS: dict[str, Any] = {
    "temperature": 0.3,
    "top_p": 0.8,
    "top_k": 20,
    "presence_penalty": 0.0,
}
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class ProxyHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _forward(self, method: str, body: bytes | None = None) -> None:
        upstream_port = self.server.upstream  # type: ignore[attr-defined]
        req = urllib.request.Request(
            f"http://127.0.0.1:{upstream_port}{self.path}",
            data=body,
            method=method,
            headers={"Content-Type": "application/json"} if body is not None else {},
        )
        try:
            with OPENER.open(req, timeout=900) as resp:
                data = resp.read()
                code = resp.status
                ctype = resp.headers.get("Content-Type", "application/json")
        except urllib.error.HTTPError as err:
            data = err.read()
            code = err.code
            ctype = err.headers.get("Content-Type", "application/json")
        except Exception as err:  # noqa: BLE001
            payload = {
                "error": {
                    "message": f"upstream unreachable: {type(err).__name__}: {err}",
                    "type": "proxy_error",
                }
            }
            data = json.dumps(payload).encode()
            code = 502
            ctype = "application/json"

        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        self._forward("GET")

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length) if length else b""
        if self.path.rstrip("/").endswith("/chat/completions"):
            try:
                payload = json.loads(body)
                added = [key for key in DEFAULTS if key not in payload]
                for key in added:
                    payload[key] = DEFAULTS[key]
                if payload.get("stream"):
                    payload["stream"] = False
                    payload.pop("stream_options", None)
                    added.append("stream->false")
                body = json.dumps(payload).encode()
                self.server.count += 1  # type: ignore[attr-defined]
                count = self.server.count  # type: ignore[attr-defined]
                if count <= 3 or count % 50 == 0:
                    print(
                        time.strftime("%H:%M:%S"),
                        f"request {count}: added {added}; model {payload.get('model')}; "
                        f"messages {len(payload.get('messages') or [])}; "
                        f"tools {len(payload.get('tools') or [])}",
                        flush=True,
                    )
            except Exception as err:  # noqa: BLE001
                print(
                    "could not parse request body, passing through:",
                    type(err).__name__,
                    flush=True,
                )
        self._forward("POST", body)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--listen", type=int, default=18800)
    parser.add_argument("--upstream", type=int, default=18801)
    parser.add_argument("--greedy", action="store_true")
    args = parser.parse_args()
    if args.greedy:
        DEFAULTS.clear()
        DEFAULTS["temperature"] = 0.0
    server = ThreadingHTTPServer(("127.0.0.1", args.listen), ProxyHandler)
    server.daemon_threads = True
    server.upstream = args.upstream  # type: ignore[attr-defined]
    server.count = 0  # type: ignore[attr-defined]
    print(
        f"sampling proxy on 127.0.0.1:{args.listen} -> 127.0.0.1:{args.upstream}; "
        f"defaults {DEFAULTS}",
        flush=True,
    )
    server.serve_forever()


if __name__ == "__main__":
    main()

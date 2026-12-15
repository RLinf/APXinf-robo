"""Turn-by-turn summary of one FR3 episode: which model answered each turn, latency, tokens, GPT-6 cost. Usage: summarize_run.py <run dir>
The model is told apart by its name (a single-model run logs every row with role "worker")."""

import json
import sys

rows = [
    json.loads(line) for line in open(sys.argv[1] + "/escalation.jsonl") if line.strip()
]
cfg = next((r["config"] for r in rows if "config" in r), None)
if cfg:
    print(
        "rule in force:",
        {
            k: cfg.get(k)
            for k in (
                "arm",
                "worker",
                "senior",
                "senior_reasoning_effort",
                "plan",
                "checkin",
                "errors",
                "max_share",
            )
        },
    )
usd = 0.0
n = {"A3B": 0, "GPT-6": 0}
lat = {"A3B": 0.0, "GPT-6": 0.0}
for r in rows:
    if "request" in r and "role" in r and "tools" in r:
        who = "GPT-6" if "gpt" in str(r.get("model", "")).lower() else "A3B"
        inp, c, out = (
            r.get("input_tokens") or 0,
            r.get("cached_input_tokens") or 0,
            r.get("output_tokens") or 0,
        )
        cost = ((inp - c) * 10 + c * 1 + out * 50) / 1e6 if who == "GPT-6" else 0.0
        usd += cost
        n[who] += 1
        lat[who] += float(r.get("latency_s") or 0)
        print(
            "  turn %2s %-5s reason %-8s %6.1f s  in %6d (cached %6d) out %4d  tools %s%s"
            % (
                r["request"],
                who,
                str(r.get("reason")),
                float(r.get("latency_s") or 0),
                inp,
                c,
                out,
                r.get("tools"),
                "  $%.3f" % cost if cost else "",
            )
        )
tot = n["A3B"] + n["GPT-6"]
print(
    "decisions %d: A3B %d (%.1f s each), GPT-6 %d (%.1f s each) = %.0f%% by GPT-6 | model time %.0f s | GPT-6 cost $%.2f"
    % (
        tot,
        n["A3B"],
        lat["A3B"] / max(1, n["A3B"]),
        n["GPT-6"],
        lat["GPT-6"] / max(1, n["GPT-6"]),
        100 * n["GPT-6"] / max(1, tot),
        lat["A3B"] + lat["GPT-6"],
        usd,
    )
)

"""Entry point for FR3 episodes on Jetson Thor.

Adds the local robot-package folder (robots_fr3) to the search path of RPent's ``robots`` package so that
``--robot fr3`` resolves to ``robots_fr3/fr3``, then invokes ``rpent.cli.main`` unchanged without modifying
the RPent checkout.

Requires ``PYTHONPATH`` to include the RPent checkout (set automatically by ``run_fr3_task.sh``).
"""

import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if sys.path and os.path.abspath(sys.path[0] or os.getcwd()) == HERE:
    sys.path.pop(0)  # our folder must not shadow planner modules

import robots  # noqa: E402  (the planner's package, found through PYTHONPATH)

EXTRA = os.environ.get("FR3_ROBOTS_DIR") or os.path.join(HERE, "robots_fr3")
if not os.path.isdir(os.path.join(EXTRA, "fr3")):
    sys.exit(f"fr3_main: no fr3 package under {EXTRA}")
if EXTRA not in robots.__path__:
    robots.__path__.append(EXTRA)

# Extend RPent's retryable stream error codes with "Request timed out" so transient cloud gateway timeouts
# follow the standard exponential backoff policy instead of aborting mid-episode. Set FR3_RETRY_TIMEOUTS=0 to disable.
if os.environ.get("FR3_RETRY_TIMEOUTS", "1") != "0":
    import rpent.planner.retry as _retry  # noqa: E402

    if "Request timed out" not in _retry.RETRYABLE_STREAM_CODES:
        _retry.RETRYABLE_STREAM_CODES = (
            *_retry.RETRYABLE_STREAM_CODES,
            "Request timed out",
        )

runpy.run_module("rpent.cli.main", run_name="__main__", alter_sys=True)

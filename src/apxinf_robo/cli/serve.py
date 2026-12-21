"""``apxinf-robo serve`` -- an OpenPI-compatible WebSocket policy server.

All reusable logic lives in libraries: the transport in :mod:`apxinf.serving`,
the policy in ApxInf (``AutoPolicy`` / ``Pi05Policy``), and the per-embodiment
wire contract in :mod:`apxinf_robo.presets`. This file is argument parsing and
wiring -- load an **in-process** policy through the ``apxinf_py`` PyO3 binding
and serve it.

**Embodiment:** ``--robot`` selects the wire keys and the robot pre/post steps,
the way openpi's ``serve_policy.py --policy.config <TrainConfig>`` does. It
defaults to ``franka_libero``; a checkpoint fine-tuned for another robot **must**
name it, because the wire keys, the state routing, and the action encoding all
differ and a mismatch degrades silently rather than failing. ``--image-keys`` /
``--state-key`` override individual fields for a client that already speaks a
fixed dialect.

**State:** each preset decides whether ``state`` is injected (discretized into
the prompt, normalized to [-1, 1] from ``norm_stats``) or dropped --
``--discrete-state`` / ``--no-discrete-state`` override it. ``franka_libero``
drops state; a joint-space robot needs it.

**Images are RGB.** Neither this server nor openpi converts colour: an
``H x W x 3`` uint8 array is taken as RGB as-is. A client reading frames with
OpenCV must ``cv2.cvtColor(img, cv2.COLOR_BGR2RGB)`` first. Resizing *is* done
here (aspect-preserving pad to the model's edge), so any resolution is fine.
"""

from __future__ import annotations

import argparse
import logging
import pathlib

from ..embodiments.base import ROBOT_PRESETS, available_robots, get_robot_preset
from ..engine import (
    load_random_model,
    policy_from_random,
    websocket_server,
)
from .policy import add_policy_options, load_deployment

DEFAULT_ROBOT = "franka_libero"


def add_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Populate ``parser`` with the serving options.

    Split out from :func:`main` so ``apxinf-robo serve`` and a bare
    ``python -m apxinf_robo.cli.serve`` share one definition.
    """
    parser.add_argument(
        "--robot",
        choices=(*available_robots(include_aliases=True), "policy"),
        default=DEFAULT_ROBOT,
        help="embodiment preset: wire keys + robot pre/post steps + action width "
        f"(default: {DEFAULT_ROBOT}). Use policy for native observation keys. A "
        "checkpoint fine-tuned for another robot must name it. Presets are named "
        "<arm>_<key convention>, since the arm alone does not fix the contract.",
    )
    parser.add_argument(
        "--random-weights",
        action="store_true",
        help="serve a checkpoint-free engine with deterministic random weights and "
        "synthetic processors (latency-only; actions are numerically meaningless). "
        "Reproduces --robot's wire keys and view count but not its robot pre/post "
        "steps, which need a checkpoint; the served metadata says robot_steps=false "
        "and startup warns per gap. No --model-dir needed.",
    )
    parser.add_argument("--model-variant", default="bf16")
    add_policy_options(parser)
    # Synthetic-shape knobs, used only with --random-weights (a checkpoint runs its
    # native config). They mirror apxinf_py.ModelRunner.random.
    parser.add_argument("--image-size", type=int, default=224, help="random: image edge")
    parser.add_argument("--max-token-len", type=int, default=200, help="random: max prompt tokens")
    parser.add_argument(
        "--token-count", type=int, default=10, help="random: synthetic prompt length"
    )
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--log-level", default="INFO")
    return parser


def build_parser() -> argparse.ArgumentParser:
    robot_help = "\n".join(f"  {p.describe()}" for p in ROBOT_PRESETS.values())
    parser = argparse.ArgumentParser(
        prog="apxinf-robo serve",
        description="Serve an ApxInf policy through OpenPI's websocket API "
        "(in-process; no subprocess)",
        epilog=f"robot presets (--robot):\n{robot_help}",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    return add_arguments(parser)


def run(args: argparse.Namespace) -> None:
    """Serve until interrupted. ``args`` comes from :func:`build_parser`."""
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper()),
        format="%(asctime)s %(levelname)s %(message)s",
    )
    if not args.random_weights and args.model_dir is None:
        raise ValueError("pass --model-dir, or --random-weights for a checkpoint-free engine")
    if args.random_weights and args.robot == "policy":
        raise ValueError("--robot policy requires a checkpoint")
    if args.random_weights and args.model_dir is not None:
        raise ValueError("--random-weights is checkpoint-free; do not also pass --model-dir")

    if args.random_weights:
        preset = get_robot_preset(args.robot)
        image_keys = args.image_keys if args.image_keys is not None else preset.image_keys
        state_key = args.state_key if args.state_key is not None else preset.state_key
        discrete_state = (
            preset.discrete_state if args.discrete_state is None else args.discrete_state
        )
        metadata = {
            "protocol": "openpi.websocket_policy",
            "model_variant": args.model_variant,
            "policy": preset.name,
            "autotune": bool(args.autotune),
        }
        if args.num_views is not None and args.num_views != len(image_keys):
            raise ValueError(
                f"--num-views {args.num_views} disagrees with the {len(image_keys)} "
                f"camera keys being served ({list(image_keys)}); they name the same "
                "cameras, so they must match"
            )
        if args.policy_options:
            raise ValueError("--policy-options requires a checkpoint")
        tactics = args.tactics
        # Synthetic FP8 has no calibration file; a uniform activation scale keeps the
        # FP8 path on. bf16/int8 need neither calibration nor tactics.
        calibration = str(args.calibration) if args.calibration is not None else None
        if args.model_variant == "fp8_static" and calibration is None:
            calibration = "uniform:1.0"
        action_horizon = args.action_horizon if args.action_horizon is not None else 50
        # The preset's cameras define the synthetic view count unless --num-views is
        # given explicitly, so --robot alone yields a servable synthetic engine.
        num_views = args.num_views if args.num_views is not None else len(image_keys)
        # A checkpoint-free engine still serves the preset's *deployable* width, so a
        # client previews the action shape it will get in production. --action-dim
        # outranks it (and also sets the synthetic model's own width).
        model_dim = args.action_dim or 32
        trim_dim = args.action_dim if args.action_dim is not None else preset.action_dim
        served_dim = trim_dim or model_dim
        # The synthetic path reproduces the preset's wire keys and view count and
        # nothing else: the tokenizer emits a fixed token stream and never reads
        # state, and preset.builder never runs. The published metadata is the wire
        # contract, so name every gap and mark robot_steps=False below -- silently
        # serving half an embodiment under its own name is precisely the mismatch
        # --robot exists to prevent.
        gaps = preset.synthetic_gaps(discrete_state=discrete_state, served_action_dim=served_dim)
        if gaps:
            logging.warning(
                "--random-weights cannot honour %s: %s. The wire keys and view count "
                "are real; the action semantics are not. Use a checkpoint to preview "
                "the full contract.",
                preset.name,
                "; ".join(gaps),
            )
        logging.info(
            "serving checkpoint-free %s random-weights engine (views=%d, H=%d, T=%d) "
            "-- actions are latency-only",
            args.model_variant,
            num_views,
            action_horizon,
            args.token_count,
        )
        handle = load_random_model(
            model=(args.model_type or "pi05"),
            device=args.device,
            model_variant=args.model_variant,
            num_views=num_views,
            image_size=args.image_size,
            action_horizon=action_horizon,
            action_dim=model_dim,
            num_flow_steps=10 if args.num_flow_steps is None else args.num_flow_steps,
            max_token_len=args.max_token_len,
            calibration=calibration,
            tactics=(str(tactics) if tactics is not None else None),
            autotune=bool(args.autotune),
            seed=args.model_seed if args.model_seed is not None else 0,
        )
        policy = policy_from_random(
            handle,
            token_count=args.token_count,
            action_dim=(trim_dim or None),
            seed=args.model_seed if args.model_seed is not None else 0,
            image_keys=image_keys[:num_views],
            state_key=state_key,
            metadata={**metadata, "robot": preset.name, "robot_steps": False},
        )
    else:
        policy = load_deployment(args, args.robot)
    # Clients read the served wire contract off this metadata rather than assuming
    # one: a key mismatch is silent on the wire but visible here. A null state_key
    # is not a gap -- it says this policy drops state, so there is no key to send
    # one under; rendered as "(dropped)" so the log line cannot read as an omission.
    served_state_key = policy.metadata.get("state_key")
    logging.info(
        "serving robot=%s robot_steps=%s H=%d x D=%d image_keys=%s state=%s discrete_state=%s",
        policy.metadata.get("robot", args.robot),
        policy.metadata.get("robot_steps"),
        policy.action_horizon,
        policy.action_dim,
        policy.metadata.get("image_keys", policy.metadata.get("image_key")),
        served_state_key if served_state_key is not None else "(dropped)",
        policy.metadata.get("discrete_state"),
    )
    try:
        websocket_server(policy, args.host, args.port).serve_forever()
    except KeyboardInterrupt:
        logging.info("shutting down")
    finally:
        policy.close()


def main(argv=None) -> None:
    run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()

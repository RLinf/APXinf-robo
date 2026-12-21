"""Shared deployment options for serving and in-process evaluation."""

import argparse
import json
import pathlib

from ..engine import load_policy


def _json_object(value):
    try:
        result = json.loads(value)
    except json.JSONDecodeError as error:
        raise argparse.ArgumentTypeError(error.msg) from error
    if not isinstance(result, dict):
        raise argparse.ArgumentTypeError("expected a JSON object")
    return result


def _split_keys(value):
    keys = tuple(part.strip() for part in value.split(",") if part.strip())
    if not keys:
        raise argparse.ArgumentTypeError("--image-keys needs at least one camera key")
    return keys


_POLICY_FLAGS = {
    "checkpoint": "checkpoint",
    "calibration": "calibration",
    "tactics": "tactics",
    "tokenizer_path": "tokenizer",
    "checkpoint_format": "ckpt_format",
    "asset_id": "asset_id",
    "norm_stats": "norm_stats",
    "norm_key": "norm_key",
    "action_dim": "action_dim",
    "action_horizon": "action_horizon",
    "num_views": "num_views",
    "image_keys": "image_keys",
    "state_key": "state_key",
    "flow_start_time": "flow_start_time",
    "num_flow_steps": "num_flow_steps",
    "seed": "model_seed",
    "discrete_state": "discrete_state",
    "autotune": "autotune",
}


def add_policy_options(parser):
    parser.add_argument("--model-dir", type=pathlib.Path, help="checkpoint directory")
    parser.add_argument("--model-type", help="override the checkpoint policy family")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--checkpoint", type=pathlib.Path, help="override the weights path")
    parser.add_argument("--calibration", type=pathlib.Path, help="variant calibration profile")
    parser.add_argument("--tactics", type=pathlib.Path, help="native tuning recipes")
    parser.add_argument("--tokenizer", type=pathlib.Path, help="override the tokenizer path")
    parser.add_argument("--ckpt-format", help="override the checkpoint layout")
    parser.add_argument("--asset-id", help="override the checkpoint normalization asset")
    parser.add_argument("--norm-stats", type=pathlib.Path, help="override checkpoint normalization")
    parser.add_argument("--norm-key")
    parser.add_argument("--action-dim", type=int, help="deployment action width (0 keeps full width)")
    parser.add_argument("--action-horizon", type=int, help="override the checkpoint horizon")
    parser.add_argument("--num-views", type=int, help="override the checkpoint camera count")
    parser.add_argument("--image-keys", type=_split_keys, help="camera wire keys in model order")
    parser.add_argument("--state-key", help="observation key holding the robot state")
    parser.add_argument("--flow-start-time", type=float, help="override the initial flow timestep")
    parser.add_argument("--num-flow-steps", type=int, help="override the checkpoint flow steps")
    parser.add_argument("--model-seed", type=int, help="override the policy sampling seed")
    parser.add_argument("--autotune", action="store_true", default=None)
    parser.add_argument("--discrete-state", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument(
        "--policy-options", type=_json_object, default=None,
        help="JSON object of additional AutoPolicy options",
    )
    parser.add_argument(
        "--state-layout", choices=("axis-angle", "named-axis-angle", "quaternion"), default="axis-angle",
        help="LIBERO proprioception layout used by this deployment",
    )
    parser.add_argument(
        "--camera-orientation", choices=("rotate-180", "flip-vertical", "native"),
        default="rotate-180", help="transform applied to raw LIBERO camera frames",
    )
    parser.add_argument(
        "--gripper-mode", choices=("signed", "binary-open"), default="signed",
        help="policy output: signed simulator command or 0=closed, 1=open",
    )


def load_deployment(args, robot):
    """Load the same policy and publish the same observation contract for both entry points."""
    from ..presets import build_robot_policy

    policy_options = dict(args.policy_options or {})
    cli_options = {name: getattr(args, flag) for name, flag in _POLICY_FLAGS.items()}
    for name, value in cli_options.items():
        if value is not None:
            if name in policy_options:
                raise ValueError(f"set {name} once, as a flag or in --policy-options")
            policy_options[name] = value
    reserved = {"model_type", "model_variant", "device", "metadata"}
    conflicts = reserved & policy_options.keys()
    if "precision" in policy_options:
        raise ValueError("use --model-variant for model selection")
    if conflicts:
        raise ValueError(f"use dedicated CLI arguments for {sorted(conflicts)}")
    deployment_metadata = {
        "state_layout": args.state_layout,
        "camera_orientation": args.camera_orientation,
        "gripper_mode": args.gripper_mode,
    }
    loading = {
        "model_type": args.model_type, "device": args.device,
        "model_variant": args.model_variant,
    }
    if robot == "policy":
        policy = load_policy(args.model_dir, **loading, **policy_options)
        policy.metadata.update(deployment_metadata)
        return policy
    return build_robot_policy(
        robot, args.model_dir, metadata=deployment_metadata, **loading, **policy_options,
    )


def has_policy_load_options(args):
    """Whether the evaluator was given options that require a local load."""
    return (
        any(getattr(args, flag) is not None for flag in _POLICY_FLAGS.values())
        or args.model_dir is not None
        or args.model_type is not None
        or args.device != "cuda:0"
        or args.policy_options is not None
        or args.state_layout != "axis-angle"
        or args.camera_orientation != "rotate-180"
        or args.gripper_mode != "signed"
    )

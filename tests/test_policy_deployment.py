"""Exercise both CLI entry points through AutoPolicy's real family dispatch."""

import inspect
import json

import numpy as np
import pytest

from apxinf.policies import get_policy
from apxinf_robo.cli import eval_libero, serve
from apxinf_robo.envs.libero import libero_images, libero_state


@pytest.mark.parametrize(
    "model_type, variant, options",
    [
        ("pi05", "fp8_static", {"calibration": "/profile.json"}),
        ("walloss", "fp8_dynamic", {"norm_key": "x2_normal"}),
        ("gr00t", "bf16", {"embodiment": "libero_sim"}),
        ("pi0_fast", "bf16", {"fast_tokenizer_path": "/tokenizer"}),
        ("smolvla", "fp16", {"num_views": 2, "seed": 11}),
        ("cosmos-policy", "bf16", {"image_keys": [
            "observation/wrist_image", "observation/image",
        ]}),
    ],
)
def test_serve_and_eval_send_the_same_policy_options(
    monkeypatch, tmp_path, model_type, variant, options,
):
    policy_class = get_policy(model_type)
    signature = inspect.signature(policy_class.from_pretrained)
    calls = []

    class Policy:
        action_dim = 7
        action_horizon = 16

        def __init__(self, kwargs):
            self.metadata = {
                "action_dim": self.action_dim, "model_variant": variant,
                **{key: kwargs[key] for key in ("image_keys", "state_key", "prompt_key")},
            }

        def close(self):
            pass

    def load(cls, path, **kwargs):
        bound = signature.bind(path, **kwargs)
        if model_type == "cosmos-policy":
            # Cosmos sends everything outside its frontend parameters to PyO3.
            assert bound.arguments["load_options"] == {"model_variant": variant}
        calls.append(kwargs)
        return Policy(kwargs)

    class Server:
        def serve_forever(self):
            pass

    monkeypatch.setattr(policy_class, "from_pretrained", classmethod(load))
    monkeypatch.setattr(serve, "websocket_server", lambda *args: Server())
    (tmp_path / "config.json").write_text(json.dumps({"model_type": model_type}))
    wire_options = []
    if "image_keys" in options:
        wire_options = ["--image-keys", ",".join(options["image_keys"])]
    flags = [
        "--model-dir", str(tmp_path), "--model-variant", variant,
        "--policy-options", json.dumps({key: value for key, value in options.items() if key != "image_keys"}),
        *wire_options,
    ]
    serve.run(serve.build_parser().parse_args(flags))
    evaluation = eval_libero.parse_args([
        "--backend", "in-process", "--results-jsonl", str(tmp_path / "result.jsonl"),
        "--summary-json", str(tmp_path / "summary.json"), *flags,
    ])
    eval_libero.InProcessBackend(evaluation).close()
    assert calls[0] == calls[1]
    assert calls[0]["model_variant"] == variant
    for key, value in options.items():
        actual = list(calls[0][key]) if key == "image_keys" else calls[0][key]
        assert actual == value


def test_native_wire_layouts():
    raw = {
        "robot0_eef_pos": [1, 2, 3],
        "robot0_eef_quat": [0, 0, 0, 1],
        "robot0_gripper_qpos": [4, -4],
    }
    np.testing.assert_array_equal(libero_state(raw, width=8), [1, 2, 3, 0, 0, 0, 4, -4])
    np.testing.assert_array_equal(
        libero_state(raw, layout="quaternion"), [4, -4, 1, 2, 3, 0, 0, 0, 1],
    )
    np.testing.assert_array_equal(
        libero_state(raw, layout="named-axis-angle")["gripper"], [4, -4],
    )
    frame = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)
    np.testing.assert_array_equal(
        libero_images(frame, frame, orientation="flip-vertical")[0], frame[::-1],
    )


@pytest.mark.parametrize("transport", ["in-process", "websocket"])
def test_rollout_uses_the_deployed_observation_and_gripper_conventions(transport):
    frame = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)
    raw = {
        "agentview_image": frame,
        "robot0_eye_in_hand_image": 255 - frame,
        "robot0_eef_pos": [1, 2, 3],
        "robot0_eef_quat": [0, 0, 0, 1],
        "robot0_gripper_qpos": [4, -4],
    }
    sent = []
    engine_actions = np.zeros((5, 7), dtype=np.float32)
    engine_actions[:, -1] = 1

    def infer(observation):
        sent.append(observation)
        return {"actions": engine_actions}

    class Env:
        def reset(self):
            pass

        def set_init_state(self, _):
            return raw

        def step(self, action):
            return raw, 0, action[-1] == -1, {}

    if transport == "in-process":
        backend = eval_libero.InProcessBackend.__new__(eval_libero.InProcessBackend)
        backend._policy = type("Policy", (), {"infer": staticmethod(lambda obs, **_: infer(obs))})()
    else:
        backend = eval_libero.WebsocketBackend.__new__(eval_libero.WebsocketBackend)
        backend._client = type("Client", (), {"infer": staticmethod(infer)})()
    backend.metadata = {
        "state_layout": "quaternion", "camera_orientation": "flip-vertical",
        "gripper_mode": "binary-open",
    }
    episode = eval_libero.run_episode(
        Env(), None, "libero_10", 0, 0, "task", backend, transport, 0, False, 0.5,
    )
    convention = eval_libero.libero_convention()
    assert episode["success"]
    assert episode["action_steps"] == 1
    np.testing.assert_array_equal(sent[0][convention.image_keys[0]], frame[::-1])
    np.testing.assert_array_equal(sent[0][convention.state_key], [4, -4, 1, 2, 3, 0, 0, 0, 1])
    np.testing.assert_array_equal(engine_actions[:, -1], 1)

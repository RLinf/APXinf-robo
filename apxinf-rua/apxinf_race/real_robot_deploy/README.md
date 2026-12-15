# APXInf-RACE Real-Robot Deployment (Franka Research 3 + NVIDIA Jetson Thor)

This directory contains the end-to-end physical robot deployment stack for **APXInf-RACE** on a **Franka Research 3 (FR3)** arm driven directly from an **NVIDIA Jetson Thor** edge module with dual **Intel RealSense D435** RGB-D cameras.

Both the on-device Vision-Language Model (**Qwen3.6-35B-A3B NVFP4** via **ApxInf** or **TensorRT-Edge-LLM**) and the real-time robot/camera HTTP RPC backend run locally on the Jetson Thor (`127.0.0.1`), while sparse senior-planner escalations (**GPT-6**) are issued over HTTPS.

---

## 1. Directory Layout

```text
real_robot_deploy/
├── fr3_env_server.py            # Franky (libfranka 0.21.3) + dual RealSense D435 HTTP RPC server (port 18910)
├── fr3_main.py                  # RPent entrypoint registering `robots_fr3/fr3` without modifying the RPent tree
├── fr3_rpc.py                   # Lightweight client & HSV/Kabsch point-cloud utilities for calibration/operator tools
├── sampling_proxy.py            # Local HTTP proxy (18800 -> 18801) normalizing OpenAI tool-call & sampling params
├── services.sh                  # Unified lifecycle manager for ApxInf/TRT (18801), proxy (18800), and FR3 backend (18910)
├── start_env_server.sh          # Launches `fr3_env_server.py` with configured libfranka / pyrealsense2 paths
├── run_fr3_task.sh              # Headless single-episode launcher (`ecc`, `qwen`, or `gpt` mode)
├── live_episode.sh              # Interactive operator launcher with pre-flight checks, auto-homing, video recording & verdict logging
├── go_home.sh / go_home.py      # Interactive guarded return-to-start-pose tool (5% speed, force-contact guarded)
├── calibrate.py                 # Markerless 3D hand-eye self-calibration (eye-to-hand & eye-in-hand) using a 3 cm blue cube
├── calib_check.py               # Post-calibration 3D projection residual verifier
├── serving/
│   ├── start_apxinf_a3b.sh      # Recommended: ApxInf server (NVFP4 MoE, FP8 KV, MTP depth=3, 4-row verify, 32k vision patch budget)
│   ├── start_trt_a3b_mtp.sh     # Baseline: TensorRT-Edge-LLM 0.12 with MTP speculative decoding
│   └── start_trt_a3b.sh         # Baseline: TensorRT-Edge-LLM 0.12 without speculative decoding
├── robots_fr3/fr3/              # RPent `fr3` robot plugin (primitives, skills, flat-letter vision, prompts & task specs)
├── configs/
│   ├── backend_thor.json        # Robot IP, RealSense serial numbers, home tool pose, and travel height
│   ├── fr3_thor.yaml            # Planner-side hand-eye calibration YAML mapping (live robot)
│   └── fr3_thor_dryrun.yaml     # Provisional calibration mapping for `--dry-run` wiring tests
├── calib/                       # Reference `easy_handeye`-format extrinsic calibration YAMLs
├── calib_provisional/           # Provisional YAMLs used strictly for `--dry-run` offline tests
├── tags/                        # AprilTag fixed-camera shift detector (`tags_check.py` + `reference.json`)
├── tasks_letters/               # 26-letter alphabet board slot layout (`letters_gt.json`)
├── memory_fr3/                  # Initial local memory directory (`MEMORY.md`)
├── secrets/relay.env.example    # Template for cloud senior-planner API credentials
├── pkg_selftest.py              # Offline unit & dry-run self-test suite
├── chain_test.py                # Offline multi-action chaining & contact-stop verification
└── flat_test.py                 # Offline wrist-camera flat-letter alignment (`pick_flat` / `place_flat`) test
```

---

## 2. Hardware & Software Prerequisites

### Hardware
- **Compute**: NVIDIA Jetson Thor (128 GB unified memory) connected to the Franka Control Interface (FCI) over GbE and to two RealSense D435 cameras over USB 3.2.
- **Arm & Gripper**: Franka Research 3 + Franka Hand (FCI enabled, physical E-stop within operator reach).
- **Cameras**:
  - `wrist_1`: Eye-in-hand Intel RealSense D435 mounted on the FR3 flange (`640x480 @ 30 FPS`, depth aligned to color).
  - `third_person`: Eye-to-hand fixed Intel RealSense D435 overlooking the tabletop workspace (`640x480 @ 30 FPS`).

### Software
1. **ApxInf** (built from the root `apxinf/` submodule of `APXinf-robo`, or specify `APXINF_BIN=/path/to/apxinf`).
2. **Checkpoint**: Local directory containing `Qwen3.6-35B-A3B-NVFP4` (`export APXINF_MODEL_DIR=/path/to/Qwen3.6-35B-A3B-NVFP4`).
3. **FR3 Backend Python Environment** (`FRANKA_PYTHON`): Python 3.10+ with `numpy`, `scipy`, `pyrealsense2`, and `franky` (built against `libfranka 0.21.3` with realtime kernel check disabled on Jetson Thor).
4. **RPent Planner Checkout** (`RPENT_ROOT`): Companion `RPent` repository checkout with its virtualenv (`RPENT_PYTHON`).

---

## 3. Configuration

1. **Robot & Camera Identifiers**: Edit [`configs/backend_thor.json`](./configs/backend_thor.json) (or export environment variables before starting `services.sh`):
   ```bash
   export FR3_ROBOT_IP="<YOUR_FR3_FCI_IP>"
   export FR3_WRIST_CAMERA_SERIAL="<WRIST_REALSENSE_SERIAL>"
   export FR3_EXTERNAL_CAMERA_SERIAL="<EXTERNAL_REALSENSE_SERIAL>"
   ```
2. **Cloud Senior-Planner Credentials** (required for `ecc` hybrid and `gpt` cloud-only modes; not needed for `qwen` local-only mode):
   ```bash
   cp secrets/relay.env.example secrets/relay.env
   # Edit secrets/relay.env with CLOUD_API_BASE_URL and CLOUD_API_KEY
   bash check_relay.sh
   ```

---

## 4. Offline Verification (No Hardware or Network Required)

Before connecting to the robot, verify prompt rendering, coordinate transforms, workspace/contact guards, multi-action chaining, and flat-object wrist vision offline:

```bash
export RPENT_ROOT=/path/to/RPent
PYTHONPATH="$RPENT_ROOT" "$RPENT_ROOT/.venv/bin/python" -B pkg_selftest.py
PYTHONPATH="$RPENT_ROOT" "$RPENT_ROOT/.venv/bin/python" -B chain_test.py
```

When connected to the FR3 and RealSense cameras on Jetson Thor, you can also test the full RPC toolkit wiring in `--dry-run` mode (reads live robot/camera state while sending zero motion commands to the arm):

```bash
bash start_env_server.sh --dry-run --port 18910 &
PYTHONPATH="$RPENT_ROOT" "$RPENT_ROOT/.venv/bin/python" -B pkg_selftest.py \
  --backend http://127.0.0.1:18910 --robot-config configs/fr3_thor.yaml
```

---

## 5. Camera Calibration & Drift Check

- **Self-Calibration (`calibrate.py`)**: Place a 3 cm blue cube in the workspace, ensure the physical E-stop is in hand, start the live backend (`bash services.sh start --live`), and run:
  ```bash
  python3 -B calibrate.py --out calib --port 18910
  ```
  The arm automatically locates and grasps the cube, sweeps a 3D grid to fit the eye-to-hand extrinsic (`calib/fr3_external_cube_eye_on_base.yaml`), places the cube at a known base coordinate, observes it from multiple wrist poses/yaws to fit the eye-in-hand extrinsic (`calib/fr3_wrist_cube_eye_on_hand.yaml`), and validates held-out 3D residuals (`< 12 mm`).
- **Fixed-Camera Shift Guard (`tags/tags_check.py`)**: When four AprilTags are affixed to the table corners, record a baseline once via `python3 -B tags/tags_check.py record` and `live_episode.sh` will automatically verify prior to every episode that the external camera has not shifted.

---

## 6. Running Real-Robot Evaluations

> **Safety Notice**: Every motion is hardware-enforced inside `fr3_env_server.py` (workspace bounding box $x \in [0.25, 0.75]\,\text{m}, y \in [-0.45, 0.45]\,\text{m}, z \in [0.004, 0.38]\,\text{m}$, 5% base dynamics, real-time external-force contact stops at $4\text{–}8\,\text{N}$, and zero automatic reflex clearing). Always keep the physical E-stop within immediate reach.

### Start Local Services on Jetson Thor
```bash
export APXINF_MODEL_DIR=/path/to/Qwen3.6-35B-A3B-NVFP4
export RPENT_ROOT=/path/to/RPent

# Launch ApxInf server (18801) + proxy (18800) + live FR3 backend (18910)
bash services.sh start --apxinf --live
bash services.sh status
```
*(To compare against the TensorRT-Edge-LLM MTP baseline, stop services with `bash services.sh stop` and run `EDGELLM_ROOT=/path/to/edgellm bash services.sh start --mtp --live`.)*

### Benchmark Tasks

1. **Two Cubes onto a Plate (`task_id = 0`)**:
   ```bash
   # Pre-flight check only (never moves the arm)
   bash live_episode.sh --check --big 0 ecc 1 6 3

   # Interactive live episode (prompts for operator confirmation `GO` before homing & starting)
   bash live_episode.sh --big 0 ecc 1 6 3      # APXInf-RACE (A3B on Thor + GPT-6 escalation)
   bash live_episode.sh --big 0 qwen           # On-device A3B alone
   bash live_episode.sh --big 0 gpt            # Cloud GPT-6 alone
   ```

2. **Alphabet Board Word Spelling (`task_id = 3`, default word `DAI`)**:
   ```bash
   # Uses wrist-camera contour alignment (`pick_flat` / `place_flat`) and controlled finger-gap narrowing
   bash live_episode.sh --word DAI 3 ecc 1 6 3
   bash live_episode.sh --word DAI 3 qwen
   bash live_episode.sh --word DAI 3 gpt
   ```

3. **Return Arm to Home Pose Between Episodes**:
   ```bash
   bash go_home.sh
   ```

4. **Summarize Episode Telemetry & Convert Recorded Camera Streams**:
   ```bash
   python3 -B summarize_run.py runs/<run_dir>
   python3 -B rec_to_jpeg.py runs/<run_dir>_video
   ```

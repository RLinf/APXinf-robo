# APXInf-RACE

**APXInf-RACE** is an edge-cloud collaborative agentic runtime and hardware-aware serving stack for long-horizon robotic manipulation. It pairs a fast on-device Vision-Language Model (**Qwen3.6-35B-A3B NVFP4** served by **[ApxInf](https://github.com/infinigence/ApxInf)** on **NVIDIA Jetson Thor** or local GPUs) with sparse, budgeted escalation to a frontier cloud planner (**GPT-6**).

<img width="2551" height="1225" alt="image" src="https://github.com/user-attachments/assets/5af3dee6-114b-4e0e-a9fc-7fb081e5ed4a" />


---

## Architecture Overview

1. **Importance-Guided Routing Search (T1)**
   - **Stage 1 — Edge Task Memory Consolidation**: Adapts task recipes and spatial/kinematic notes to the on-device worker's action distribution, freezing a content-addressed SHA-256 memory corpus.
   - **Stage 2 — 6-Config Escalation Ladder Search**: Searches a compact 6-rung routing ladder $\theta_1 \dots \theta_6$ parameterized by `(opening_plan, periodic_checkin_K, consecutive_error_threshold_N)` with monotonic early stopping ($\mathcal{T}[\tau] \leftarrow \theta_i$).
   - **Stage 3 — Targeted Failure Reflection & Corrections**: Synthesizes concise corrective rules from failure trajectories without inflating steady-state prompt budgets.
2. **Shared-VLA Concurrent Search & Queue-Wait Accounting (T2)**
   - Multiplexes $W$ parallel evaluation workers onto $G$ shared VLA servers via per-session FIFO RPC queues while excluding shared-server queue wait from per-episode planner timeout budgets.
3. **Low-Latency Edge VLM Serving on Jetson Thor via ApxInf (T3)**
   - Serves **Qwen3.6-35B-A3B (NVFP4 MoE + FP8 dynamic KV cache)** on Jetson Thor with 3-token MTP speculative decoding, 4-row batched verification, high-budget vision patch encoding (`APXINF_IMAGE_PATCH_BUDGET=32768`), prefix/context reuse, and lenient `<tool_call>` parsing.

---

## Codebase Structure & Companion RPent Integration

APXInf-RACE spans two tightly integrated components:

| Component | Location | Scope |
|---|---|---|
| **Physical Robot Deployment (Franka FR3 + Jetson Thor)** | [`./real_robot_deploy/`](./real_robot_deploy/) | On-device **ApxInf** & **TensorRT-Edge-LLM** serving launchers, Franky/libfranka + dual RealSense D435 HTTP RPC server, markerless 3D camera self-calibration, AprilTag drift guard, and real-world manipulation tasks (**Two Cubes onto a Plate** & **26-Letter Alphabet Board Word Spelling**) |
| **Simulation Benchmarks & Edge-Cloud Planner Runtime** | Companion **RPent** integration ([`RLinf/RPent`](https://github.com/RLinf/RPent), staged on [`sparklesea/RPent` (`feat/qwen-gpt-escalation-parallel`)](https://github.com/sparklesea/RPent/tree/feat/qwen-gpt-escalation-parallel) / [PR #3](https://github.com/sparklesea/RPent/pull/3)) | Core escalation wrapper (`rpent/planner/escalation.py`), stateless image-windowing & two-step stop verification, shared-VLA queue accounting (`rpent/utils/sys_meas.py`), and benchmark pipelines for **LIBERO-PRO** (`scripts/ecc/`), **RoboCasa365** (`scripts/ecc_robocasa/`), and **RoboTwin 2.0** (`scripts/ecc_robotwin/`) |

---

## Quick Start — Physical Franka FR3 + Jetson Thor

See **[`real_robot_deploy/README.md`](./real_robot_deploy/README.md)** for complete setup, offline verification, camera calibration, safety checks, and live episode execution instructions.

```bash
cd apxinf-rua/apxinf_race/real_robot_deploy

# 1. Run offline self-tests (requires only an RPent Python environment; no hardware or API keys needed)
RPENT_ROOT=/path/to/RPent PYTHONPATH=/path/to/RPent python3 -B pkg_selftest.py
RPENT_ROOT=/path/to/RPent PYTHONPATH=/path/to/RPent python3 -B chain_test.py

# 2. Start on-device ApxInf VLM server (18801), proxy (18800), and FR3 backend (18910) on Jetson Thor
export APXINF_MODEL_DIR=/path/to/Qwen3.6-35B-A3B-NVFP4
export FR3_ROBOT_IP=<YOUR_FR3_FCI_IP>
bash services.sh start --apxinf --live

# 3. Pre-flight check & interactive live episode (E-stop within reach)
RPENT_ROOT=/path/to/RPent bash live_episode.sh --check 0
RPENT_ROOT=/path/to/RPent bash live_episode.sh --big 0 ecc 1 6 3          # Task 0: Two Cubes onto a Plate
RPENT_ROOT=/path/to/RPent bash live_episode.sh --word DAI 3 ecc 1 6 3     # Task 3: Spell "DAI" on 26-letter board
```

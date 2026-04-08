# NVEX: Neural Versatile Embodied eXperience

### Introduction
A reinforcement learning simulation environment for training the **Unitree G1 humanoid robot** on household tasks — from robust locomotion to LLM-guided long-horizon manipulation. Built on **NVIDIA Isaac Lab** with a 4-level task hierarchy designed for sim-to-real transfer.

---

## Overview

NVEX trains a general-purpose embodied AI policy through a progressive curriculum:

| Level | Task | Description |
|---|---|---|
| **L1** | Locomotion | Stable gait on tile, carpet, hardwood, ramps, and step thresholds |
| **L2** | Manipulation | Vision-guided grasping and articulated object interaction (doors, drawers) |
| **L3** | Whole-Body | Loco-manipulation coordination — carry-and-walk, crouch-and-reach |
| **L4** | Reasoning | LLM-commanded long-horizon household instructions |

Key design goals:
- **Sim-to-real gap reduction** via physics constraint reward terms and actuator-level motor modeling
- **4096+ parallel environments** on a single GPU cluster via Isaac Lab's `ManagerBasedRLEnv`
- **Modular reward system** — every term is independently tunable via `RewardsCfg`
- **HDF5 data export** for offline RL and VLA (Vision-Language-Action) model fine-tuning

---

## Requirements

### Hardware

| Component | Minimum | Recommended |
|---|---|---|
| GPU | NVIDIA RTX 3090 (24 GB) | NVIDIA A100 (80 GB) |
| CPU | 16 cores | 32+ cores |
| RAM | 64 GB | 128 GB |
| Storage | 100 GB SSD | 500 GB NVMe |

### Software

| Dependency | Version |
|---|---|
| OS | Ubuntu 22.04 |
| NVIDIA Driver | ≥ 535.xx |
| CUDA | 12.1+ |
| Python | 3.9 – 3.11 |
| Isaac Sim | 4.0+ |
| Isaac Lab | 1.0+ |
| rsl_rl | 1.0+ |

---

## Installation

### 1. Install Isaac Sim & Isaac Lab

Follow the official Isaac Lab installation guide:
[https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/)

Verify your Isaac Lab install:

```bash
python -c "import isaaclab; print(isaaclab.__version__)"
```

### 2. Clone NVEX

```bash
git clone https://github.com/alchedata/nvex.git
cd nvex
```

### 3. Install Python Dependencies

```bash
# Using the Isaac Lab Python interpreter (recommended)
${ISAACLAB_PATH}/isaaclab.sh -p -m pip install -e .

# Or using your own environment
pip install -e .
```

### 4. Convert G1 URDF to USD

Download the official Unitree G1 URDF and run the conversion:

```bash
# Set the path to your G1 URDF
export G1_URDF_PATH=/path/to/unitree_g1/g1.urdf

${ISAACLAB_PATH}/isaaclab.sh -p scripts/convert_urdf.py \
    --input ${G1_URDF_PATH} \
    --output exts/isaaclab_g1/isaaclab_g1/assets/g1_robot.usd \
    --merge-joints
```

Validate the converted asset:

```bash
${ISAACLAB_PATH}/isaaclab.sh -p scripts/validate_asset.py \
    --asset exts/isaaclab_g1/isaaclab_g1/assets/g1_robot.usd
```

Expected output: joint count (23–43), sensor status, and a 5-second stand-still simulation.

---

## Project Structure

```
nvex/
├── PRD.md                          # Full product requirements document
├── pyproject.toml                  # Package config (name: nvex)
├── scripts/
│   ├── train.py                    # Main training entrypoint
│   ├── play.py                     # Policy rollout + visualization
│   ├── convert_urdf.py             # G1 URDF → USD conversion
│   └── validate_asset.py           # Asset joint/sensor validation
├── exts/
│   └── isaaclab_g1/
│       └── isaaclab_g1/
│           ├── assets/
│           │   └── g1_robot_cfg.py     # G1 ArticulationCfg + DCMotorCfg
│           ├── configs/
│           │   ├── envs/               # Task environment configs (L1–L4)
│           │   └── agents/             # PPO / rsl_rl agent configs
│           ├── rewards/
│           │   ├── terms.py            # All reward term functions
│           │   └── registry.py         # RewardsCfg dataclasses
│           ├── scene/                  # Procedural scene generator
│           ├── exporter/               # HDF5 state-action exporter
│           ├── training/
│           │   ├── launcher.py         # TrainingLauncher + config
│           │   ├── checkpoints.py      # Save / resume logic
│           │   ├── tensorboard.py      # Metric logging
│           │   └── seeding.py          # Reproducible seed init
│           ├── reasoning/              # L4 LLM planner interface
│           └── whole_body/             # L3 whole-body task logic
├── tests/
│   ├── test_configs.py
│   ├── test_rewards.py
│   ├── test_scene_generator.py
│   ├── test_exporter.py
│   └── test_training.py
└── openspec/
    └── changes/
        └── nvex-rl-env/            # Design specs and task list
```

---

## Running Training

All training commands use `scripts/train.py`. The first positional argument is the **task name** which maps to a registered Isaac Lab environment.

### L1 — Locomotion

```bash
${ISAACLAB_PATH}/isaaclab.sh -p scripts/train.py \
    Isaac-G1-Locomotion-v0 \
    --seed 42 \
    --max-iterations 3000
```

### L2 — Manipulation

```bash
${ISAACLAB_PATH}/isaaclab.sh -p scripts/train.py \
    Isaac-G1-Manipulation-v0 \
    --seed 42 \
    --max-iterations 5000
```

### L3 — Whole-Body

```bash
${ISAACLAB_PATH}/isaaclab.sh -p scripts/train.py \
    Isaac-G1-WholeBody-v0 \
    --seed 42 \
    --max-iterations 8000
```

### Resume from Checkpoint

```bash
${ISAACLAB_PATH}/isaaclab.sh -p scripts/train.py \
    Isaac-G1-Locomotion-v0 \
    --resume logs/nvex/Isaac-G1-Locomotion-v0/run_001/checkpoints/iter_1000.pt
```

### Common Training Options

| Flag | Default | Description |
|---|---|---|
| `--seed` | `42` | Random seed for reproducibility |
| `--max-iterations` | `1000` | Number of PPO update iterations |
| `--resume` | `None` | Path to checkpoint `.pt` file |
| `--num-envs` | `4096` | Number of parallel environments |
| `--video` | `False` | Enable video logging (every 500 iters) |
| `--export-data` | `False` | Enable HDF5 state-action export |
| `--output-dir` | `logs/nvex` | Root directory for logs, checkpoints, videos |

---

## Visualization (Play Mode)

Load a trained checkpoint and render a policy rollout:

```bash
${ISAACLAB_PATH}/isaaclab.sh -p scripts/play.py \
    Isaac-G1-Locomotion-v0 \
    --checkpoint logs/nvex/Isaac-G1-Locomotion-v0/run_001/checkpoints/best.pt \
    --num-envs 4 \
    --video-length 30
```

This opens the Isaac Sim GUI and renders the policy for 30 seconds. Recorded video is saved to the checkpoint directory.

---

## Monitoring Training

NVEX logs all metrics to Tensorboard. Launch the dashboard:

```bash
tensorboard --logdir logs/nvex
```

Key metrics:

| Metric | Expected Trend |
|---|---|
| `mean_episode_reward` | Increasing |
| `mean_episode_length` | Increasing (fewer early falls) |
| `policy_loss` | Decreasing then plateau |
| `value_loss` | Decreasing |
| `entropy` | Gradual decrease (policy becomes more deterministic) |

> **Tip:** Watch the video logs every 500 iterations. Non-natural joint oscillations are the earliest signal of misconfigured reward weights — catch them before they compound over thousands of iterations.

---

## Running Tests

```bash
# Run the full test suite
${ISAACLAB_PATH}/isaaclab.sh -p -m pytest tests/ -v

# Run a specific module
${ISAACLAB_PATH}/isaaclab.sh -p -m pytest tests/test_rewards.py -v
${ISAACLAB_PATH}/isaaclab.sh -p -m pytest tests/test_scene_generator.py -v
${ISAACLAB_PATH}/isaaclab.sh -p -m pytest tests/test_training.py -v
```

Smoke test (5 iterations, no GPU required for configs):

```bash
${ISAACLAB_PATH}/isaaclab.sh -p scripts/train.py \
    Isaac-G1-Locomotion-v0 \
    --max-iterations 5 \
    --num-envs 16 \
    --seed 0
```

---

## Data Export (for VLA Fine-Tuning)

Enable HDF5 export during training to collect state-action pairs:

```bash
${ISAACLAB_PATH}/isaaclab.sh -p scripts/train.py \
    Isaac-G1-Manipulation-v0 \
    --export-data \
    --output-dir logs/nvex_data
```

Exported files are written to `logs/nvex_data/Isaac-G1-Manipulation-v0/data/episodes.hdf5`.

Convert to LeRobot format for VLA fine-tuning:

```bash
python scripts/convert_to_lerobot.py \
    --input logs/nvex_data/Isaac-G1-Manipulation-v0/data/episodes.hdf5 \
    --output datasets/g1_manipulation_lerobot/
```

---

## Reward Tuning

All reward weights are set in `RewardsCfg` dataclasses under `exts/isaaclab_g1/isaaclab_g1/rewards/registry.py`. Override any weight at launch:

```python
# exts/isaaclab_g1/isaaclab_g1/configs/envs/locomotion_env_cfg.py
from isaaclab_g1.rewards.registry import LocomotionRewardsCfg

rewards = LocomotionRewardsCfg(
    velocity_tracking_weight=1.0,
    torque_penalty_weight=-0.0002,   # increase to force smoother motions
    joint_limit_penalty_weight=-10.0,
    action_smoothness_weight=-0.01,
)
```

Physics constraint terms (`torque_penalty`, `action_smoothness`, `joint_limit_penalty`) are the primary levers for **sim-to-real transfer quality**. Do not zero them out.

---

## Roadmap

| Milestone | Target | Status |
|---|---|---|
| M1: G1 asset validation | Week 2 | In Progress |
| M2: L1 locomotion training | Week 4 | Pending |
| M3: L2/L3 manipulation + whole-body | Week 8 | Pending |
| M4: L4 LLM reasoning integration | Week 12 | Pending |

See [PRD.md](PRD.md) for full acceptance criteria per milestone.

---

## License

Apache 2.0. See `LICENSE` for details.

---

## Citation

If you use NVEX in your research, please cite:

```bibtex
@software{nvex2026,
  title  = {NVEX: Neural Versatile Embodied eXperience},
  author = {Wang, Fei},
  year   = {2026},
  url    = {https://github.com/alchedata/nvex}
}
```

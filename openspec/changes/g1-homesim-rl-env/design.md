## Context

G1-HomeSim is a greenfield RL simulation environment for the Unitree G1 humanoid robot, built on NVIDIA Isaac Lab. The project has no existing codebase — only a PRD. The design must follow Isaac Lab conventions (task environment classes, manager-based workflow, `rsl_rl` integration) while accommodating a 4-level task hierarchy unique to home robotics.

Isaac Lab provides the core simulation loop, physics (PhysX), and parallel environment management. We layer on top: G1 asset configuration, task-specific reward managers, scene generators, and a data export pipeline.

**Constraints:**
- Must run on Isaac Sim 4.0+ (USD pipeline, PhysX 5)
- Training via `rsl_rl` PPO; compatible with Isaac Lab's `RslRlOnPolicyCfg`
- G1 URDF must be converted to USD before use
- Sim-to-real gap reduction is a first-class requirement, not an afterthought

## Goals / Non-Goals

**Goals:**
- Modular Isaac Lab task environment for G1 covering L1–L4 task hierarchy
- Reproducible training pipeline with checkpointing and video logging
- Domain randomization on terrain, materials, and object properties
- Multi-component reward system that is independently tunable per component
- State-action export pipeline for offline learning / VLA fine-tuning
- Procedural scene generation for diverse household layouts

**Non-Goals:**
- Real-time deployment interface (sim only in this phase)
- Multi-robot / collaborative tasks
- Photorealistic rendering (semantic fidelity over visual fidelity)
- Support for robot platforms other than G1

## Decisions

### D1: Isaac Lab Manager-Based Environment

**Choice:** Use Isaac Lab's `ManagerBasedRLEnv` (not legacy `VecEnvBase`) for all task environments.

**Rationale:** Manager-based design separates observation, action, reward, termination, and curriculum concerns into discrete managers, making per-component tuning and multi-task extension straightforward. It aligns with Isaac Lab's current recommended pattern and enables clean reward weight sweeps.

**Alternative considered:** `DirectRLEnv` — simpler but monolithic; reward tuning requires touching core task code.

---

### D2: Hierarchical Task as Separate Environment Classes

**Choice:** Implement L1–L4 as independent `ManagerBasedRLEnv` subclasses sharing a common G1 asset config, rather than a single multi-task env.

**Rationale:** Each task level has different observation spaces, reward structures, and termination conditions. Sharing asset config (G1 USD, actuator params) via a common `G1RobotCfg` dataclass avoids duplication without coupling task logic.

**Alternative considered:** Single env with task-level flags — increases complexity and makes independent curriculum tuning harder.

---

### D3: rsl_rl for Training

**Choice:** Use `rsl_rl` PPO as the primary training algorithm, integrated via Isaac Lab's `RslRlOnPolicyRunner`.

**Rationale:** `rsl_rl` is the de-facto standard for Isaac Lab locomotion training (used in legged_gym, humanoid benchmarks). It provides efficient GPU-side value function updates and integrates directly with Isaac Lab's tensor observation pipeline.

**Alternative considered:** `stable-baselines3` — CPU-bound rollout collection creates bottleneck at scale.

---

### D4: Reward as Composable Term Functions

**Choice:** Each reward component (velocity tracking, torque penalty, task success, etc.) is a standalone function registered with Isaac Lab's `RewardManager`, with weights in a `RewardsCfg` dataclass.

**Rationale:** Enables per-term weight tuning without modifying reward logic. Supports ablation studies (zero-out physics terms to isolate task signal). Mirrors Isaac Lab convention from `isaaclab_tasks`.

---

### D5: Procedural Scene via Isaac Lab's TerrainImporter + USD Variants

**Choice:** L1 uses `TerrainImporter` with custom terrain meshes (ramps, carpets, tile). L2–L4 use procedurally assembled USD stages with randomized PartNet-Mobility furniture placement.

**Rationale:** TerrainImporter handles parallel terrain replication efficiently. USD variant sets allow object property randomization (material, mass, scale) without duplicating assets.

---

### D6: Data Export via Episode Hooks

**Choice:** State-action pairs collected via a post-step callback hook, buffered per-episode, and flushed to HDF5 on episode termination.

**Rationale:** HDF5 supports efficient sequential writes and random-access reads (for offline RL dataloaders). Episode-level flushing avoids memory accumulation in long runs. Format is compatible with standard VLA fine-tuning pipelines (LeRobot, DROID).

## Risks / Trade-offs

- **G1 USD conversion fidelity** → Mitigation: Validate joint ranges, collision meshes, and inertia tensors against G1 physical specs before any policy training. Use joint drive tests (position + velocity mode) as acceptance criteria for M1.

- **Sim-to-real gap in contact dynamics** → Mitigation: Randomize foot friction, floor restitution, and actuator delay. Add torque/jerk penalties in reward to force policies toward smooth motions that transfer better.

- **PartNet-Mobility asset compatibility with USD pipeline** → Mitigation: Pre-process a curated subset of PartNet assets (doors, drawers, cups, boxes) into USD with validated articulation joints. Maintain an asset registry with compatibility status.

- **Training instability across L1–L4** → Mitigation: Train each level independently first; compose only after stable single-task policies exist. Use curriculum learning within each level (start with easy terrain / simple objects).

- **LLM integration latency (L4)** → Mitigation: LLM operates as a high-level task planner at low frequency (0.5–1 Hz); low-level control remains a fast RL policy. Interface via structured goal specification, not token-by-token.

## Migration Plan

This is greenfield — no existing system to migrate.

**Deployment sequence:**
1. M1: Asset + joint drive validation (no RL)
2. M2: L1 PPO training; validate zero-shot terrain transfer
3. M3: L2/L3 training; validate grasp success rate
4. M4: L4 LLM planner integration; validate long-horizon success rate
5. Each milestone includes a rollout checkpoint and video review before proceeding

**Rollback:** Per-milestone Git tags; revert to prior checkpoint if downstream milestone destabilizes earlier policy behavior.

## Open Questions

- Which LLM provider/interface for L4? (local ONNX export vs. API call) — decision deferred to M4
- Should L3 whole-body use a single policy or a hierarchy (loco policy + manip policy with hand-off)? — deferred to M3
- PartNet-Mobility license compatibility with internal dataset hosting? — needs legal check before M3

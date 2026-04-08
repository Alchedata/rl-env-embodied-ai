# Product Requirements Document: NVEX
## Neural Versatile Embodied eXperience — Household Simulation Environment for Unitree G1

| Field | Details |
|---|---|
| **Project** | NVEX — Neural Versatile Embodied eXperience |
| **Version** | v1.2 |
| **Owner** | Fei Wang |
| **Platform** | NVIDIA Isaac Lab / Isaac Sim 4.0+ |
| **Robot** | Unitree G1 (Full-size Humanoid, Bipedal) |
| **Status** | M1 In Progress |

---

## 1. Vision & Background

### 1.1 Problem Statement

Humanoid robot hardware has matured rapidly. The Unitree G1 offers a capable, affordable bipedal platform with dexterous manipulation. However, the critical bottleneck for deploying general-purpose embodied AI is no longer hardware — it is **large-scale, high-quality training data**.

Physical labs cannot supply the tens of millions of diverse interaction samples required to train a robust, generalizable policy. A single manipulation trial takes seconds to minutes in the real world; the same trial can be parallelized across thousands of simulated environments simultaneously.

### 1.2 Why Simulation First

Simulation provides three compounding advantages:

1. **Scale**: 4096+ parallel environments running simultaneously on a single GPU cluster, generating data orders of magnitude faster than physical experiments.
2. **Safety**: Policies can fall, collide, and fail without damaging hardware or injuring operators. Exploration can be aggressive.
3. **Diversity**: Procedural generation provides an effectively infinite set of scene configurations, object placements, material properties, and task variants — eliminating the narrow distribution problem of fixed lab setups.

### 1.3 Project Goal

Build a high-fidelity, procedurally diverse household simulation environment that enables the Unitree G1 to evolve — through reinforcement learning — from robust low-level locomotion to high-level semantic task execution. The environment must close the sim-to-real gap sufficiently for zero-shot policy transfer to the physical robot.

---

## 2. Robot Specification

### 2.1 Digital Twin (USD Asset)

The Unitree G1 is modeled as a high-performance USD (Universal Scene Description) asset converted from the official URDF:

| Property | Specification |
|---|---|
| Degrees of Freedom | 23 (base config) to 43 (with dexterous hands) |
| Collision Meshes | Simplified on finger joints (convex hull approximation) to reduce PhysX overhead |
| Visual Meshes | Full-resolution for Replicator rendering |
| Asset Format | USD (Isaac Sim 4.0 compatible) |

**Conversion pipeline:** `G1.urdf` → Isaac Lab `urdf_converter` → `g1_robot.usd` with validated inertia tensors and joint axes.

### 2.2 Actuator Model

Each joint is driven by a `DCMotorCfg` instance that replicates physical G1 motor characteristics:

| Parameter | Description |
|---|---|
| `stiffness` ($k_p$) | Position feedback gain (N·m/rad) |
| `damping` ($k_d$) | Velocity feedback gain (N·m·s/rad) |
| `friction` | Static + Coulomb friction (N·m) |
| `armature` | Rotor inertia contribution |
| `control_delay` ($\Delta_t$) | Command latency in simulation steps (~1–2 steps at 200 Hz) |

The actuator model is the primary mechanism for closing the **sim-to-real gap** at the joint level. Per-joint parameters are calibrated against physical G1 measurements.

### 2.3 Sensor Suite

**Proprioceptive (onboard):**

| Sensor | Output | Rate |
|---|---|---|
| IMU (6-axis) | Linear acceleration (3D) + angular velocity (3D) | 200 Hz |
| Foot force sensors | Normal force per foot (2 × scalar) | 200 Hz |
| Joint encoders | Position + velocity for all active DoFs | 200 Hz |

**Exteroceptive (environmental):**

| Sensor | Output | Notes |
|---|---|---|
| RGB-D Camera (head) | Color image (640×480) + depth map | Configurable resolution |
| Point Cloud | 3D point cloud from depth | Derived from depth + intrinsics |
| Semantic Segmentation | Per-pixel class IDs | Generated via NVIDIA Replicator |

---

## 3. Environment & Scene Construction

### 3.1 Procedural Scene Generation (PCG)

Household scenes are generated programmatically at episode initialization rather than hand-authored. This ensures policy training is exposed to a wide distribution of configurations:

- **Room types:** Living room, bedroom, kitchen — each with type-specific furniture templates
- **Layout algorithm:** Furniture assets are placed at valid, non-overlapping positions within a rectangular room boundary using a spatial sampling strategy
- **Connectivity:** Navigation paths between task-relevant locations (e.g., sink → table) are verified to be unobstructed at generation time

### 3.2 Interactive Asset Library

Furniture and objects are sourced from the **PartNet-Mobility** dataset, pre-processed into USD with functional articulations:

| Asset Type | Interaction Mode | Joint Type |
|---|---|---|
| Door | Push/pull to open | Revolute (0°–120°) |
| Drawer | Pull to open | Prismatic (0–30 cm) |
| Refrigerator door | Open/close | Revolute |
| Cabinet | Open door | Revolute |
| Cup / bottle | Grasp, carry, pour | Rigid body |
| Box | Grasp, carry, place | Rigid body |

A curated **asset registry** (JSON index) tracks USD paths, joint limits, mass properties, and semantic class labels for each asset.

### 3.3 Domain Randomization

Domain randomization is applied at every episode reset to train policies that are robust to real-world variability:

**Environment-level:**

| Property | Randomization Range |
|---|---|
| Floor friction (tile) | $\mu \in [0.3, 0.7]$ |
| Floor friction (carpet) | $\mu \in [0.6, 1.2]$ |
| Floor friction (hardwood) | $\mu \in [0.25, 0.6]$ |
| Restitution coefficient | $e \in [0.0, 0.3]$ |
| Lighting intensity | ±30% from nominal |

**Object-level:**

| Property | Randomization Range |
|---|---|
| Mass | Nominal ± 20% |
| Center of mass offset | ± 5% of bounding box |
| Surface friction | Nominal ± 30% |

**Robot-level:**

| Property | Randomization Range |
|---|---|
| Initial joint positions | Neutral ± 0.1 rad |
| Initial base linear velocity | $\mathcal{N}(0, 0.05)$ m/s |
| Actuator parameter noise | ± 5% on $k_p$, $k_d$ |

---

## 4. Task Architecture

The environment supports a four-level task hierarchy designed as a curriculum from basic motor skills to semantic reasoning. Each level builds on the capabilities of the level below.

```
L4  ┌─────────────────────────────────────────────────────┐
    │  Semantic Reasoning: LLM-commanded long-horizon tasks│
    └──────────────────────────┬──────────────────────────┘
L3  ┌─────────────────────────────────────────────────────┐
    │  Whole-Body Coordination: loco + manip simultaneously│
    └──────────────────────────┬──────────────────────────┘
L2  ┌─────────────────────────────────────────────────────┐
    │  Manipulation: vision-guided grasping & interaction  │
    └──────────────────────────┬──────────────────────────┘
L1  ┌─────────────────────────────────────────────────────┐
    │  Locomotion: robust gait on diverse indoor terrain   │
    └─────────────────────────────────────────────────────┘
```

### 4.1 L1 — Robust Locomotion

**Goal:** Train a stable, energy-efficient gait policy that generalizes across the full range of indoor household surfaces and transitions.

**Task specifics:**
- Velocity command input: $(v_x, v_y, \omega_z)$ — forward, lateral, and yaw rate
- Terrain types: flat tile, carpet (raised pile), hardwood, step thresholds (≤5 cm), ramps (≤10°), carpet-to-tile transitions
- Episode length: 10–20 seconds

**Key challenges:**
- Carpet pile introduces variable effective friction and energy loss
- Step thresholds require foot clearance coordination
- Material transitions create instantaneous friction discontinuities that destabilize naive policies

### 4.2 L2 — Perception-Guided Manipulation

**Goal:** Train a manipulation policy that uses RGB-D observations to locate, reach, and grasp household objects, and to interact with articulated furniture.

**Task specifics:**
- **Object grasping:** Pick up cups, bottles, and boxes from randomized table positions
- **Articulated interaction:** Open doors (≥60° rotation), pull drawers (≥15 cm)
- Observation includes: RGB image, depth map, wrist pose, joint states
- Success criterion: stable grasp + lift ≥5 cm (for grasping); target joint angle reached (for articulated objects)

**Key challenges:**
- Grasping requires precise finger coordination (multi-point contact)
- Depth noise and calibration errors must be handled robustly
- Articulated object dynamics vary significantly across assets

### 4.3 L3 — Whole-Body Coordination

**Goal:** Train unified policies that coordinate locomotion and manipulation simultaneously — a prerequisite for practical household task completion.

**Task specifics:**
- **Carry-and-walk:** Pick up an object, walk ≥2 m to a goal location, place it down
- **Crouch-and-reach:** Lower CoM below 0.8 m to retrieve an object under a low shelf (clearance ≤60 cm)
- **Obstacle navigation:** At least one furniture obstacle between pick and goal; robot must navigate around it
- Navigation obstacle present between pick and goal locations

**Key challenges:**
- Locomotion perturbations destabilize grasps; the policy must damp arm motion reactively
- Crouching reconfigures the center of mass, requiring whole-body balance adaptation
- Single-policy coverage of loco-manipulation is significantly harder than independent policies

### 4.4 L4 — Semantic Long-Horizon Reasoning

**Goal:** Enable the robot to execute natural language household instructions by combining an LLM high-level planner with lower-level RL sub-policies.

**Architecture:**
```
Natural Language Instruction
        │
        ▼ (≤1 Hz)
┌───────────────┐
│  LLM Planner  │  Decomposes instruction into sub-goals
└───────┬───────┘  Schema: {action, object, target_position}
        │
        ▼
┌───────────────┐
│ Sub-goal Exec │  Routes to L1/L2/L3 policy based on action type
└───────┬───────┘
        │
        ▼
  Environment Step (50 Hz)
```

**Example instruction:** *"Go to the kitchen, fill a glass of water, and bring it to the living room table."*

Sub-goals:
1. Navigate to kitchen (`action: navigate, target: kitchen_location`)
2. Grasp glass (`action: grasp, object: glass`)
3. Interact with tap (`action: manipulate, object: tap`)
4. Navigate to living room (`action: navigate, target: living_room_table`)
5. Place glass (`action: place, object: glass, target: table`)

**Key challenges:**
- LLM must produce schema-valid structured output reliably
- Sub-goal time budgets must be tuned per action type
- Recovery behavior when a sub-goal fails (e.g., grasp missed)

---

## 5. Reward Function Design

The reward is a weighted sum of independent terms, each registered with Isaac Lab's `RewardManager`. Weights are configured via a `RewardsCfg` dataclass — no reward logic changes are needed to tune behavior.

$$R_{total} = w_1 R_{vel} + w_2 R_{height} + w_3 R_{ori} + w_4 R_{task} + w_5 R_{\tau} + w_6 R_{jerk} + w_7 R_{limit} + w_8 R_{bio}$$

### 5.1 Stability Terms ($R_{base}$)

| Term | Formula | Purpose |
|---|---|---|
| Velocity tracking | $R_{vel} = \exp\!\left(-\frac{\|\mathbf{v}_{cmd} - \mathbf{v}_{act}\|^2}{\sigma^2}\right)$ | Follow commanded velocity |
| CoM height | $R_{height} = -\max(0,\, h_{nom} - h_{CoM})^2$ | Prevent falling / excessive crouching |
| Orientation | $R_{ori} = \exp(-\|\text{quat\_error}\|^2)$ | Maintain upright torso, stable head camera |

### 5.2 Task Terms ($R_{task}$)

| Term | Formula | Purpose |
|---|---|---|
| Dense guidance | $R_{dense} = -\|\mathbf{p}_{EE} - \mathbf{p}_{obj}\|$ | Reward hand approaching target object |
| Sparse success | $R_{sparse} = +S$ (large constant) | Reward task completion event |
| Grasp quality | $R_{grasp} = f(\text{contact\_points})$ | Reward multi-finger contact distribution |

### 5.3 Physics Constraint Terms ($R_{physics}$)

These terms are the primary mechanism for narrowing the **sim-to-real gap** by penalizing behaviors that look physically plausible in simulation but fail on real hardware:

| Term | Formula | Purpose |
|---|---|---|
| Torque penalty | $R_{\tau} = -\sum_i \|\tau_i\|^2$ | Reduce motor stress; encourage energy efficiency |
| Action smoothness | $R_{jerk} = -\|\mathbf{a}_t - \mathbf{a}_{t-1}\|^2$ | Prevent high-frequency joint oscillations |
| Joint limits | $R_{limit} = -\sum_i \exp(\beta \cdot d_{limit,i}^{-1})$ | Hard avoidance of mechanical joint stops |

### 5.4 Biomimetic / Social Terms ($R_{bio}$)

| Term | Formula | Purpose |
|---|---|---|
| Motion imitation | $R_{imit} = \exp(-\|\mathbf{q} - \mathbf{q}_{ref}\|^2)$ | Match human motion capture reference poses |
| Social space | $R_{social} = -\mathbb{1}[d_{NPC} < 0.5\text{m}]$ | Maintain safe distance from human NPCs |

---

## 6. Technical Architecture

### 6.1 Software Stack

```
┌──────────────────────────────────────────────────────────┐
│                     G1-HomeSim                           │
│  ┌─────────────┐  ┌────────────┐  ┌────────────────────┐│
│  │  Task Envs  │  │  Reward    │  │  Scene Generator   ││
│  │  L1 / L2 /  │  │  Manager   │  │  PCG + PartNet-   ││
│  │  L3 / L4    │  │  (modular) │  │  Mobility USD     ││
│  └──────┬──────┘  └─────┬──────┘  └─────────┬──────────┘│
│         └───────────────┴──────────────────┘            │
│                         │                               │
│            ┌────────────▼──────────────┐                │
│            │   ManagerBasedRLEnv       │                │
│            │   (Isaac Lab core)        │                │
│            └────────────┬─────────────┘                │
│                         │                               │
│            ┌────────────▼─────────────┐                │
│            │   Isaac Sim 4.0+         │                │
│            │   PhysX 5, USD, RTX      │                │
│            └──────────────────────────┘                │
└──────────────────────────────────────────────────────────┘
           │                          │
    ┌──────▼──────┐           ┌───────▼──────┐
    │  rsl_rl PPO │           │ Data Exporter│
    │  Training   │           │ HDF5 → VLA   │
    └─────────────┘           └──────────────┘
```

### 6.2 Environment Design Pattern

All task environments extend Isaac Lab's `ManagerBasedRLEnv` with dedicated manager classes:

| Manager | Responsibility |
|---|---|
| `ObservationManager` | Assembles per-step observation tensor from sensors |
| `ActionManager` | Translates policy output to joint targets |
| `RewardManager` | Computes weighted sum of registered reward terms |
| `TerminationManager` | Evaluates episode termination conditions |
| `CurriculumManager` | Schedules task difficulty over training |
| `EventManager` | Handles resets, randomization, and domain events |

### 6.3 Training Infrastructure

| Component | Technology |
|---|---|
| RL Algorithm | PPO via `rsl_rl` |
| Parallelism | 4096 envs on A100 (target) |
| Policy network | MLP (512-256-128) + optional transformer encoder for L4 |
| Value network | Shared trunk + separate value head |
| Observation normalization | Running mean/variance (online) |
| Checkpointing | Every 100 iterations; full resume support |
| Video logging | Every 500 iterations; MP4 saved to output dir |
| Metrics | Tensorboard: reward, episode length, policy loss, value loss, entropy |

### 6.4 Data Export Pipeline

Collected state-action pairs are exported to HDF5 for downstream use:

```
Episode rollout
     │
     ▼ (post-step callback)
Per-step buffer: [obs, action, reward, done, timestamp]
     │
     ▼ (on episode termination)
HDF5 group: episodes/<id>/
    ├── observations   [T × obs_dim]
    ├── actions        [T × act_dim]
    ├── rewards        [T]
    ├── dones          [T]
    └── timestamps     [T]
     │
     ▼ (conversion script)
LeRobot / DROID dataset format (for VLA fine-tuning)
```

---

## 7. Evaluation Metrics

### 7.1 Per-Task Metrics

| Metric | Definition | Target |
|---|---|---|
| **Success Rate (SR)** | % of episodes where task objective is fully achieved (over 100 eval rollouts) | L1: ≥90%, L2: ≥70%, L3: ≥60% |
| **Mean Time to Failure (MTTF)** | Average episode duration before first fall (L1) | ≥60 s on all terrain types |
| **Cost of Transport (CoT)** | $CoT = \frac{\sum \|\tau\| \cdot \|\dot{q}\|}{m \cdot g \cdot d}$ — mechanical energy per unit distance | Minimize; benchmark against human walking baseline |
| **Grasp Quality Score** | Mean contact point count per successful grasp | ≥3 contact points |

### 7.2 Sim-to-Real Transfer Metrics

| Metric | Definition |
|---|---|
| **Zero-Shot Transfer SR** | Task SR on physical G1 robot without any real-world fine-tuning |
| **Policy Degradation Ratio** | $PDR = SR_{sim} / SR_{real}$ — measures the sim-to-real gap |
| **Failure Mode Distribution** | Categorized failure types (balance loss, grasp failure, navigation collision) in real deployment |

---

## 8. Implementation Roadmap

### M1 — Asset & Joint Drive Validation (Weeks 1–2)

**Objective:** Establish a validated G1 digital twin in Isaac Lab before any policy training.

- Convert G1 URDF to USD; validate joint count (23–43 DoF), collision meshes, and inertia tensors
- Configure `DCMotorCfg` per joint with calibrated $k_p$, $k_d$, friction, and control delay
- Write joint drive test: step command → verify ±5% tracking tolerance
- Validate all sensors: IMU output at rest, foot force on contact, RGB-D at 640×480
- Create `G1RobotCfg` shared dataclass for all downstream task environments

**Acceptance criteria:** G1 stands stably in simulation; all sensor outputs match expected ranges; joint position control achieves ≤5% steady-state error.

---

### M2 — L1 Locomotion Training (Weeks 3–4)

**Objective:** Train a stable locomotion policy that generalizes across household terrain types.

- Implement `LocomotionEnvCfg` with all managers (observation, action, reward, termination, randomization)
- Create terrain meshes: flat, carpet, hardwood, step threshold, ramp, material transition
- Integrate `TerrainImporter` with per-env random terrain sampling
- Implement all stability reward terms (velocity tracking, height, orientation, torque, jerk, joint limits)
- Launch PPO training; monitor Tensorboard; tune reward weights based on video inspection

**Acceptance criteria:** Robot walks forward at 0.5 m/s on all terrain types without falling for ≥60 seconds. MTTF ≥60 s. CoT competitive with reference.

---

### M3 — Manipulation & Whole-Body Training (Weeks 5–8)

**Objective:** Add grasping capability and train whole-body coordination.

- Pre-process PartNet-Mobility assets (door, drawer, cup, box) into validated USD
- Implement `ManipulationEnvCfg` with dense + sparse + grasp quality rewards
- Implement `WholeBodyEnvCfg` combining locomotion + manipulation with carry/crouch tasks
- Add motion imitation reward using human mocap reference frames
- Add social space penalty for NPC proximity

**Acceptance criteria:** L2 grasp SR ≥50% on cup task. L3 carry-and-walk SR ≥40%.

---

### M4 — LLM Integration & Long-Horizon Tasks (Week 9+)

**Objective:** Enable semantic task execution via LLM task planner.

- Define structured sub-goal schema; implement object semantic registry
- Integrate LLM planner at ≤1 Hz with schema validation and error handling
- Implement `ReasoningEnvCfg` composing L1–L3 sub-policies
- End-to-end test on sample household instructions

**Acceptance criteria:** ≥60% success rate on a set of 10 canonical household instructions in simulation.

---

## 9. Key Design Principles

1. **Sim-to-real first:** Physics constraint reward terms ($R_{physics}$) are non-negotiable — they are the primary mechanism for producing transferable policies. Do not remove or zero-weight them during training.

2. **Modular reward, not monolithic:** Every reward term is independently tunable. Run regular ablations to verify each term is contributing positively.

3. **Video review as a first-class tool:** Record and watch policy videos every 500 iterations. Non-natural joint motions (vibration, unnatural stiffness) are the earliest signal of reward misconfiguration — catch them before they compound.

4. **Independent milestone validation:** Each milestone (M1–M4) has hard acceptance criteria. Do not proceed to the next milestone until criteria are met. A shaky M1 asset will corrupt every downstream policy.

5. **Data export parity:** Ensure the HDF5 export pipeline runs during all training runs from M2 onward. The data collected is a primary deliverable alongside the policy weights.

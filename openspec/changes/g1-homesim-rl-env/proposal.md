## Why

Hardware bottlenecks for humanoid robotics have been largely solved (Unitree G1), but large-scale high-quality training data for general-purpose embodied AI remains the limiting factor. A high-fidelity simulation environment with procedurally generated home scenes enables millions of interaction samples required to train a general policy — something physical labs cannot provide.

## What Changes

- **NEW**: Isaac Lab RL environment scaffold for Unitree G1 (USD asset import, joint actuation, domain randomization)
- **NEW**: L1 locomotion task — stable gait on randomized indoor terrain (rugs, slopes, tile/wood transitions)
- **NEW**: L2 manipulation task — vision-guided grasping and articulated object interaction (doors, drawers)
- **NEW**: L3 whole-body task — loco-manipulation coordination (carry + walk, crouch + reach)
- **NEW**: L4 long-horizon reasoning task — LLM-commanded household chores with semantic object understanding
- **NEW**: Multi-component reward system (stability + task + physics constraints + biomimetic)
- **NEW**: Procedural scene generation (PCG) for diverse indoor layouts
- **NEW**: Data export pipeline for state-action pairs (offline RL / VLA fine-tuning)

## Capabilities

### New Capabilities

- `g1-robot-asset`: USD digital twin of Unitree G1 with full DoF modeling, actuator simulation, and sensor configuration (IMU, force sensors, RGB-D camera)
- `locomotion-task`: L1 robust gait training environment with terrain randomization and stability reward
- `manipulation-task`: L2 vision-guided manipulation with PartNet-Mobility interactive objects and grasp quality rewards
- `whole-body-task`: L3 loco-manipulation coordination tasks combining locomotion and manipulation simultaneously
- `reasoning-task`: L4 long-horizon semantic task execution with LLM interface
- `reward-system`: Modular multi-component reward function (base stability, task success, physics constraints, biomimetic)
- `scene-generator`: Procedural indoor scene generation with domain randomization (materials, object properties, layout)
- `training-pipeline`: PPO training via `rsl_rl`, parallel env rollouts, checkpoint management, and video recording
- `data-exporter`: Timestamped state-action pair export for offline RL and VLA model fine-tuning

### Modified Capabilities

<!-- No existing capabilities — this is a greenfield project -->

## Impact

- **Platform**: NVIDIA Isaac Lab (Isaac Sim 4.0+); requires NVIDIA GPU with Isaac Sim license
- **Dependencies**: `rsl_rl`, `torch`, Isaac Lab Python API, PartNet-Mobility asset dataset
- **Robot model**: G1 URDF → USD conversion pipeline required at project init
- **Training infra**: Multi-GPU parallel rollouts; checkpoint storage scales with policy iterations
- **Downstream**: Exported data feeds VLA training pipelines; zero-shot transfer to physical G1 robot

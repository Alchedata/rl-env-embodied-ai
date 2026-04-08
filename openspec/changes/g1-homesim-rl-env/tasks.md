## 1. M1 — G1 Asset & Joint Drive Validation

- [ ] 1.1 Convert G1 official URDF to USD format using Isaac Lab's urdf_converter tool
- [ ] 1.2 Simplify finger joint collision meshes in USD to reduce sim overhead
- [ ] 1.3 Configure `ArticulationCfg` with `DCMotorCfg` per-joint (kp, kd, friction, delay) from G1 motor datasheet
- [ ] 1.4 Write joint drive test script: command step positions to each joint and verify tracking within 5% tolerance
- [ ] 1.5 Validate IMU sensor output (linear accel ~9.81 m/s² vertical when stationary)
- [ ] 1.6 Validate foot force sensor output (non-zero normal force when standing)
- [ ] 1.7 Configure RGB-D camera sensor at 640×480 and verify image/depth output at each sim step
- [ ] 1.8 Enable NVIDIA Replicator semantic labeling and verify per-pixel class ID output
- [x] 1.9 Create `G1RobotCfg` dataclass as shared asset config for all task environments

## 2. M2 — L1 Locomotion Task

- [x] 2.1 Create `LocomotionEnvCfg` extending `ManagerBasedRLEnvCfg` with observation, action, reward, and termination managers
- [x] 2.2 Implement velocity tracking observation: commanded velocity + actual base velocity + IMU data
- [x] 2.3 Implement action space: joint position targets for all leg joints
- [x] 2.4 Implement `RewardsCfg` with velocity tracking, CoM height, orientation, torque penalty, jerk, and joint limit terms
- [x] 2.5 Implement fall termination condition (CoM height < 0.4 m) and time-limit termination
- [ ] 2.6 Create terrain meshes: flat tile, carpet, hardwood, 5 cm step threshold, 10° ramp
- [ ] 2.7 Integrate `TerrainImporter` with per-environment random terrain type sampling at reset
- [x] 2.8 Implement domain randomization: floor friction [0.3, 1.5], restitution, initial joint pose ±0.1 rad, initial base velocity noise
- [ ] 2.9 Integrate `rsl_rl` PPO runner with `RslRlOnPolicyCfg` and launch training script
- [x] 2.10 Configure Tensorboard logging for reward, episode length, policy loss, value loss, entropy
- [ ] 2.11 Configure checkpoint saving every 100 iterations and video logging every 500 iterations
- [ ] 2.12 Validate stable forward walking at 0.5 m/s on all terrain types (visual inspection of recorded videos)

## 3. Reward System

- [x] 3.1 Implement `velocity_tracking_reward` term function with exponential decay formula
- [x] 3.2 Implement `com_height_penalty` term function
- [x] 3.3 Implement `orientation_reward` term function using quaternion error
- [x] 3.4 Implement `torque_penalty` term function as negative sum of squared torques
- [x] 3.5 Implement `action_smoothness_penalty` (jerk) term function
- [x] 3.6 Implement `joint_limit_penalty` term function with exponential near-limit penalty
- [x] 3.7 Implement `motion_imitation_reward` term function using mocap reference frames (deferred to M3)
- [x] 3.8 Implement `social_space_penalty` term function for NPC proximity (deferred to M3)
- [x] 3.9 Register all reward terms with `RewardManager` and verify zero-weight disabling works

## 4. Scene Generator

- [ ] 4.1 Pre-process and validate PartNet-Mobility door and drawer assets into USD with articulation joints
- [x] 4.2 Create curated USD asset registry (JSON index of asset IDs, types, joint limits)
- [x] 4.3 Implement `SceneGenerator` class that places furniture at non-overlapping positions within room bounds
- [x] 4.4 Implement room type templates (living room, bedroom, kitchen) as asset placement configs
- [x] 4.5 Implement per-episode material randomization (floor friction, object mass ±20%, surface friction ±30%)
- [x] 4.6 Write test to verify no furniture overlap after generation (collision AABB check)

## 5. M3 — L2 Manipulation Task

- [x] 5.1 Create `ManipulationEnvCfg` with RGB-D camera observation, end-effector action space, and grasp reward terms
- [x] 5.2 Implement dense end-effector distance reward
- [x] 5.3 Implement sparse grasp success reward (multi-point contact + lift ≥5 cm)
- [x] 5.4 Implement multi-point grasp quality reward (≥3 finger contact points)
- [x] 5.5 Implement object randomization: type, mass, friction, table position at reset
- [x] 5.6 Implement door-open task: sparse reward on rotation ≥60°
- [x] 5.7 Implement drawer-pull task: sparse reward on translation ≥15 cm
- [ ] 5.8 Validate grasp success rate ≥50% on cup task after PPO training

## 6. M3 — L3 Whole-Body Task

- [x] 6.1 Create `WholeBodyEnvCfg` combining locomotion and manipulation observations and actions
- [x] 6.2 Implement carry-and-walk task: pick object, walk ≥2 m to goal marker
- [x] 6.3 Implement drop penalty on loss of object contact
- [x] 6.4 Implement crouch-and-reach task: CoM < 0.8 m, reach object under shelf clearance ≤0.6 m
- [x] 6.5 Implement whole-body coordination reward (joint locomotion stability + object maintenance)
- [ ] 6.6 Add navigation obstacle between pick and goal positions; verify robot routes around it
- [x] 6.7 Add motion imitation reward using human mocap reference for carry posture
- [x] 6.8 Add social space penalty for NPC proximity in L3 scenes with NPC NPCs

## 7. Data Exporter

- [x] 7.1 Implement post-step callback that appends (obs, action, reward, done, timestamp) to per-episode buffer
- [x] 7.2 Implement episode flush on termination: write HDF5 group with required datasets
- [x] 7.3 Add HDF5 root metadata attributes (task name, episode count, timestep, robot config, export timestamp)
- [x] 7.4 Verify exporter can be disabled with zero performance overhead
- [x] 7.5 Write LeRobot format conversion script and validate output loads without errors

## 8. Training Pipeline

- [x] 8.1 Write unified training launcher script accepting task name, seed, resume checkpoint path
- [x] 8.2 Implement seed initialization for PyTorch, NumPy, and Isaac Sim physics
- [x] 8.3 Verify checkpoint resume restores policy + optimizer state correctly
- [x] 8.4 Write end-to-end smoke test: launch training for 5 iterations, verify checkpoint saved, resume, run 5 more

## 9. M4 — L4 Reasoning Task

- [x] 9.1 Define structured sub-goal schema (action: str, object: str, position: Optional[Vec3])
- [x] 9.2 Implement semantic object registry: map semantic names to USD instance IDs and world poses
- [x] 9.3 Implement LLM planner interface at ≤1 Hz planning frequency with schema validation
- [x] 9.4 Create `ReasoningEnvCfg` composing L1–L3 sub-policies and LLM planner
- [x] 9.5 Implement sub-goal timeout failure and long-horizon success logging
- [ ] 9.6 Test end-to-end with sample instruction "go to the kitchen and pour a glass of water"

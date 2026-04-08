## ADDED Requirements

### Requirement: PPO training via rsl_rl
The system SHALL support PPO training using the `rsl_rl` library integrated with Isaac Lab's `RslRlOnPolicyRunner`. Training SHALL run on GPU with parallel environment rollouts.

#### Scenario: Training launch
- **WHEN** the training script is invoked with a task name and seed
- **THEN** `rsl_rl` initializes, connects to the Isaac Lab environment, and begins collecting rollouts within 60 seconds

#### Scenario: GPU utilization
- **WHEN** N parallel environments are running
- **THEN** rollout collection and policy updates execute on GPU without CPU bottleneck (CPU utilization < 50% during steady-state training)

---

### Requirement: Checkpoint management
The system SHALL save policy checkpoints at a configurable interval (default: every 100 training iterations) and on training completion. Checkpoints SHALL include policy weights, optimizer state, and training metadata.

#### Scenario: Checkpoint save
- **WHEN** the training reaches a checkpoint interval
- **THEN** a checkpoint file is written to the configured output directory with a timestamp and iteration number

#### Scenario: Checkpoint resume
- **WHEN** training is launched with a `--resume` flag pointing to a checkpoint file
- **THEN** training resumes from the saved iteration with the same policy and optimizer state

---

### Requirement: Video logging
The system SHALL record policy rollout videos at configurable intervals (default: every 500 iterations) by rendering a subset of environments and saving MP4 files to the output directory.

#### Scenario: Video capture
- **WHEN** a video logging interval is reached
- **THEN** at least one environment renders and saves a video clip of ≥5 seconds duration

---

### Requirement: Tensorboard training metrics
The system SHALL log per-iteration training metrics (mean episode reward, mean episode length, policy loss, value loss, entropy) to Tensorboard.

#### Scenario: Metric availability
- **WHEN** training has run for ≥10 iterations
- **THEN** all required metrics are visible in the Tensorboard dashboard without errors

---

### Requirement: Reproducible training via seed
The system SHALL accept a random seed parameter that initializes all random number generators (PyTorch, NumPy, Isaac Sim physics seed) to produce reproducible training runs.

#### Scenario: Seed reproducibility
- **WHEN** two training runs are launched with the same seed and configuration
- **THEN** the first 10 iterations produce identical reward curves

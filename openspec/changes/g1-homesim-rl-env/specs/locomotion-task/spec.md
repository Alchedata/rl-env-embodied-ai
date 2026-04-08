## ADDED Requirements

### Requirement: Velocity-command following on flat ground
The system SHALL provide an L1 locomotion task environment where the robot receives a target linear and angular velocity command and is rewarded for tracking it on flat ground.

#### Scenario: Forward walking command
- **WHEN** the task issues a forward velocity command of 0.5 m/s
- **THEN** the robot achieves sustained forward locomotion within 10 seconds of episode start without falling

#### Scenario: Turning command
- **WHEN** the task issues a non-zero yaw rate command
- **THEN** the robot changes heading in the commanded direction without losing balance

---

### Requirement: Locomotion on randomized indoor terrain
The system SHALL include terrain variants representing household surfaces: flat tile, carpet (high friction, moderate damping), hardwood (low friction), raised thresholds (≤5 cm steps), and ramps (≤10° slope). The terrain type SHALL be randomized at episode reset.

#### Scenario: Stable crossing of carpet-to-tile transition
- **WHEN** the robot walks from a carpet region into a tile region
- **THEN** it maintains balance (CoM height stays within ±10% of nominal) throughout the transition

#### Scenario: Ramp traversal
- **WHEN** the robot encounters a 10° ramp
- **THEN** it ascends or descends without falling within a 15-second episode

---

### Requirement: Fall detection and episode termination
The task SHALL terminate an episode when the robot's torso height drops below a threshold indicating a fall, or when the episode time limit is exceeded.

#### Scenario: Fall termination
- **WHEN** the robot's CoM height drops below 0.4 m
- **THEN** the episode terminates immediately with a terminal penalty applied

#### Scenario: Time-limit termination
- **WHEN** the episode step count reaches the configured maximum
- **THEN** the episode terminates without penalty

---

### Requirement: Domain randomization at reset
The system SHALL randomize terrain friction coefficients, restitution coefficients, robot initial joint positions (within ±0.1 rad of neutral), and initial base velocity (zero-mean Gaussian) at each episode reset.

#### Scenario: Friction randomization range
- **WHEN** a new episode begins
- **THEN** the floor friction coefficient is sampled uniformly from [0.3, 1.2] for tile and [0.6, 1.5] for carpet

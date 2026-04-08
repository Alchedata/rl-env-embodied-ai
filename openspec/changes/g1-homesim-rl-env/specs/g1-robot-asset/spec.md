## ADDED Requirements

### Requirement: G1 USD asset conversion
The system SHALL provide a validated USD representation of the Unitree G1 robot converted from the official URDF, with simplified collision meshes on finger joints to maintain simulation performance.

#### Scenario: Asset loads without errors
- **WHEN** the G1 USD is loaded into Isaac Sim 4.0+
- **THEN** all joints, collision bodies, and visual meshes load without errors or missing references

#### Scenario: Joint count matches specification
- **WHEN** the G1 asset is instantiated in the simulator
- **THEN** the articulation reports 23–43 active DoFs depending on the dexterous hand configuration selected

---

### Requirement: Actuator model configuration
The system SHALL model each G1 joint using `DCMotorCfg` with per-joint stiffness ($k_p$), damping ($k_d$), friction, and control delay parameters that replicate physical G1 motor characteristics.

#### Scenario: Position control tracking
- **WHEN** a step position command is sent to a hip joint
- **THEN** the simulated joint reaches the target within the expected time constant defined by the motor model (±5% tolerance)

#### Scenario: Control delay is applied
- **WHEN** a control command is issued at timestep $t$
- **THEN** the actuator applies the command no earlier than $t + \Delta_{delay}$ where $\Delta_{delay}$ matches the configured latency

---

### Requirement: Proprioceptive sensor simulation
The system SHALL simulate the following onboard sensors: 6-axis IMU (linear acceleration + angular velocity), foot-end force sensors (one per foot), and joint encoders for all active DoFs.

#### Scenario: IMU output during standing
- **WHEN** the robot stands stationary on flat ground
- **THEN** the IMU linear acceleration reads approximately $(0, 0, 9.81)$ m/s² and angular velocity reads near zero

#### Scenario: Foot force sensor on contact
- **WHEN** a foot is in contact with the ground
- **THEN** the foot force sensor reports a non-zero normal force consistent with the robot's weight distribution

---

### Requirement: Exteroceptive sensor simulation
The system SHALL simulate a head-mounted RGB-D camera producing color images, depth maps, and 3D point clouds. NVIDIA Replicator SHALL be used to generate semantic segmentation labels on demand.

#### Scenario: RGB-D output dimensions
- **WHEN** the camera sensor is polled at each simulation step
- **THEN** it returns an RGB image and depth map at the configured resolution (default 640×480)

#### Scenario: Semantic label generation
- **WHEN** Replicator semantic labeling is enabled
- **THEN** each pixel in the RGB image is annotated with a semantic class ID corresponding to the object visible at that pixel

## ADDED Requirements

### Requirement: Modular reward term registration
The system SHALL implement each reward component as a standalone function registered with Isaac Lab's `RewardManager`. Weights SHALL be configurable via a `RewardsCfg` dataclass without modifying reward logic.

#### Scenario: Weight override at runtime
- **WHEN** a `RewardsCfg` with a modified term weight is passed to the environment
- **THEN** the corresponding reward term is scaled by the new weight without any other behavioral change

#### Scenario: Zero-weight term disabling
- **WHEN** a reward term weight is set to 0.0 in `RewardsCfg`
- **THEN** that term contributes 0 to the total reward and incurs no compute cost

---

### Requirement: Velocity tracking reward ($R_{vel}$)
The system SHALL compute a velocity tracking reward as the negative exponential of the squared difference between commanded and actual base velocity: $R_{vel} = \exp(-\|\mathbf{v}_{cmd} - \mathbf{v}_{actual}\|^2 / \sigma^2)$.

#### Scenario: Perfect tracking
- **WHEN** the actual base velocity equals the command velocity
- **THEN** $R_{vel} = 1.0$

#### Scenario: Large velocity error
- **WHEN** the actual base velocity differs from the command by more than $2\sigma$
- **THEN** $R_{vel} < 0.02$

---

### Requirement: CoM height stability reward
The system SHALL penalize deviation of the robot's center-of-mass height from its nominal standing height to prevent falling or excessive crouching (except in tasks that require crouching).

#### Scenario: Nominal height
- **WHEN** the robot stands at nominal CoM height
- **THEN** the height penalty is 0

#### Scenario: Fall trajectory
- **WHEN** the CoM height deviates more than 20% below nominal
- **THEN** the height penalty is strongly negative

---

### Requirement: Orientation smoothness reward
The system SHALL reward stable head/torso orientation using $R_{ori} = \exp(-\|\text{quat\_error}\|^2)$ where quat_error is the quaternion distance from the upright reference orientation.

#### Scenario: Upright pose
- **WHEN** the robot torso is aligned with the global vertical axis
- **THEN** $R_{ori} = 1.0$

---

### Requirement: Torque penalty ($R_{\tau}$)
The system SHALL penalize high joint torques via $R_{\tau} = -\sum_i \|\tau_i\|^2$ to encourage energy-efficient motions and protect simulated motor models.

#### Scenario: Zero torque
- **WHEN** all joint torques are zero
- **THEN** $R_{\tau} = 0$

#### Scenario: High torque
- **WHEN** any joint torque exceeds 50% of its maximum
- **THEN** $R_{\tau}$ is strongly negative

---

### Requirement: Action smoothness penalty (Jerk)
The system SHALL penalize large changes in control output between consecutive timesteps: $R_{jerk} = -\|\mathbf{a}_t - \mathbf{a}_{t-1}\|^2$.

#### Scenario: Smooth action sequence
- **WHEN** consecutive actions differ by less than 0.01 rad
- **THEN** the jerk penalty is near zero

---

### Requirement: Joint limit penalty
The system SHALL apply an exponentially increasing penalty when any joint approaches within 5% of its mechanical limit.

#### Scenario: Joint near limit
- **WHEN** a joint angle is within 5% of its maximum range
- **THEN** the joint limit penalty is large and negative

#### Scenario: Joint in safe range
- **WHEN** all joints are within their safe operating range
- **THEN** the joint limit penalty is 0

---

### Requirement: Biomimetic motion imitation reward
The system SHALL compute a motion similarity reward between the robot's current joint pose and a reference human motion capture frame, enabling training of human-like locomotion.

#### Scenario: Pose matches reference
- **WHEN** the robot's joint angles match a reference motion capture frame within 0.1 rad
- **THEN** the imitation reward is near its maximum value

---

### Requirement: Social space penalty
The system SHALL apply a negative reward when the robot's base comes within 0.5 m of a human NPC in environments where NPCs are present.

#### Scenario: Proximity violation
- **WHEN** the robot enters within 0.5 m of a human NPC
- **THEN** the social space penalty is applied

#### Scenario: Safe distance
- **WHEN** the robot maintains distance > 0.5 m from all NPCs
- **THEN** the social space penalty is 0

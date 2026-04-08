## ADDED Requirements

### Requirement: Carry-and-walk task
The system SHALL provide an L3 whole-body task where the robot picks up an object and walks to a designated goal location (≥2 m away) while keeping the object in hand throughout locomotion.

#### Scenario: Successful delivery
- **WHEN** the robot carries the held object to within 0.3 m of the goal marker without dropping it
- **THEN** the task records a delivery success and awards the sparse success reward

#### Scenario: Drop penalty
- **WHEN** the robot loses contact with the carried object before reaching the goal
- **THEN** a drop penalty is applied and the episode terminates or the object reward resets

---

### Requirement: Crouch-and-reach task
The system SHALL include a whole-body task requiring the robot to lower its CoM (crouch) to reach an object placed below a low shelf (clearance ≤0.6 m) and retrieve it.

#### Scenario: CoM height during crouch
- **WHEN** the robot is executing the crouch-and-reach task
- **THEN** the CoM height drops below 0.8 m (nominal standing ≈ 0.9 m) while maintaining balance (no fall termination)

#### Scenario: Object retrieval under shelf
- **WHEN** the robot successfully grasps the object from the low position
- **THEN** the task records a retrieval success

---

### Requirement: Whole-body coordination reward
The task SHALL provide a reward that jointly considers locomotion stability and manipulation progress, penalizing policies that achieve one at the expense of the other.

#### Scenario: Penalty for dropping object while walking
- **WHEN** the robot's locomotion motion causes it to drop the carried object
- **THEN** the whole-body coordination reward decreases relative to a trial where the object is maintained

#### Scenario: Reward for simultaneous locomotion and object maintenance
- **WHEN** the robot walks steadily while maintaining the object within the hand's grasp
- **THEN** the coordination reward is higher than for stationary holding of the same object

---

### Requirement: Scene layout with navigation requirement
The L3 environment SHALL include at least one navigation obstacle (furniture) between the pick location and the goal location, requiring the robot to plan a path around it.

#### Scenario: Obstacle avoidance
- **WHEN** a furniture obstacle blocks the direct path from pick to goal
- **THEN** the robot must navigate around the obstacle without collision to complete the task

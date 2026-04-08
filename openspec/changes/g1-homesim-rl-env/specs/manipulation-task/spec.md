## ADDED Requirements

### Requirement: Object grasping with visual guidance
The system SHALL provide an L2 manipulation task where the robot uses RGB-D camera observations to locate and grasp a target object (cup, bottle, or box) placed at a randomized position on a table within reach.

#### Scenario: Successful grasp detection
- **WHEN** the robot's end-effector fingers make stable multi-point contact with the target object and lift it ≥5 cm above the table
- **THEN** the task records a grasp success and awards the sparse success reward

#### Scenario: Failed grasp without contact
- **WHEN** an episode ends without the end-effector contacting the target object
- **THEN** no success reward is given and the dense distance reward reflects the remaining gap

---

### Requirement: Articulated object interaction
The system SHALL include interaction tasks with PartNet-Mobility articulated objects: opening a door (rotation ≥60°) and pulling a drawer (translation ≥15 cm). Objects SHALL be loaded from a curated USD-converted PartNet asset registry.

#### Scenario: Door open success
- **WHEN** the robot applies force to a door handle and the door rotates ≥60° from closed
- **THEN** the task records a door-open success and awards the sparse success reward

#### Scenario: Drawer pull success
- **WHEN** the robot grasps a drawer handle and pulls it ≥15 cm from the closed position
- **THEN** the task records a drawer-pull success and awards the sparse success reward

---

### Requirement: Dense end-effector guidance reward
The task SHALL provide a dense shaping reward equal to the negative Euclidean distance between the active end-effector and the target object's center of mass, updated every simulation step.

#### Scenario: Reward increases as hand approaches object
- **WHEN** the robot's hand moves closer to the target object
- **THEN** the dense reward value increases monotonically

---

### Requirement: Multi-point grasp quality reward
The task SHALL reward grasps where contact is distributed across multiple finger segments (≥3 contact points) more than single-finger or palm-only contact.

#### Scenario: Multi-finger grasp rewarded higher
- **WHEN** grasp contact is distributed across 3+ finger segments
- **THEN** the grasp quality reward is higher than for a 1-finger contact with the same object position

---

### Requirement: Object and placement randomization
The system SHALL randomize the target object's type, mass (±20% of nominal), surface friction, and table position at each episode reset.

#### Scenario: Object position sampling
- **WHEN** a new episode begins
- **THEN** the target object is placed at a uniformly sampled position within the robot's reachable workspace on the table

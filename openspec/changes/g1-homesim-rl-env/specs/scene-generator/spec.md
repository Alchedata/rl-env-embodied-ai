## ADDED Requirements

### Requirement: Procedural indoor layout generation
The system SHALL procedurally generate household room layouts (living room, bedroom, kitchen) by placing furniture from a curated USD asset library at valid, non-overlapping positions within a rectangular room boundary.

#### Scenario: No furniture overlap at generation
- **WHEN** a new scene is generated
- **THEN** no two furniture collision bodies overlap with each other or the room walls

#### Scenario: Room type selection
- **WHEN** the scene generator is configured with a room type (e.g., "kitchen")
- **THEN** the generated layout includes furniture appropriate for that room type

---

### Requirement: PartNet-Mobility articulated furniture support
The system SHALL load interactive furniture (doors, drawers, cabinets) from a pre-validated USD-converted PartNet-Mobility asset registry. Each articulated asset SHALL have functional joint limits and drive parameters configured.

#### Scenario: Door articulation
- **WHEN** a door asset is loaded
- **THEN** its hinge joint has configured limits (0°–120°) and a drive stiffness/damping that allows the robot to push it open

#### Scenario: Drawer articulation
- **WHEN** a drawer asset is loaded
- **THEN** its prismatic joint has a configured travel limit (0–0.3 m) matching the physical asset geometry

---

### Requirement: Material domain randomization
The system SHALL randomize floor material properties (friction coefficient, restitution) and object surface properties (mass ±20%, friction ±30%) at each episode reset.

#### Scenario: Floor friction sampling
- **WHEN** an episode resets
- **THEN** the floor friction is sampled from the material's configured range without exceeding physically plausible bounds

#### Scenario: Object mass randomization
- **WHEN** an interaction object is reset
- **THEN** its mass is perturbed by ±20% from its nominal value

---

### Requirement: Parallel terrain replication for L1
The system SHALL use Isaac Lab's `TerrainImporter` to replicate terrain meshes across all parallel environments, with each environment receiving an independently sampled terrain type at reset.

#### Scenario: Terrain per-environment isolation
- **WHEN** N parallel environments are instantiated
- **THEN** each environment can have a different terrain type simultaneously without cross-environment physics interference

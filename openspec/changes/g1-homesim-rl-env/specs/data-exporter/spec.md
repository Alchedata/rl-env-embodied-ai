## ADDED Requirements

### Requirement: State-action pair collection
The system SHALL collect timestamped state-action pairs at every simulation step via a post-step callback hook, buffering data in memory per episode until flush.

#### Scenario: Data collection during rollout
- **WHEN** the data exporter is enabled and the environment steps
- **THEN** each step's observation, action, reward, and done flag are appended to the current episode buffer

#### Scenario: No performance impact when disabled
- **WHEN** the data exporter is disabled
- **THEN** no collection overhead is incurred (callback not registered)

---

### Requirement: HDF5 export format
The system SHALL write collected episodes to HDF5 files on episode termination. Each episode SHALL be stored as a group containing datasets: `observations`, `actions`, `rewards`, `dones`, and `timestamps`.

#### Scenario: HDF5 file structure
- **WHEN** an episode completes and is flushed
- **THEN** the HDF5 file contains a group for that episode with the required datasets at the correct shapes

#### Scenario: Sequential write performance
- **WHEN** 1000 parallel environments are exporting simultaneously
- **THEN** HDF5 writes do not block the simulation step loop (writes are async or batched)

---

### Requirement: VLA fine-tuning compatibility
The exported HDF5 format SHALL be compatible with standard VLA fine-tuning pipelines (LeRobot and DROID dataset formats). The system SHALL provide a conversion script to translate HDF5 exports to the LeRobot dataset schema.

#### Scenario: LeRobot conversion
- **WHEN** the conversion script is run on an HDF5 export file
- **THEN** it produces a valid LeRobot-format dataset that loads without errors

---

### Requirement: Export metadata
Each HDF5 file SHALL include metadata attributes recording the task name, episode count, simulation timestep, robot configuration, and data collection timestamp.

#### Scenario: Metadata presence
- **WHEN** an HDF5 export file is opened
- **THEN** the root group attributes contain all required metadata fields with non-empty values

## ADDED Requirements

### Requirement: LLM-commanded long-horizon task execution
The system SHALL provide an L4 reasoning task environment where a natural language instruction (e.g., "go to the kitchen and pour a glass of water") is issued to an LLM planner that decomposes it into a sequence of sub-goals executed by the low-level RL policy.

#### Scenario: Sub-goal sequence execution
- **WHEN** the LLM planner decomposes an instruction into sub-goals (navigate, grasp, pour)
- **THEN** the RL policy executes each sub-goal in order and the task reports step-level completion events

#### Scenario: Task success on full sequence completion
- **WHEN** all sub-goals in the decomposed instruction are completed successfully
- **THEN** the task records a long-horizon success

---

### Requirement: Structured sub-goal interface between LLM and RL policy
The system SHALL define a fixed structured goal format (object ID, action type, target location) that the LLM planner outputs and the RL policy consumes, operating at a planning frequency of ≤1 Hz.

#### Scenario: Goal format validation
- **WHEN** the LLM outputs a sub-goal
- **THEN** it conforms to the defined schema (action: str, object: str, position: Optional[Vec3]) or raises a parse error handled by the planner

#### Scenario: Low-frequency planning
- **WHEN** the simulation runs at 50 Hz
- **THEN** the LLM planner is invoked at most once per second (≤1 Hz)

---

### Requirement: Semantic object understanding
The L4 environment SHALL include semantically labeled objects (e.g., "kettle", "cup", "tap") and the system SHALL provide an object registry mapping semantic names to USD instance IDs for LLM lookup.

#### Scenario: Object lookup by semantic name
- **WHEN** the LLM queries the object registry with the semantic name "cup"
- **THEN** the registry returns the USD instance ID and current world pose of the cup in the scene

---

### Requirement: Task failure on instruction misinterpretation
The system SHALL record a task failure when the LLM planner issues a physically impossible sub-goal or the RL policy fails to complete a sub-goal within its time budget.

#### Scenario: Sub-goal timeout failure
- **WHEN** the RL policy does not complete a sub-goal within the configured time budget
- **THEN** the episode terminates with a sub-goal failure event logged

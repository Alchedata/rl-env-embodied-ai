from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from ...compat import ManagerBasedRLEnvCfg, ObservationTermCfg, TerminationTermCfg


@dataclass
class ReasoningEnvCfg(ManagerBasedRLEnvCfg):
    low_level_policies: Sequence[str] = ("locomotion", "manipulation", "whole_body")
    planner_frequency_hz: float = 1.0
    sub_goal_timeout_s: float = 15.0

    def __post_init__(self) -> None:
        self.observations = [
            ObservationTermCfg(name="instruction", source="task.instruction"),
            ObservationTermCfg(name="semantic_registry", source="scene.semantic_objects"),
            ObservationTermCfg(name="sub_policy_status", source="controllers.low_level_status"),
        ]
        self.terminations = [
            TerminationTermCfg(name="sub_goal_timeout", threshold=self.sub_goal_timeout_s, source="sub_goal_elapsed_time"),
            TerminationTermCfg(name="all_sub_goals_complete", threshold=1.0, source="task.success"),
        ]
        self.metadata = {"planner_frequency_hz": self.planner_frequency_hz, "composed_policies": list(self.low_level_policies)}

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

from .schema import SubGoal


@dataclass
class ReasoningEpisodeTracker:
    timeout_s: float
    event_log: List[Dict[str, object]] = field(default_factory=list)
    completed_sub_goals: int = 0

    def record_completion(self, sub_goal: SubGoal, elapsed_s: float) -> None:
        self.completed_sub_goals += 1
        self.event_log.append({"type": "sub_goal_complete", "sub_goal": sub_goal, "elapsed_s": elapsed_s})

    def record_timeout(self, sub_goal: SubGoal, elapsed_s: float) -> None:
        self.event_log.append({"type": "sub_goal_timeout", "sub_goal": sub_goal, "elapsed_s": elapsed_s})

    def finish_episode(self, total_sub_goals: int) -> Dict[str, object]:
        success = self.completed_sub_goals == total_sub_goals
        summary = {
            "success": success,
            "completed_sub_goals": self.completed_sub_goals,
            "total_sub_goals": total_sub_goals,
            "events": list(self.event_log),
        }
        self.event_log.append({"type": "episode_complete", "success": success})
        return summary

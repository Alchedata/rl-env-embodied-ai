from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Iterable, List

from .schema import SubGoal


PlannerFn = Callable[[str], Iterable[SubGoal]]


@dataclass
class PlannerInterface:
    planner_fn: PlannerFn
    max_frequency_hz: float = 1.0
    _last_plan_time: float | None = field(default=None, init=False)

    def plan(self, instruction: str) -> List[SubGoal]:
        now = time.monotonic()
        minimum_period = 1.0 / self.max_frequency_hz
        if self._last_plan_time is not None and now - self._last_plan_time < minimum_period:
            raise RuntimeError("Planner invoked too frequently")
        plan = list(self.planner_fn(instruction))
        for sub_goal in plan:
            if not isinstance(sub_goal.action, str) or not isinstance(sub_goal.object, str):
                raise ValueError("Invalid sub-goal schema")
        self._last_plan_time = now
        return plan

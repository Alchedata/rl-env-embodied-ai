from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Mapping

from .terms import (
    action_smoothness_penalty,
    com_height_penalty,
    joint_limit_penalty,
    motion_imitation_reward,
    orientation_reward,
    social_space_penalty,
    torque_penalty,
    velocity_tracking_reward,
)


RewardFn = Callable[..., float]


@dataclass(frozen=True)
class RewardsCfg:
    velocity_tracking: float = 1.0
    com_height: float = 0.25
    orientation: float = 0.2
    torque_penalty: float = 0.0005
    jerk_penalty: float = 0.001
    joint_limit_penalty: float = 0.1
    motion_imitation: float = 0.0
    social_space: float = 0.0


class RewardManager:
    def __init__(self) -> None:
        self._terms: Dict[str, tuple[RewardFn, str]] = {}

    def register(self, name: str, fn: RewardFn, weight_field: str) -> None:
        self._terms[name] = (fn, weight_field)

    def compute(self, rewards_cfg: RewardsCfg, term_inputs: Mapping[str, Dict[str, Any]]) -> Dict[str, float]:
        contributions: Dict[str, float] = {}
        for name, (fn, weight_field) in self._terms.items():
            weight = getattr(rewards_cfg, weight_field)
            if weight == 0.0:
                contributions[name] = 0.0
                continue
            kwargs = term_inputs.get(name, {})
            contributions[name] = weight * fn(**kwargs)
        return contributions

    def total(self, rewards_cfg: RewardsCfg, term_inputs: Mapping[str, Dict[str, Any]]) -> float:
        return sum(self.compute(rewards_cfg, term_inputs).values())


def create_default_reward_manager() -> RewardManager:
    manager = RewardManager()
    manager.register("velocity_tracking", velocity_tracking_reward, "velocity_tracking")
    manager.register("com_height", com_height_penalty, "com_height")
    manager.register("orientation", orientation_reward, "orientation")
    manager.register("torque_penalty", torque_penalty, "torque_penalty")
    manager.register("jerk_penalty", action_smoothness_penalty, "jerk_penalty")
    manager.register("joint_limit_penalty", joint_limit_penalty, "joint_limit_penalty")
    manager.register("motion_imitation", motion_imitation_reward, "motion_imitation")
    manager.register("social_space", social_space_penalty, "social_space")
    return manager

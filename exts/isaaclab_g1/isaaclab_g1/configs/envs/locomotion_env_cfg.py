from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

from ...assets.g1_robot_cfg import G1RobotCfg
from ...compat import ActionTermCfg, ManagerBasedRLEnvCfg, ObservationTermCfg, RewardTermCfg, TerminationTermCfg
from ...rewards.registry import RewardsCfg, create_default_reward_manager
from ...rewards.terms import (
    action_smoothness_penalty,
    com_height_penalty,
    joint_limit_penalty,
    orientation_reward,
    torque_penalty,
    velocity_tracking_reward,
)


@dataclass(frozen=True)
class TerrainVariantCfg:
    name: str
    friction_range: tuple[float, float]
    restitution_range: tuple[float, float]
    descriptor: str


@dataclass(frozen=True)
class DomainRandomizationCfg:
    initial_joint_pose_delta: float = 0.1
    initial_base_velocity_std: float = 0.05
    terrain_variants: List[TerrainVariantCfg] = field(
        default_factory=lambda: [
            TerrainVariantCfg("flat_tile", (0.3, 1.2), (0.0, 0.05), "flat mesh"),
            TerrainVariantCfg("carpet", (0.6, 1.5), (0.0, 0.1), "flat mesh with damping"),
            TerrainVariantCfg("hardwood", (0.3, 0.9), (0.0, 0.05), "flat mesh"),
            TerrainVariantCfg("step_threshold", (0.5, 1.1), (0.0, 0.05), "5cm box step"),
            TerrainVariantCfg("ramp", (0.5, 1.2), (0.0, 0.05), "10deg ramp"),
        ]
    )


@dataclass
class LocomotionEnvCfg(ManagerBasedRLEnvCfg):
    robot: G1RobotCfg = field(default_factory=G1RobotCfg.default)
    reward_weights: RewardsCfg = field(default_factory=RewardsCfg)
    domain_randomization: DomainRandomizationCfg = field(default_factory=DomainRandomizationCfg)
    episode_length_s: float = 15.0

    def __post_init__(self) -> None:
        self.observations = [
            ObservationTermCfg(name="command_velocity", source="commands.base_velocity"),
            ObservationTermCfg(name="base_velocity", source="robot.base_velocity"),
            ObservationTermCfg(name="imu", source="robot.imu"),
        ]
        self.actions = [ActionTermCfg(name="leg_joint_positions", joints=self.robot.active_joint_names[:6])]
        reward_manager = create_default_reward_manager()
        self.rewards = [
            RewardTermCfg(name=name, weight=getattr(self.reward_weights, field_name), fn=fn)
            for name, (fn, field_name) in reward_manager._terms.items()
            if field_name in {"velocity_tracking", "com_height", "orientation", "torque_penalty", "jerk_penalty", "joint_limit_penalty"}
        ]
        self.terminations = [
            TerminationTermCfg(name="fall", threshold=0.4, source="robot.com_height"),
            TerminationTermCfg(name="time_limit", threshold=self.episode_length_s, source="episode_time"),
        ]
        self.metadata = {
            "terrain_importer": "TerrainImporter",
            "terrain_sampling": "per-environment reset",
            "tensorboard_metrics": ["reward", "episode_length", "policy_loss", "value_loss", "entropy"],
            "checkpoint_interval": 100,
            "video_interval": 500,
        }

    def sampled_terrain_names(self) -> List[str]:
        return [variant.name for variant in self.domain_randomization.terrain_variants]

    def reward_inputs_template(self) -> Dict[str, Dict[str, object]]:
        return {
            "velocity_tracking": {"command_velocity": (0.0, 0.0, 0.0), "actual_velocity": (0.0, 0.0, 0.0)},
            "com_height": {"current_height": self.robot.nominal_com_height, "nominal_height": self.robot.nominal_com_height},
            "orientation": {"quaternion_error": (0.0, 0.0, 0.0, 0.0)},
            "torque_penalty": {"torques": (0.0,) * len(self.actions[0].joints)},
            "jerk_penalty": {"current_action": (0.0,) * len(self.actions[0].joints), "previous_action": (0.0,) * len(self.actions[0].joints)},
            "joint_limit_penalty": {
                "joint_positions": (0.0,) * len(self.actions[0].joints),
                "lower_limits": (-1.0,) * len(self.actions[0].joints),
                "upper_limits": (1.0,) * len(self.actions[0].joints),
            },
        }


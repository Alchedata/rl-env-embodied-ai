from __future__ import annotations

from dataclasses import dataclass, field

from ...assets.g1_robot_cfg import G1RobotCfg
from ...compat import ActionTermCfg, ManagerBasedRLEnvCfg, ObservationTermCfg, RewardTermCfg, TerminationTermCfg
from ...rewards.terms import (
    dense_end_effector_distance_reward,
    door_open_reward,
    drawer_pull_reward,
    multi_point_grasp_quality_reward,
    sparse_grasp_success_reward,
)


@dataclass(frozen=True)
class ManipulationRandomizationCfg:
    object_mass_scale_range: tuple[float, float] = (0.8, 1.2)
    object_friction_range: tuple[float, float] = (0.7, 1.3)
    table_position_range: tuple[tuple[float, float], tuple[float, float]] = ((0.3, 0.8), (-0.3, 0.3))
    object_types: tuple[str, ...] = ("cup", "bottle", "box")


@dataclass
class ManipulationEnvCfg(ManagerBasedRLEnvCfg):
    robot: G1RobotCfg = field(default_factory=G1RobotCfg.default)
    randomization: ManipulationRandomizationCfg = field(default_factory=ManipulationRandomizationCfg)

    def __post_init__(self) -> None:
        self.observations = [
            ObservationTermCfg(name="rgbd_camera", source="robot.rgbd_camera"),
            ObservationTermCfg(name="joint_state", source="robot.joints"),
            ObservationTermCfg(name="target_pose", source="scene.target_object_pose"),
        ]
        self.actions = [
            ActionTermCfg(name="end_effector_delta_pose", joints=["left_shoulder_pitch", "left_shoulder_roll", "left_elbow"]),
            ActionTermCfg(name="hand_closure", joints=["left_hand"]),
        ]
        self.rewards = [
            RewardTermCfg(name="end_effector_distance", weight=1.0, fn=dense_end_effector_distance_reward),
            RewardTermCfg(name="grasp_success", weight=5.0, fn=sparse_grasp_success_reward),
            RewardTermCfg(name="grasp_quality", weight=1.5, fn=multi_point_grasp_quality_reward),
            RewardTermCfg(name="door_open", weight=3.0, fn=door_open_reward),
            RewardTermCfg(name="drawer_pull", weight=3.0, fn=drawer_pull_reward),
        ]
        self.terminations = [
            TerminationTermCfg(name="time_limit", threshold=20.0, source="episode_time"),
            TerminationTermCfg(name="lost_target", threshold=1.5, source="end_effector_target_distance"),
        ]

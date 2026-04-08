from __future__ import annotations

from dataclasses import dataclass, field

from ...assets.g1_robot_cfg import G1RobotCfg
from ...compat import ActionTermCfg, ManagerBasedRLEnvCfg, ObservationTermCfg, RewardTermCfg, TerminationTermCfg
from ...rewards.terms import drop_penalty, motion_imitation_reward, social_space_penalty, whole_body_coordination_reward
from ...whole_body.state_machine import CarryAndWalkStateMachine, CrouchAndReachStateMachine


@dataclass(frozen=True)
class WholeBodyTaskCfg:
    carry_goal_distance_m: float = 2.0
    crouch_height_m: float = 0.8
    shelf_clearance_m: float = 0.6
    obstacle_required: bool = True


@dataclass
class WholeBodyEnvCfg(ManagerBasedRLEnvCfg):
    robot: G1RobotCfg = field(default_factory=G1RobotCfg.default)
    task: WholeBodyTaskCfg = field(default_factory=WholeBodyTaskCfg)
    carry_and_walk: CarryAndWalkStateMachine = field(default_factory=CarryAndWalkStateMachine)
    crouch_and_reach: CrouchAndReachStateMachine = field(default_factory=CrouchAndReachStateMachine)

    def __post_init__(self) -> None:
        self.observations = [
            ObservationTermCfg(name="base_velocity", source="robot.base_velocity"),
            ObservationTermCfg(name="manipulation_state", source="robot.end_effector"),
            ObservationTermCfg(name="goal_marker", source="scene.goal_marker"),
        ]
        self.actions = [
            ActionTermCfg(name="locomotion_joints", joints=self.robot.active_joint_names[:6]),
            ActionTermCfg(name="arm_joints", joints=["left_shoulder_pitch", "left_shoulder_roll", "left_elbow"]),
        ]
        self.rewards = [
            RewardTermCfg(name="coordination", weight=2.0, fn=whole_body_coordination_reward),
            RewardTermCfg(name="drop_penalty", weight=3.0, fn=drop_penalty),
            RewardTermCfg(name="motion_imitation", weight=0.5, fn=motion_imitation_reward),
            RewardTermCfg(name="social_space", weight=0.5, fn=social_space_penalty),
        ]
        self.terminations = [
            TerminationTermCfg(name="drop_object", threshold=0.0, source="object_contact"),
            TerminationTermCfg(name="time_limit", threshold=30.0, source="episode_time"),
        ]
        self.metadata = {
            "navigation_obstacle": self.task.obstacle_required,
            "carry_goal_distance_m": self.task.carry_goal_distance_m,
            "crouch_height_m": self.task.crouch_height_m,
            "shelf_clearance_m": self.task.shelf_clearance_m,
            "carry_and_walk_initial_phase": self.carry_and_walk.phase.value,
            "crouch_and_reach_initial_phase": self.crouch_and_reach.phase.value,
        }

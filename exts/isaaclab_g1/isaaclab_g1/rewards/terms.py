from __future__ import annotations

import math
from typing import Iterable, Sequence, Tuple


def _squared_norm(values: Iterable[float]) -> float:
    return sum(component * component for component in values)


def velocity_tracking_reward(command_velocity: Sequence[float], actual_velocity: Sequence[float], sigma: float = 0.5) -> float:
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    error = [command - actual for command, actual in zip(command_velocity, actual_velocity)]
    return math.exp(-_squared_norm(error) / (sigma * sigma))


def com_height_penalty(current_height: float, nominal_height: float, tolerance: float = 0.0) -> float:
    deviation = max(0.0, abs(current_height - nominal_height) - tolerance)
    return -(deviation * deviation)


def orientation_reward(quaternion_error: Sequence[float]) -> float:
    return math.exp(-_squared_norm(quaternion_error))


def torque_penalty(torques: Iterable[float]) -> float:
    return -_squared_norm(torques)


def action_smoothness_penalty(current_action: Sequence[float], previous_action: Sequence[float]) -> float:
    delta = [current - previous for current, previous in zip(current_action, previous_action)]
    return -_squared_norm(delta)


def joint_limit_penalty(
    joint_positions: Sequence[float],
    lower_limits: Sequence[float],
    upper_limits: Sequence[float],
    activation_ratio: float = 0.05,
    sharpness: float = 12.0,
) -> float:
    penalty = 0.0
    for value, lower, upper in zip(joint_positions, lower_limits, upper_limits):
        joint_range = upper - lower
        if joint_range <= 0:
            continue
        margin = joint_range * activation_ratio
        distance_to_limit = min(value - lower, upper - value)
        if distance_to_limit < margin:
            normalized = 1.0 - max(distance_to_limit, 0.0) / margin
            penalty -= math.exp(sharpness * normalized) - 1.0
    return penalty


def motion_imitation_reward(current_pose: Sequence[float], reference_pose: Sequence[float], tolerance: float = 0.1) -> float:
    error = math.sqrt(_squared_norm(current - reference for current, reference in zip(current_pose, reference_pose)))
    return math.exp(-error / max(tolerance, 1e-6))


def social_space_penalty(robot_position: Tuple[float, float], npc_positions: Sequence[Tuple[float, float]], minimum_distance: float = 0.5) -> float:
    penalty = 0.0
    min_sq = minimum_distance * minimum_distance
    for npc_position in npc_positions:
        distance_sq = _squared_norm(robot - npc for robot, npc in zip(robot_position, npc_position))
        if distance_sq < min_sq:
            penalty -= 1.0 - math.sqrt(max(distance_sq, 0.0)) / minimum_distance
    return penalty


def dense_end_effector_distance_reward(end_effector_position: Sequence[float], target_position: Sequence[float]) -> float:
    distance = math.sqrt(_squared_norm(current - target for current, target in zip(end_effector_position, target_position)))
    return -distance


def sparse_grasp_success_reward(contact_points: int, lift_height: float, minimum_contacts: int = 3, minimum_lift_height: float = 0.05) -> float:
    return 1.0 if contact_points >= minimum_contacts and lift_height >= minimum_lift_height else 0.0


def multi_point_grasp_quality_reward(contact_points: int) -> float:
    return max(0.0, min(contact_points / 5.0, 1.0))


def door_open_reward(rotation_deg: float, success_threshold_deg: float = 60.0) -> float:
    return 1.0 if rotation_deg >= success_threshold_deg else 0.0


def drawer_pull_reward(translation_m: float, success_threshold_m: float = 0.15) -> float:
    return 1.0 if translation_m >= success_threshold_m else 0.0


def drop_penalty(has_object_contact: bool) -> float:
    return 0.0 if has_object_contact else -1.0


def whole_body_coordination_reward(stability_score: float, object_maintenance_score: float, locomotion_progress: float) -> float:
    return stability_score * 0.4 + object_maintenance_score * 0.4 + locomotion_progress * 0.2

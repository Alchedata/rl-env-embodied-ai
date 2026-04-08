from __future__ import annotations

import unittest

from isaaclab_g1.rewards.registry import RewardManager, RewardsCfg
from isaaclab_g1.rewards.terms import (
    action_smoothness_penalty,
    com_height_penalty,
    dense_end_effector_distance_reward,
    door_open_reward,
    drawer_pull_reward,
    joint_limit_penalty,
    multi_point_grasp_quality_reward,
    orientation_reward,
    sparse_grasp_success_reward,
    torque_penalty,
    velocity_tracking_reward,
)


class RewardTermsTest(unittest.TestCase):
    def test_velocity_tracking_reward_matches_spec(self) -> None:
        self.assertAlmostEqual(velocity_tracking_reward((0.5, 0.0, 0.0), (0.5, 0.0, 0.0)), 1.0)
        self.assertLess(velocity_tracking_reward((0.0, 0.0, 0.0), (1.1, 0.0, 0.0), sigma=0.5), 0.02)

    def test_height_orientation_and_torque_terms(self) -> None:
        self.assertEqual(com_height_penalty(0.9, 0.9), 0.0)
        self.assertAlmostEqual(orientation_reward((0.0, 0.0, 0.0, 0.0)), 1.0)
        self.assertEqual(torque_penalty((0.0, 0.0)), 0.0)

    def test_action_and_joint_limit_penalties(self) -> None:
        self.assertAlmostEqual(action_smoothness_penalty((0.0, 0.0), (0.0, 0.0)), 0.0)
        penalty = joint_limit_penalty((0.98,), (0.0,), (1.0,))
        self.assertLess(penalty, 0.0)

    def test_zero_weight_skips_term(self) -> None:
        manager = RewardManager()
        manager.register("velocity_tracking", velocity_tracking_reward, "velocity_tracking")
        cfg = RewardsCfg(velocity_tracking=0.0)
        contributions = manager.compute(
            cfg,
            {"velocity_tracking": {"command_velocity": (0.0, 0.0, 0.0), "actual_velocity": (1.0, 0.0, 0.0)}},
        )
        self.assertEqual(contributions["velocity_tracking"], 0.0)

    def test_manipulation_reward_terms(self) -> None:
        self.assertEqual(dense_end_effector_distance_reward((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)), 0.0)
        self.assertEqual(sparse_grasp_success_reward(3, 0.05), 1.0)
        self.assertGreater(multi_point_grasp_quality_reward(4), multi_point_grasp_quality_reward(1))
        self.assertEqual(door_open_reward(70.0), 1.0)
        self.assertEqual(drawer_pull_reward(0.2), 1.0)


if __name__ == "__main__":
    unittest.main()

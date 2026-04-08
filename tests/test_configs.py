from __future__ import annotations

import unittest

from isaaclab_g1.assets.g1_robot_cfg import G1RobotCfg, build_g1_articulation_cfg
from isaaclab_g1.configs.envs.manipulation_env_cfg import ManipulationEnvCfg
from isaaclab_g1.configs.envs.locomotion_env_cfg import LocomotionEnvCfg
from isaaclab_g1.configs.envs.reasoning_env_cfg import ReasoningEnvCfg
from isaaclab_g1.configs.envs.whole_body_env_cfg import WholeBodyEnvCfg
from isaaclab_g1.reasoning.controller import ReasoningEpisodeTracker
from isaaclab_g1.reasoning.planner import PlannerInterface
from isaaclab_g1.reasoning.registry import SemanticObjectRegistry
from isaaclab_g1.reasoning.schema import SubGoal
from isaaclab_g1.whole_body.state_machine import CarryAndWalkPhase, CrouchAndReachPhase


class ConfigsAndReasoningTest(unittest.TestCase):
    def test_g1_robot_cfg_builds_articulation(self) -> None:
        cfg = G1RobotCfg.default()
        articulation = build_g1_articulation_cfg(cfg)
        self.assertIn("left_hip_pitch", articulation.actuators)
        self.assertEqual(articulation.metadata["semantic_labeling"], True)

    def test_locomotion_config_exposes_expected_managers(self) -> None:
        cfg = LocomotionEnvCfg()
        self.assertEqual(cfg.terminations[0].threshold, 0.4)
        self.assertIn("TerrainImporter", cfg.metadata["terrain_importer"])

    def test_reasoning_schema_and_registry(self) -> None:
        planner = PlannerInterface(lambda _: [SubGoal(action="navigate", object="cup", position=(1.0, 2.0, 0.0))])
        plan = planner.plan("go to cup")
        self.assertEqual(plan[0].action, "navigate")
        registry = SemanticObjectRegistry()
        registry.register("cup", "cup_001", (1.0, 2.0, 0.8))
        self.assertEqual(registry.lookup("cup").instance_id, "cup_001")

    def test_manipulation_whole_body_and_reasoning_configs(self) -> None:
        manipulation = ManipulationEnvCfg()
        whole_body = WholeBodyEnvCfg()
        reasoning = ReasoningEnvCfg()
        self.assertEqual(manipulation.observations[0].name, "rgbd_camera")
        self.assertEqual(whole_body.metadata["navigation_obstacle"], True)
        self.assertEqual(reasoning.metadata["planner_frequency_hz"], 1.0)
        self.assertEqual(whole_body.metadata["carry_and_walk_initial_phase"], CarryAndWalkPhase.APPROACH_OBJECT.value)

    def test_whole_body_state_machines_progress_through_tasks(self) -> None:
        whole_body = WholeBodyEnvCfg()
        phase = whole_body.carry_and_walk.step(distance_to_object=0.05, has_grasp=False, goal_distance_remaining=2.0, has_object_contact=True)
        self.assertEqual(phase, CarryAndWalkPhase.GRASP_OBJECT)
        phase = whole_body.carry_and_walk.step(distance_to_object=0.05, has_grasp=True, goal_distance_remaining=2.0, has_object_contact=True)
        self.assertEqual(phase, CarryAndWalkPhase.WALK_TO_GOAL)
        phase = whole_body.carry_and_walk.step(distance_to_object=0.05, has_grasp=True, goal_distance_remaining=0.2, has_object_contact=True)
        self.assertEqual(phase, CarryAndWalkPhase.DELIVER_OBJECT)

        crouch = whole_body.crouch_and_reach.step(distance_to_shelf=0.2, current_com_height=0.9, reach_depth=0.0, has_grasp=False, has_fallen=False)
        self.assertEqual(crouch, CrouchAndReachPhase.LOWER_COM)
        crouch = whole_body.crouch_and_reach.step(distance_to_shelf=0.2, current_com_height=0.75, reach_depth=0.0, has_grasp=False, has_fallen=False)
        self.assertEqual(crouch, CrouchAndReachPhase.REACH_UNDER_SHELF)
        crouch = whole_body.crouch_and_reach.step(distance_to_shelf=0.2, current_com_height=0.75, reach_depth=0.6, has_grasp=False, has_fallen=False)
        self.assertEqual(crouch, CrouchAndReachPhase.RETRIEVE_OBJECT)

    def test_reasoning_episode_tracker_logs_outcomes(self) -> None:
        tracker = ReasoningEpisodeTracker(timeout_s=15.0)
        sub_goal = SubGoal(action="navigate", object="cup")
        tracker.record_completion(sub_goal, 3.0)
        summary = tracker.finish_episode(total_sub_goals=1)
        self.assertEqual(summary["success"], True)


if __name__ == "__main__":
    unittest.main()
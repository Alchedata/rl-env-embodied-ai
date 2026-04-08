from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Tuple


class CarryAndWalkPhase(str, Enum):
    APPROACH_OBJECT = "approach_object"
    GRASP_OBJECT = "grasp_object"
    WALK_TO_GOAL = "walk_to_goal"
    DELIVER_OBJECT = "deliver_object"
    SUCCESS = "success"
    FAILED = "failed"


@dataclass
class CarryAndWalkStateMachine:
    goal_distance_m: float = 2.0
    drop_ends_episode: bool = True
    phase: CarryAndWalkPhase = CarryAndWalkPhase.APPROACH_OBJECT

    def step(
        self,
        distance_to_object: float,
        has_grasp: bool,
        goal_distance_remaining: float,
        has_object_contact: bool,
    ) -> CarryAndWalkPhase:
        if self.drop_ends_episode and self.phase not in {CarryAndWalkPhase.SUCCESS, CarryAndWalkPhase.FAILED} and not has_object_contact and self.phase in {
            CarryAndWalkPhase.GRASP_OBJECT,
            CarryAndWalkPhase.WALK_TO_GOAL,
            CarryAndWalkPhase.DELIVER_OBJECT,
        }:
            self.phase = CarryAndWalkPhase.FAILED
            return self.phase
        if self.phase == CarryAndWalkPhase.APPROACH_OBJECT and distance_to_object <= 0.1:
            self.phase = CarryAndWalkPhase.GRASP_OBJECT
        elif self.phase == CarryAndWalkPhase.GRASP_OBJECT and has_grasp:
            self.phase = CarryAndWalkPhase.WALK_TO_GOAL
        elif self.phase == CarryAndWalkPhase.WALK_TO_GOAL and goal_distance_remaining <= 0.3:
            self.phase = CarryAndWalkPhase.DELIVER_OBJECT
        elif self.phase == CarryAndWalkPhase.DELIVER_OBJECT and has_object_contact:
            self.phase = CarryAndWalkPhase.SUCCESS
        return self.phase


class CrouchAndReachPhase(str, Enum):
    APPROACH_SHELF = "approach_shelf"
    LOWER_COM = "lower_com"
    REACH_UNDER_SHELF = "reach_under_shelf"
    RETRIEVE_OBJECT = "retrieve_object"
    SUCCESS = "success"
    FAILED = "failed"


@dataclass
class CrouchAndReachStateMachine:
    crouch_height_m: float = 0.8
    shelf_clearance_m: float = 0.6
    phase: CrouchAndReachPhase = CrouchAndReachPhase.APPROACH_SHELF

    def step(
        self,
        distance_to_shelf: float,
        current_com_height: float,
        reach_depth: float,
        has_grasp: bool,
        has_fallen: bool,
    ) -> CrouchAndReachPhase:
        if has_fallen:
            self.phase = CrouchAndReachPhase.FAILED
            return self.phase
        if self.phase == CrouchAndReachPhase.APPROACH_SHELF and distance_to_shelf <= 0.25:
            self.phase = CrouchAndReachPhase.LOWER_COM
        elif self.phase == CrouchAndReachPhase.LOWER_COM and current_com_height <= self.crouch_height_m:
            self.phase = CrouchAndReachPhase.REACH_UNDER_SHELF
        elif self.phase == CrouchAndReachPhase.REACH_UNDER_SHELF and reach_depth >= self.shelf_clearance_m:
            self.phase = CrouchAndReachPhase.RETRIEVE_OBJECT
        elif self.phase == CrouchAndReachPhase.RETRIEVE_OBJECT and has_grasp:
            self.phase = CrouchAndReachPhase.SUCCESS
        return self.phase


def whole_body_task_summary(carry_phase: CarryAndWalkPhase, crouch_phase: CrouchAndReachPhase) -> Dict[str, str]:
    return {"carry_and_walk": carry_phase.value, "crouch_and_reach": crouch_phase.value}

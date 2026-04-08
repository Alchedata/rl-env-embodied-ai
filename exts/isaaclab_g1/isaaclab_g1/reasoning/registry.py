from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple


@dataclass(frozen=True)
class SemanticObject:
    semantic_name: str
    instance_id: str
    world_pose: Tuple[float, float, float]


class SemanticObjectRegistry:
    def __init__(self) -> None:
        self._objects: Dict[str, SemanticObject] = {}

    def register(self, semantic_name: str, instance_id: str, world_pose: Tuple[float, float, float]) -> None:
        self._objects[semantic_name] = SemanticObject(semantic_name, instance_id, world_pose)

    def lookup(self, semantic_name: str) -> SemanticObject:
        return self._objects[semantic_name]

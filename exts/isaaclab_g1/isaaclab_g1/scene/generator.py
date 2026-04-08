from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Literal, Sequence, Tuple


RoomType = Literal["living_room", "bedroom", "kitchen"]


@dataclass(frozen=True)
class AssetRecord:
    asset_id: str
    type: str
    room_types: Tuple[RoomType, ...]
    size: Tuple[float, float]
    usd_path: str
    joint_limits: Dict[str, Sequence[float]] = field(default_factory=dict)


@dataclass(frozen=True)
class Placement:
    asset_id: str
    asset_type: str
    position: Tuple[float, float]
    yaw_deg: float
    size: Tuple[float, float]
    material: Dict[str, float]
    mass_scale: float

    @property
    def aabb(self) -> Tuple[float, float, float, float]:
        half_x = self.size[0] / 2.0
        half_y = self.size[1] / 2.0
        return (
            self.position[0] - half_x,
            self.position[1] - half_y,
            self.position[0] + half_x,
            self.position[1] + half_y,
        )


def load_asset_registry(registry_path: str | Path) -> List[AssetRecord]:
    payload = json.loads(Path(registry_path).read_text())
    return [
        AssetRecord(
            asset_id=item["asset_id"],
            type=item["type"],
            room_types=tuple(item["room_types"]),
            size=tuple(item["size"]),
            usd_path=item["usd_path"],
            joint_limits=item.get("joint_limits", {}),
        )
        for item in payload
    ]


class SceneGenerator:
    ROOM_TEMPLATES: Dict[RoomType, Tuple[str, ...]] = {
        "living_room": ("sofa", "table"),
        "bedroom": ("bed", "drawer"),
        "kitchen": ("cabinet", "table"),
    }

    def __init__(self, registry: Iterable[AssetRecord], seed: int | None = None) -> None:
        self.registry = list(registry)
        self.random = random.Random(seed)

    def generate(
        self,
        room_type: RoomType,
        room_bounds: Tuple[float, float],
        clearance: float = 0.15,
    ) -> List[Placement]:
        placements: List[Placement] = []
        required_types = self.ROOM_TEMPLATES[room_type]
        for asset_type in required_types:
            candidate_assets = [
                asset for asset in self.registry if asset.type == asset_type and room_type in asset.room_types
            ]
            if not candidate_assets:
                raise ValueError(f"No asset registered for room type {room_type} and asset type {asset_type}")
            asset = self.random.choice(candidate_assets)
            placements.append(self._place_asset(asset, room_bounds, placements, clearance))
        return placements

    def sample_material_properties(self) -> Dict[str, float]:
        return {
            "friction": round(self.random.uniform(0.3, 1.5), 3),
            "restitution": round(self.random.uniform(0.0, 0.2), 3),
            "surface_friction": round(self.random.uniform(0.7, 1.3), 3),
        }

    def _place_asset(
        self,
        asset: AssetRecord,
        room_bounds: Tuple[float, float],
        placements: Sequence[Placement],
        clearance: float,
    ) -> Placement:
        room_x, room_y = room_bounds
        for _ in range(200):
            x = self.random.uniform(asset.size[0] / 2.0, room_x - asset.size[0] / 2.0)
            y = self.random.uniform(asset.size[1] / 2.0, room_y - asset.size[1] / 2.0)
            placement = Placement(
                asset_id=asset.asset_id,
                asset_type=asset.type,
                position=(round(x, 3), round(y, 3)),
                yaw_deg=float(self.random.choice((0, 90, 180, 270))),
                size=asset.size,
                material=self.sample_material_properties(),
                mass_scale=round(self.random.uniform(0.8, 1.2), 3),
            )
            if self._is_valid_placement(placement, placements, room_bounds, clearance):
                return placement
        raise RuntimeError(f"Unable to place asset {asset.asset_id} without overlap")

    @staticmethod
    def _is_valid_placement(
        placement: Placement,
        placements: Sequence[Placement],
        room_bounds: Tuple[float, float],
        clearance: float,
    ) -> bool:
        min_x, min_y, max_x, max_y = placement.aabb
        if min_x < clearance or min_y < clearance:
            return False
        if max_x > room_bounds[0] - clearance or max_y > room_bounds[1] - clearance:
            return False
        for existing in placements:
            if aabb_overlap(placement.aabb, existing.aabb, clearance):
                return False
        return True


def aabb_overlap(first: Tuple[float, float, float, float], second: Tuple[float, float, float, float], clearance: float = 0.0) -> bool:
    return not (
        first[2] + clearance <= second[0]
        or second[2] + clearance <= first[0]
        or first[3] + clearance <= second[1]
        or second[3] + clearance <= first[1]
    )

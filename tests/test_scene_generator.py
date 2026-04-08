from __future__ import annotations

import unittest
from pathlib import Path

from isaaclab_g1.scene.generator import SceneGenerator, aabb_overlap, load_asset_registry


class SceneGeneratorTest(unittest.TestCase):
    def test_room_templates_place_non_overlapping_assets(self) -> None:
        registry = load_asset_registry(
            Path(__file__).resolve().parents[1] / "exts" / "isaaclab_g1" / "isaaclab_g1" / "scene" / "asset_registry.json"
        )
        generator = SceneGenerator(registry, seed=7)
        placements = generator.generate("kitchen", room_bounds=(6.0, 6.0))
        self.assertGreaterEqual(len(placements), 2)
        self.assertFalse(aabb_overlap(placements[0].aabb, placements[1].aabb, clearance=0.0))

    def test_randomized_material_properties_stay_in_expected_ranges(self) -> None:
        registry = load_asset_registry(
            Path(__file__).resolve().parents[1] / "exts" / "isaaclab_g1" / "isaaclab_g1" / "scene" / "asset_registry.json"
        )
        generator = SceneGenerator(registry, seed=11)
        material = generator.sample_material_properties()
        self.assertGreaterEqual(material["friction"], 0.3)
        self.assertLessEqual(material["friction"], 1.5)


if __name__ == "__main__":
    unittest.main()

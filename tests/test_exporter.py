from __future__ import annotations

import tempfile
import unittest
import json
from pathlib import Path

from isaaclab_g1.exporter.hdf5_exporter import HDF5EpisodeExporter, create_episode_exporter
from isaaclab_g1.exporter.lerobot_conversion import convert_hdf5_to_lerobot_manifest


class ExporterTest(unittest.TestCase):
    def test_disabled_exporter_is_noop(self) -> None:
        exporter = create_episode_exporter("unused.h5", "locomotion", 0.02, {"robot": "g1"}, enabled=False)
        exporter.post_step(0, {"obs": 1}, {"act": 2}, 1.0, False, 0.02)
        exporter.close()

    def test_enabled_exporter_writes_hdf5_when_dependency_available(self) -> None:
        if HDF5EpisodeExporter.__module__ and getattr(__import__("isaaclab_g1.exporter.hdf5_exporter", fromlist=["h5py"]), "h5py") is None:
            self.skipTest("h5py is not installed")
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "episodes.h5"
            exporter = HDF5EpisodeExporter(output, "locomotion", 0.02, {"robot": "g1"}, enabled=True)
            exporter.post_step(0, {"obs": 1}, {"act": 1}, 0.5, False, 0.0)
            exporter.post_step(0, {"obs": 2}, {"act": 2}, 1.0, True, 0.02)
            exporter.close()
            self.assertTrue(output.exists())

    def test_lerobot_conversion_creates_manifest_and_episode_payloads(self) -> None:
        if HDF5EpisodeExporter.__module__ and getattr(__import__("isaaclab_g1.exporter.hdf5_exporter", fromlist=["h5py"]), "h5py") is None:
            self.skipTest("h5py is not installed")
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "episodes.h5"
            exporter = HDF5EpisodeExporter(output, "locomotion", 0.02, {"robot": "g1"}, enabled=True)
            exporter.post_step(0, {"obs": [1, 2]}, {"act": [0.1]}, 0.5, False, 0.0)
            exporter.post_step(0, {"obs": [3, 4]}, {"act": [0.2]}, 1.0, True, 0.02)
            exporter.close()

            dataset_dir = Path(tmpdir) / "lerobot"
            manifest_path = convert_hdf5_to_lerobot_manifest(output, dataset_dir)
            manifest = json.loads(manifest_path.read_text())
            self.assertEqual(manifest["task_name"], "locomotion")
            self.assertEqual(manifest["episodes"][0]["num_steps"], 2)
            episode_path = dataset_dir / manifest["episodes"][0]["path"]
            payload = json.loads(episode_path.read_text())
            self.assertEqual(len(payload["steps"]), 2)


if __name__ == "__main__":
    unittest.main()

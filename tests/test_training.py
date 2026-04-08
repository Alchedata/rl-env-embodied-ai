from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from isaaclab_g1.training.launcher import TrainingLauncher, TrainingLauncherConfig


class FakeWriter:
    def __init__(self) -> None:
        self.scalars = []
        self.closed = False

    def add_scalar(self, tag: str, scalar_value: float, global_step: int) -> None:
        self.scalars.append((tag, scalar_value, global_step))

    def flush(self) -> None:
        return None

    def close(self) -> None:
        self.closed = True


class FakeRunner:
    def __init__(self, task_name: str, seed: int) -> None:
        self.task_name = task_name
        self.seed = seed
        self.iterations = []
        self._state = {"seed": seed, "optimizer_state": {"step": 0}}

    def train_iteration(self, iteration: int):
        self.iterations.append(iteration)
        self._state["optimizer_state"] = {"step": iteration}
        return {"iteration": iteration, "reward": float(iteration)}

    def state_dict(self):
        return {"iterations": list(self.iterations), **self._state}

    def load_state(self, state):
        self._state = dict(state)

    def record_video(self, output_path: Path) -> None:
        output_path.write_text("video")


class TrainingLauncherTest(unittest.TestCase):
    def test_launcher_saves_checkpoint_and_can_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            writer = FakeWriter()
            launcher = TrainingLauncher(
                runner_factory=lambda task_name, seed: FakeRunner(task_name, seed),
                config=TrainingLauncherConfig(checkpoint_interval=5, video_interval=10, max_iterations=5, log_dir=tmpdir),
                metrics_writer_factory=lambda _: writer,
            )
            result = launcher.launch("locomotion", seed=5, max_iterations=5)
            checkpoint = Path(result["last_checkpoint"])
            self.assertTrue(checkpoint.exists())
            self.assertTrue(any(tag == "train/reward" for tag, _, _ in writer.scalars))
            self.assertTrue(writer.closed)
            self.assertTrue(Path(result["tensorboard_dir"]).name == "tensorboard")

            resumed = launcher.launch("locomotion", seed=5, resume=str(checkpoint), max_iterations=10)
            self.assertTrue(resumed["last_checkpoint"])


if __name__ == "__main__":
    unittest.main()

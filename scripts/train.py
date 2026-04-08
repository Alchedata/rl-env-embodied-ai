from __future__ import annotations

import argparse
from pathlib import Path

from isaaclab_g1.training.launcher import TrainingLauncher, TrainingLauncherConfig


class PlaceholderRunner:
    def __init__(self, task_name: str, seed: int) -> None:
        self.task_name = task_name
        self.seed = seed
        self._state = {"task_name": task_name, "seed": seed}

    def train_iteration(self, iteration: int):
        return {
            "iteration": iteration,
            "mean_episode_reward": float(iteration),
            "mean_episode_length": 100,
            "policy_loss": 0.1,
            "value_loss": 0.2,
            "entropy": 0.01,
        }

    def state_dict(self):
        return dict(self._state)

    def load_state(self, state):
        self._state = dict(state)

    def record_video(self, output_path: Path) -> None:
        output_path.write_text("placeholder video artifact")


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch G1 HomeSim training")
    parser.add_argument("task_name")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--max-iterations", type=int, default=10)
    args = parser.parse_args()

    launcher = TrainingLauncher(
        runner_factory=lambda task_name, seed: PlaceholderRunner(task_name, seed),
        config=TrainingLauncherConfig(max_iterations=args.max_iterations),
    )
    result = launcher.launch(task_name=args.task_name, seed=args.seed, resume=args.resume, max_iterations=args.max_iterations)
    print(result)


if __name__ == "__main__":
    main()

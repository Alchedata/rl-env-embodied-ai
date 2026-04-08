from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from .checkpoints import load_checkpoint, save_checkpoint
from .seeding import seed_everything
from .tensorboard import MetricsWriter, create_tensorboard_writer, write_metrics


RunnerFactory = Callable[[str, int], Any]
MetricsWriterFactory = Callable[[Path], MetricsWriter]


@dataclass(frozen=True)
class TrainingLauncherConfig:
    checkpoint_interval: int = 100
    video_interval: int = 500
    max_iterations: int = 1000
    log_dir: str = "outputs/train"
    enable_tensorboard: bool = True


class TrainingLauncher:
    def __init__(
        self,
        runner_factory: RunnerFactory,
        config: TrainingLauncherConfig | None = None,
        metrics_writer_factory: MetricsWriterFactory | None = None,
    ) -> None:
        self.runner_factory = runner_factory
        self.config = config or TrainingLauncherConfig()
        self.metrics_writer_factory = metrics_writer_factory or (
            lambda path: create_tensorboard_writer(path, enabled=self.config.enable_tensorboard)
        )

    def launch(self, task_name: str, seed: int, resume: str | None = None, max_iterations: Optional[int] = None) -> Dict[str, Any]:
        seed_state = seed_everything(seed)
        runner = self.runner_factory(task_name, seed)
        start_iteration = 0
        if resume:
            checkpoint = load_checkpoint(resume)
            start_iteration = int(checkpoint["iteration"])
            runner.load_state(checkpoint["runner_state"])
        total_iterations = max_iterations if max_iterations is not None else self.config.max_iterations
        log_dir = Path(self.config.log_dir) / task_name
        log_dir.mkdir(parents=True, exist_ok=True)
        tensorboard_dir = log_dir / "tensorboard"
        writer = self.metrics_writer_factory(tensorboard_dir)
        metrics = []
        last_checkpoint = None
        try:
            for iteration in range(start_iteration + 1, total_iterations + 1):
                info = runner.train_iteration(iteration)
                metrics.append(info)
                write_metrics(writer, info, iteration)
                if iteration % self.config.checkpoint_interval == 0 or iteration == total_iterations:
                    last_checkpoint = save_checkpoint(
                        log_dir,
                        iteration,
                        {
                            "iteration": iteration,
                            "runner_state": runner.state_dict(),
                            "metrics": info,
                            "seed": seed_state,
                        },
                    )
                if iteration % self.config.video_interval == 0:
                    runner.record_video(log_dir / f"rollout_{iteration:06d}.mp4")
                writer.flush()
        finally:
            writer.close()
        return {
            "seed_state": seed_state,
            "metrics": metrics,
            "last_checkpoint": str(last_checkpoint) if last_checkpoint else None,
            "tensorboard_dir": str(tensorboard_dir),
        }

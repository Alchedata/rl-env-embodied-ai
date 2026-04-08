from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RslRlOnPolicyCfg:
    experiment_name: str = "g1_homesim"
    learning_rate: float = 3e-4
    num_steps_per_env: int = 24
    max_iterations: int = 10_000
    entropy_coef: float = 0.01
    value_loss_coef: float = 1.0
    clip_param: float = 0.2
    save_interval: int = 100
    video_interval: int = 500
    device: str = "cuda:0"

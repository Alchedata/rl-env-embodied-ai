from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, Protocol

try:
    from torch.utils.tensorboard import SummaryWriter  # type: ignore
except ImportError:  # pragma: no cover
    SummaryWriter = None


class MetricsWriter(Protocol):
    def add_scalar(self, tag: str, scalar_value: float, global_step: int) -> None:
        ...

    def flush(self) -> None:
        ...

    def close(self) -> None:
        ...


class NullMetricsWriter:
    def add_scalar(self, tag: str, scalar_value: float, global_step: int) -> None:
        return None

    def flush(self) -> None:
        return None

    def close(self) -> None:
        return None


def create_tensorboard_writer(log_dir: str | Path, enabled: bool = True) -> MetricsWriter:
    if not enabled:
        return NullMetricsWriter()
    if SummaryWriter is None:
        raise RuntimeError("Tensorboard support requires torch with tensorboard extras installed")
    return SummaryWriter(log_dir=str(log_dir))


def write_metrics(writer: MetricsWriter, metrics: Dict[str, Any], step: int, prefix: str = "train") -> None:
    for name, value in metrics.items():
        if isinstance(value, bool):
            writer.add_scalar(f"{prefix}/{name}", float(value), step)
        elif isinstance(value, (int, float)):
            writer.add_scalar(f"{prefix}/{name}", float(value), step)

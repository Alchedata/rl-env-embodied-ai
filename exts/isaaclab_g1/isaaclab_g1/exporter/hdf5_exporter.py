from __future__ import annotations

import queue
import threading
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence

try:
    import h5py  # type: ignore
except ImportError:  # pragma: no cover
    h5py = None


@dataclass
class EpisodeBuffer:
    observations: List[Any] = field(default_factory=list)
    actions: List[Any] = field(default_factory=list)
    rewards: List[float] = field(default_factory=list)
    dones: List[bool] = field(default_factory=list)
    timestamps: List[float] = field(default_factory=list)

    def append(self, observation: Any, action: Any, reward: float, done: bool, timestamp: float) -> None:
        self.observations.append(observation)
        self.actions.append(action)
        self.rewards.append(float(reward))
        self.dones.append(bool(done))
        self.timestamps.append(float(timestamp))


class NullExporter:
    enabled = False

    def post_step(self, *args: Any, **kwargs: Any) -> None:
        return None

    def flush_episode(self, *args: Any, **kwargs: Any) -> None:
        return None

    def close(self) -> None:
        return None


class HDF5EpisodeExporter:
    def __init__(self, output_path: str | Path, task_name: str, timestep: float, robot_config: Dict[str, Any], enabled: bool = True) -> None:
        self.enabled = enabled
        self.output_path = Path(output_path)
        self.task_name = task_name
        self.timestep = timestep
        self.robot_config = robot_config
        self.episode_count = 0
        self._buffers: Dict[int, EpisodeBuffer] = {}
        self._queue: "queue.Queue[tuple[int, EpisodeBuffer] | None]" = queue.Queue()
        self._writer_thread = None
        if self.enabled:
            if h5py is None:
                raise RuntimeError("h5py is required when the exporter is enabled")
            self.output_path.parent.mkdir(parents=True, exist_ok=True)
            self._writer_thread = threading.Thread(target=self._writer_loop, daemon=True)
            self._writer_thread.start()

    def post_step(self, env_id: int, observation: Any, action: Any, reward: float, done: bool, timestamp: float) -> None:
        if not self.enabled:
            return
        buffer = self._buffers.setdefault(env_id, EpisodeBuffer())
        buffer.append(observation, action, reward, done, timestamp)
        if done:
            self.flush_episode(env_id)

    def flush_episode(self, env_id: int) -> None:
        if not self.enabled:
            return
        buffer = self._buffers.pop(env_id, None)
        if buffer is None:
            return
        self.episode_count += 1
        self._queue.put((self.episode_count, buffer))

    def close(self) -> None:
        if not self.enabled:
            return
        for env_id in list(self._buffers.keys()):
            self.flush_episode(env_id)
        self._queue.put(None)
        if self._writer_thread is not None:
            self._writer_thread.join(timeout=5.0)

    def _writer_loop(self) -> None:
        assert h5py is not None
        with h5py.File(self.output_path, "a") as handle:
            handle.attrs["task_name"] = self.task_name
            handle.attrs["timestep"] = self.timestep
            handle.attrs["robot_config"] = str(self.robot_config)
            handle.attrs["export_timestamp"] = datetime.now(timezone.utc).isoformat()
            while True:
                item = self._queue.get()
                if item is None:
                    handle.attrs["episode_count"] = self.episode_count
                    handle.flush()
                    return
                episode_index, buffer = item
                group = handle.create_group(f"episode_{episode_index:06d}")
                string_dtype = h5py.string_dtype(encoding="utf-8")
                group.create_dataset("observations", data=[json.dumps(step) for step in buffer.observations], dtype=string_dtype)
                group.create_dataset("actions", data=[json.dumps(step) for step in buffer.actions], dtype=string_dtype)
                group.create_dataset("rewards", data=buffer.rewards)
                group.create_dataset("dones", data=buffer.dones)
                group.create_dataset("timestamps", data=buffer.timestamps)
                handle.flush()


def create_episode_exporter(output_path: str | Path, task_name: str, timestep: float, robot_config: Dict[str, Any], enabled: bool = True) -> HDF5EpisodeExporter | NullExporter:
    if not enabled:
        return NullExporter()
    return HDF5EpisodeExporter(output_path=output_path, task_name=task_name, timestep=timestep, robot_config=robot_config, enabled=enabled)

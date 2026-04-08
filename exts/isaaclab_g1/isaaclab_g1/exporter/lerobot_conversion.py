from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List

try:
    import h5py  # type: ignore
except ImportError:  # pragma: no cover
    h5py = None


def convert_hdf5_to_lerobot_manifest(input_path: str | Path, output_dir: str | Path) -> Path:
    if h5py is None:
        raise RuntimeError("h5py is required for HDF5 conversion")
    input_path = Path(input_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    episodes_dir = output_dir / "episodes"
    episodes_dir.mkdir(exist_ok=True)
    manifest: Dict[str, Any] = {"episodes": []}
    with h5py.File(input_path, "r") as handle:
        manifest["task_name"] = handle.attrs.get("task_name", "unknown")
        manifest["timestep"] = handle.attrs.get("timestep", 0.0)
        manifest["robot_config"] = handle.attrs.get("robot_config", "")
        manifest["episode_count"] = int(handle.attrs.get("episode_count", len(handle.keys())))
        for name, group in handle.items():
            observations = _decode_json_dataset(group["observations"])
            actions = _decode_json_dataset(group["actions"])
            rewards = group["rewards"][:].tolist()
            dones = group["dones"][:].tolist()
            timestamps = group["timestamps"][:].tolist()
            episode_payload = {
                "episode_id": name,
                "steps": [
                    {
                        "observation": observation,
                        "action": action,
                        "reward": reward,
                        "done": done,
                        "timestamp": timestamp,
                    }
                    for observation, action, reward, done, timestamp in zip(observations, actions, rewards, dones, timestamps)
                ],
            }
            episode_file = episodes_dir / f"{name}.json"
            episode_file.write_text(json.dumps(episode_payload, indent=2))
            manifest["episodes"].append(
                {
                    "id": name,
                    "num_steps": len(timestamps),
                    "path": str(episode_file.relative_to(output_dir)),
                    "datasets": ["observations", "actions", "rewards", "dones", "timestamps"],
                }
            )
    manifest_path = output_dir / "lerobot_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    return manifest_path


def _decode_json_dataset(dataset: Any) -> List[Any]:
    raw_values = dataset[()]
    if isinstance(raw_values, bytes):
        return json.loads(raw_values.decode("utf-8"))
    if isinstance(raw_values, str):
        return json.loads(raw_values)
    decoded: List[Any] = []
    for item in raw_values:
        if isinstance(item, bytes):
            decoded.append(json.loads(item.decode("utf-8")))
        else:
            decoded.append(json.loads(str(item)))
    return decoded

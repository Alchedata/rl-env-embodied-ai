from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, Dict


def save_checkpoint(output_dir: str | Path, iteration: int, payload: Dict[str, Any]) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / f"checkpoint_{iteration:06d}.pkl"
    checkpoint_path.write_bytes(pickle.dumps(payload))
    return checkpoint_path


def load_checkpoint(checkpoint_path: str | Path) -> Dict[str, Any]:
    checkpoint_path = Path(checkpoint_path)
    return pickle.loads(checkpoint_path.read_bytes())

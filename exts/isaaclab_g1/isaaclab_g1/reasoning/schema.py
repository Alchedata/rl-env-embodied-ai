from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple


Vec3 = Tuple[float, float, float]


@dataclass(frozen=True)
class SubGoal:
    action: str
    object: str
    position: Optional[Vec3] = None

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional


@dataclass
class DCMotorCfg:
    stiffness: float
    damping: float
    friction: float = 0.0
    delay: int = 0
    max_torque: float = 0.0


@dataclass
class SensorCfg:
    name: str
    update_period: float = 0.02
    params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class CameraCfg(SensorCfg):
    width: int = 640
    height: int = 480


@dataclass
class ArticulationCfg:
    usd_path: str
    actuators: Dict[str, DCMotorCfg] = field(default_factory=dict)
    sensors: List[SensorCfg] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ObservationTermCfg:
    name: str
    source: str


@dataclass
class ActionTermCfg:
    name: str
    joints: List[str]


@dataclass
class RewardTermCfg:
    name: str
    weight: float
    fn: Callable[..., float]
    kwargs: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TerminationTermCfg:
    name: str
    threshold: float
    source: str


@dataclass
class ManagerBasedRLEnvCfg:
    observations: List[ObservationTermCfg] = field(default_factory=list)
    actions: List[ActionTermCfg] = field(default_factory=list)
    rewards: List[RewardTermCfg] = field(default_factory=list)
    terminations: List[TerminationTermCfg] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


def optional_import(name: str) -> Optional[Any]:
    try:
        module = __import__(name)
    except ImportError:
        return None
    return module

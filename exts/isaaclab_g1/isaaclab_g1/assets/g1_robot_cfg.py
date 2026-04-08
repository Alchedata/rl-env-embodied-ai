from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

from ..compat import ArticulationCfg, CameraCfg, DCMotorCfg, SensorCfg


@dataclass(frozen=True)
class JointDriveCfg:
    stiffness: float
    damping: float
    friction: float
    delay: int
    max_torque: float


@dataclass(frozen=True)
class SensorSuiteCfg:
    imu: SensorCfg
    left_foot_force: SensorCfg
    right_foot_force: SensorCfg
    rgbd_camera: CameraCfg
    semantic_camera: CameraCfg


@dataclass(frozen=True)
class G1RobotCfg:
    usd_path: str = "assets/g1/g1.usd"
    enabled_hand_variant: str = "23dof"
    nominal_com_height: float = 0.9
    joint_drives: Dict[str, JointDriveCfg] = field(default_factory=dict)
    sensors: SensorSuiteCfg = field(default_factory=lambda: SensorSuiteCfg(
        imu=SensorCfg(name="imu", update_period=0.02, params={"frame": "torso"}),
        left_foot_force=SensorCfg(name="left_foot_force", update_period=0.02, params={"frame": "left_foot"}),
        right_foot_force=SensorCfg(name="right_foot_force", update_period=0.02, params={"frame": "right_foot"}),
        rgbd_camera=CameraCfg(
            name="rgbd_camera",
            update_period=0.02,
            width=640,
            height=480,
            params={"frame": "head", "modalities": ["rgb", "depth", "pointcloud"]},
        ),
        semantic_camera=CameraCfg(
            name="semantic_camera",
            update_period=0.02,
            width=640,
            height=480,
            params={"frame": "head", "modalities": ["semantic_id"]},
        ),
    ))

    @classmethod
    def default(cls) -> "G1RobotCfg":
        drives = {
            "left_hip_pitch": JointDriveCfg(220.0, 18.0, 0.25, 1, 140.0),
            "left_knee": JointDriveCfg(260.0, 20.0, 0.25, 1, 180.0),
            "left_ankle_pitch": JointDriveCfg(180.0, 14.0, 0.2, 1, 90.0),
            "right_hip_pitch": JointDriveCfg(220.0, 18.0, 0.25, 1, 140.0),
            "right_knee": JointDriveCfg(260.0, 20.0, 0.25, 1, 180.0),
            "right_ankle_pitch": JointDriveCfg(180.0, 14.0, 0.2, 1, 90.0),
            "waist_yaw": JointDriveCfg(120.0, 10.0, 0.15, 1, 60.0),
            "left_shoulder_pitch": JointDriveCfg(90.0, 8.0, 0.1, 1, 45.0),
            "right_shoulder_pitch": JointDriveCfg(90.0, 8.0, 0.1, 1, 45.0),
        }
        return cls(joint_drives=drives)

    @property
    def active_joint_names(self) -> List[str]:
        return list(self.joint_drives.keys())


def build_g1_articulation_cfg(robot_cfg: G1RobotCfg | None = None) -> ArticulationCfg:
    robot_cfg = robot_cfg or G1RobotCfg.default()
    actuators = {
        name: DCMotorCfg(
            stiffness=drive.stiffness,
            damping=drive.damping,
            friction=drive.friction,
            delay=drive.delay,
            max_torque=drive.max_torque,
        )
        for name, drive in robot_cfg.joint_drives.items()
    }
    sensors = [
        robot_cfg.sensors.imu,
        robot_cfg.sensors.left_foot_force,
        robot_cfg.sensors.right_foot_force,
        robot_cfg.sensors.rgbd_camera,
        robot_cfg.sensors.semantic_camera,
    ]
    return ArticulationCfg(
        usd_path=robot_cfg.usd_path,
        actuators=actuators,
        sensors=sensors,
        metadata={
            "hand_variant": robot_cfg.enabled_hand_variant,
            "nominal_com_height": robot_cfg.nominal_com_height,
            "semantic_labeling": True,
        },
    )

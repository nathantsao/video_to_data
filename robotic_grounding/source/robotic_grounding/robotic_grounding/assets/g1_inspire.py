"""G1 robot configuration with Inspire RH56-DFX hands and onboard cameras."""

from dataclasses import dataclass

from isaaclab.actuators import ImplicitActuatorCfg

from robotic_grounding.assets import ASSET_DIR
from robotic_grounding.assets.g1 import G1_CYLINDER_CFG

G1_INSPIRE_URDF = f"{ASSET_DIR}/urdfs/g1/main_with_inspire.urdf"

_ARM_JOINTS = (
    "shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
    "wrist_roll", "wrist_pitch", "wrist_yaw",
)
_HAND_JOINTS = (
    "thumb_proximal_yaw", "thumb_proximal_pitch", "index_proximal",
    "middle_proximal", "ring_proximal", "pinky_proximal",
)
G1_INSPIRE_ARM_JOINTS = tuple(
    f"{side}_{suffix}_joint" for side in ("left", "right") for suffix in _ARM_JOINTS
)
G1_INSPIRE_HAND_JOINTS = tuple(
    f"{prefix}_{suffix}_joint" for prefix in ("R", "L") for suffix in _HAND_JOINTS
)
G1_INSPIRE_JOINT_ORDER = G1_INSPIRE_ARM_JOINTS + G1_INSPIRE_HAND_JOINTS


@dataclass(frozen=True)
class CameraMount:
    """Nominal link-relative RGB pose, using ROS optical axes and wxyz quaternions."""

    key: str
    link: str
    position: tuple[float, float, float]
    rotation: tuple[float, float, float, float]
    vertical_fov_deg: float


G1_INSPIRE_CAMERAS = (
    CameraMount(
        "head", "torso_link", (0.12, 0.032, 0.4),
        (0.270598050, -0.653281482, 0.653281482, -0.270598050), 75.0,
    ),
    CameraMount(
        "left_wrist_view", "left_wrist_yaw_link", (0.033611700, -0.010384040, 0.081864802),
        (0.308054708, -0.487649762, 0.684854137, -0.445280606), 58.0,
    ),
    CameraMount(
        "right_wrist_view", "right_wrist_yaw_link", (0.033611700, 0.010384040, 0.081864802),
        (0.445280606, -0.684854137, 0.487649762, -0.308054708), 58.0,
    ),
)


G1_INSPIRE_CFG = G1_CYLINDER_CFG.copy()
G1_INSPIRE_CFG.spawn = G1_INSPIRE_CFG.spawn.replace(
    asset_path=G1_INSPIRE_URDF,
    fix_base=True,
    merge_fixed_joints=False,
)
G1_INSPIRE_CFG.actuators["hands"] = ImplicitActuatorCfg(
    joint_names_expr=list(G1_INSPIRE_HAND_JOINTS),
    effort_limit_sim=1.0,
    velocity_limit_sim=0.5,
    stiffness=2.0,
    damping=0.2,
)
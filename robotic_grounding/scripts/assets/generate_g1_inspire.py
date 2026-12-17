"""Generate the bundled G1 Inspire URDF from the G1 and RH56-DFX URDFs."""

import argparse
import math
import os
import xml.etree.ElementTree as ET
from pathlib import Path

_URDF_DIR = (
    Path(__file__).resolve().parents[2]
    / "source/robotic_grounding/robotic_grounding/assets/urdfs/g1"
)
_BODY_URDF = _URDF_DIR / "main_with_hand.urdf"
_OUTPUT_URDF = _URDF_DIR / "main_with_inspire.urdf"
_HAND_MOUNT_RPY = {"left": (0, 0, math.pi / 2), "right": (math.pi, 0, -math.pi / 2)}


def _remove_branch(robot: ET.Element, link_name: str) -> None:
    for joint in robot.findall("joint"):
        if joint.find("parent").attrib["link"] == link_name:
            _remove_branch(robot, joint.find("child").attrib["link"])
            robot.remove(joint)
    robot.remove(robot.find(f"link[@name='{link_name}']"))


def _resolve_meshes(robot: ET.Element, source: Path, destination: Path) -> None:
    for mesh in robot.iter("mesh"):
        target = (source.parent / mesh.attrib["filename"]).resolve(strict=True)
        mesh.set("filename", os.path.relpath(target, destination.parent.resolve()))


def _active_joints(robot: ET.Element) -> set[str]:
    return {
        joint.attrib["name"] for joint in robot.findall("joint")
        if joint.attrib["type"] != "fixed" and joint.find("mimic") is None
    }


def _validate_model(robot: ET.Element, hand_joints: set[str]) -> None:
    joints = robot.findall("joint")
    links = robot.findall("link")
    if len({joint.attrib["name"] for joint in joints}) != len(joints) or len(
        {link.attrib["name"] for link in links}
    ) != len(links):
        raise ValueError("The staged G1 model contains duplicate joint or link names")
    if len(_active_joints(robot)) != 41:
        raise ValueError("Expected 29 body joints and 12 active RH56-DFX joints")
    mimics = list(robot.iter("mimic"))
    if len(mimics) != 12 or any(mimic.attrib["joint"] not in hand_joints for mimic in mimics):
        raise ValueError("Expected 12 passive joints coupled to RH56-DFX actuators")


def generate_urdf(output: Path) -> Path:
    """Replace the G1's Dex3 hand branches with the bundled RH56-DFX hands."""
    robot = ET.parse(_BODY_URDF).getroot()
    robot.set("name", "g1_inspire_rh56dfx")
    for side in _HAND_MOUNT_RPY:
        old_mount = robot.find(f"joint[@name='{side}_hand_palm_joint']")
        _remove_branch(robot, old_mount.find("child").attrib["link"])
        robot.remove(old_mount)
    _resolve_meshes(robot, _BODY_URDF, output)

    hand_joints = set()
    for side, rpy in _HAND_MOUNT_RPY.items():
        source = _URDF_DIR / f"inspire_rh56_{side}.urdf"
        hand = ET.parse(source).getroot()
        _resolve_meshes(hand, source, output)
        prefix = side[0].upper()
        active = _active_joints(hand)
        if len(active) != 6 or not all(name.startswith(f"{prefix}_") for name in active):
            raise ValueError(f"Unexpected {side} RH56-DFX joints: {sorted(active)}")
        hand_joints.update(active)
        robot.extend(hand)
        mount = ET.SubElement(robot, "joint", name=f"{side}_rh56_mount", type="fixed")
        ET.SubElement(mount, "parent", link=f"{side}_wrist_yaw_link")
        ET.SubElement(mount, "child", link=f"{prefix}_hand_base_link")
        ET.SubElement(mount, "origin", xyz="0.054 0 0", rpy=" ".join(map(str, rpy)))

    _validate_model(robot, hand_joints)
    output.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(robot, space="  ")
    ET.ElementTree(robot).write(output, encoding="utf-8", xml_declaration=True)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=_OUTPUT_URDF)
    args = parser.parse_args()
    print(generate_urdf(args.output))
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Newton joint-position-target API shim.

Newton 1.2.x stores position targets in DOF layout as ``joint_target_pos``. Newton 1.5 and later
store them as ``joint_target_q`` in coordinate layout (builder buffers are always coordinate-sized).
Models built with Newton 1.5 through 1.7 keep a DOF-shaped array unless
``newton.use_coord_layout_targets`` is set; Newton 1.8 always uses the coordinate layout.

Embodiment and runtime code keeps DOF-shaped target arrays. Writes into a model or control target
array go through :func:`scatter_dof_targets` using the per-model index map from :func:`target_map_for`.
"""

from __future__ import annotations

import re
import weakref
from dataclasses import dataclass

import newton
import numpy as np
import warp as wp


def _parse_version(version: str) -> tuple[int, int]:
    parts = [int(part) for part in re.findall(r"\d+", version)[:2]]
    return parts[0], parts[1]


NEWTON_VERSION = _parse_version(newton.__version__)


def joint_target_attr() -> str:
    """Attribute name of the position-target array on Model and Control."""
    return "joint_target_q" if NEWTON_VERSION >= (1, 5) else "joint_target_pos"


def coord_targets_enabled() -> bool:
    """True when the model's position-target array is indexed by coordinate (``joint_q``) layout."""
    if NEWTON_VERSION < (1, 5):
        return False
    if NEWTON_VERSION >= (1, 8):
        return True
    return bool(getattr(newton, "use_coord_layout_targets", False))


def _is_coord_joint_target_type(joint_type) -> bool:
    return joint_type in (newton.JointType.BALL, newton.JointType.FREE, newton.JointType.DISTANCE)


def dof_joint_targets(builder: newton.ModelBuilder) -> list[float]:
    """DOF-shaped position-target defaults accumulated on a builder."""
    if NEWTON_VERSION < (1, 5):
        return list(builder.joint_target_pos)
    values: list[float] = []
    for joint, joint_type in enumerate(builder.joint_type):
        if joint_type == newton.JointType.FIXED:
            continue
        lin, ang = builder.joint_dof_dim[joint]
        if _is_coord_joint_target_type(joint_type):
            values.extend([0.0] * (lin + ang))
            continue
        q_start = builder.joint_q_start[joint]
        values.extend(builder.joint_target_q[q_start : q_start + lin + ang])
    return values


def write_builder_joint_targets(builder: newton.ModelBuilder, joint: int, values) -> None:
    """Write one DOF-shaped position-target default per DOF of ``joint`` on a builder."""
    values = [float(value) for value in values]
    if NEWTON_VERSION < (1, 5):
        qd_start = builder.joint_qd_start[joint]
        for k, value in enumerate(values):
            builder.joint_target_pos[qd_start + k] = value
        return
    joint_type = builder.joint_type[joint]
    q_start = builder.joint_q_start[joint]
    if joint_type == newton.JointType.BALL:
        if any(value != 0.0 for value in values):
            raise ValueError(
                f"nonzero ball-joint position target defaults are not supported: {builder.joint_label[joint]!r}"
            )
        # Zero rotvec defaults are the identity quaternion in xyzw order.
        builder.joint_target_q[q_start : q_start + 4] = [0.0, 0.0, 0.0, 1.0]
        return
    if _is_coord_joint_target_type(joint_type):
        raise ValueError(f"position target defaults are not defined for {joint_type} joints")
    for k, value in enumerate(values):
        builder.joint_target_q[q_start + k] = value


@dataclass(frozen=True)
class TargetMap:
    """DOF-to-target index map for one model and world count."""

    world_count: int
    dofs_per_world: int
    targets_per_world: int
    dof_to_target_host: np.ndarray  # int32 [dofs_per_world], -1 when a DOF has no scalar target
    dof_to_target: wp.array  # same map on device

    def target_ids(self, dof_ids) -> np.ndarray:
        """Per-world target index for each scalar DOF in ``dof_ids``."""
        ids = self.dof_to_target_host[np.asarray(dof_ids, dtype=np.int64)]
        if np.any(ids < 0):
            raise ValueError("selected DOFs do not have a scalar position target")
        return ids.astype(np.int32)


_TARGET_MAP_CACHE: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _host(array) -> np.ndarray:
    return np.asarray(array.numpy() if hasattr(array, "numpy") else array)


def target_map_for(model, world_count: int) -> TargetMap:
    """Build (and cache per model) the DOF-to-target index map for ``world_count`` worlds."""
    per_model = _TARGET_MAP_CACHE.setdefault(model, {})
    cached = per_model.get(world_count)
    if cached is not None:
        return cached

    dofs_per_world = model.joint_dof_count // world_count
    if not coord_targets_enabled():
        host = np.arange(dofs_per_world, dtype=np.int32)
        targets_per_world = dofs_per_world
    else:
        targets_per_world = model.joint_coord_count // world_count
        joints_per_world = model.joint_count // world_count
        q_start = _host(model.joint_q_start).astype(np.int64)
        qd_start = _host(model.joint_qd_start).astype(np.int64)
        host = np.full(dofs_per_world, -1, dtype=np.int32)
        for joint in range(joints_per_world):
            coord_count = q_start[joint + 1] - q_start[joint]
            dof_count = qd_start[joint + 1] - qd_start[joint]
            if coord_count == 1 and dof_count == 1:
                host[qd_start[joint]] = q_start[joint]

    target_map = TargetMap(
        world_count=world_count,
        dofs_per_world=dofs_per_world,
        targets_per_world=targets_per_world,
        dof_to_target_host=host,
        dof_to_target=wp.array(host, dtype=wp.int32, device=model.device),
    )
    per_model[world_count] = target_map
    return target_map


def model_dof_targets(model, world_count: int) -> np.ndarray:
    """DOF-shaped target defaults for world 0, read from the model's target array."""
    target_map = target_map_for(model, world_count)
    targets = _host(getattr(model, joint_target_attr())).astype(np.float32)
    dof_targets = np.zeros(target_map.dofs_per_world, dtype=np.float32)
    scalar = target_map.dof_to_target_host >= 0
    dof_targets[scalar] = targets[target_map.dof_to_target_host[scalar]]
    return dof_targets


@wp.kernel
def _scatter_dof_targets(
    src: wp.array(dtype=wp.float32),
    dof_to_target: wp.array(dtype=wp.int32),
    dofs_per_world: int,
    targets_per_world: int,
    dst: wp.array(dtype=wp.float32),
) -> None:
    world, dof = wp.tid()
    target = dof_to_target[dof]
    if target >= 0:
        dst[world * targets_per_world + target] = src[world * dofs_per_world + dof]


def scatter_dof_targets(dst: wp.array, src: wp.array, target_map: TargetMap) -> None:
    """Write DOF-shaped ``src`` into the model/control target array ``dst`` (graph-safe)."""
    wp.launch(
        _scatter_dof_targets,
        dim=(target_map.world_count, target_map.dofs_per_world),
        inputs=[src, target_map.dof_to_target, target_map.dofs_per_world, target_map.targets_per_world],
        outputs=[dst],
    )


def control_target_array(control) -> wp.array:
    """Position-target array on a Control object."""
    return getattr(control, joint_target_attr())

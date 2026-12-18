"""FlashCHORD XPU source rollout capture and export."""

from __future__ import annotations

import json
import logging
from contextlib import AbstractContextManager, nullcontext
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from groot_finetune.contracts import EmbodimentContract
from groot_finetune.source_rollout import (
    summarize_trajectory_diversity,
    validate_terminal_action_target,
)


def collect_timeout_rollouts(
    snapshot: Callable[[], tuple[np.ndarray, np.ndarray]],
    step: Callable[[], tuple[np.ndarray, np.ndarray]],
    *,
    num_steps: int,
) -> dict[str, np.ndarray]:
    """Collect one attempt per world; snapshot state before applying each action.

    ``step`` returns the absolute target issued to the controller and a boolean
    timeout mask for that transition. The caller must disable other terminations.
    """
    if num_steps < 1:
        raise ValueError("num_steps must be positive")
    states, actions, poses = [], [], []
    lengths = None
    for frame in range(num_steps):
        state, pose = (np.array(value, dtype=np.float32, copy=True) for value in snapshot())
        target, timeout = step()
        target = np.array(target, dtype=np.float32, copy=True)
        timeout = np.asarray(timeout, dtype=bool)
        if (
            state.ndim != 2 or not state.size or target.shape != state.shape
            or pose.ndim != 3 or pose.shape[0] != state.shape[0] or pose.shape[2] != 7
            or timeout.shape != (state.shape[0],)
        ):
            raise ValueError("incompatible joint, target, object pose, or timeout batch shape")
        if lengths is None:
            lengths = np.zeros(state.shape[0], dtype=np.int64)
        lengths[(lengths == 0) & timeout] = frame + 1
        states.append(state)
        actions.append(target)
        poses.append(pose)
        completed = int(np.count_nonzero(lengths))
        if frame == 0 or (frame + 1) % 100 == 0 or completed == len(lengths):
            logging.getLogger(__name__).info(
                "step=%d/%d timeout_eligible=%d/%d", frame + 1, num_steps, completed, len(lengths)
            )
        if completed == len(lengths):
            break
    completed = int(np.count_nonzero(lengths))
    if completed != len(lengths):
        raise RuntimeError(f"only {completed}/{len(lengths)} environments completed within {num_steps} steps")
    return {
        "joint_pos": np.stack(states, axis=1),
        "action_target": np.stack(actions, axis=1),
        "object_pose": np.stack(poses, axis=1),
        "episode_lengths": lengths,
    }


RESET_NOISE_OPTIONS = (
    "reset_arm_noise_rad", "reset_finger_noise_rad", "reset_object_xy_noise_m", "reset_object_yaw_noise_rad",
)


def perturb_reset_coordinates(
    coordinates: np.ndarray,
    *,
    seed: int,
    joints: tuple[tuple[np.ndarray, np.ndarray, np.ndarray, float], ...],
    object_ids: np.ndarray,
    xy_noise: float,
    yaw_noise: float,
) -> np.ndarray:
    """Perturb absolute joint coordinates and XYZW rigid root poses after reset."""
    rng = np.random.default_rng(seed)
    result = coordinates.copy()
    for indices, lower, upper, amount in joints:
        if amount:
            result[indices] = np.clip(result[indices] + rng.uniform(-amount, amount, indices.shape), lower, upper)
    pose = result[object_ids]
    if xy_noise:
        pose[..., :2] += rng.uniform(-xy_noise, xy_noise, pose[..., :2].shape)
    if yaw_noise:
        half_yaw = 0.5 * rng.uniform(-yaw_noise, yaw_noise, pose.shape[:-1])
        cosine, sine = np.cos(half_yaw), np.sin(half_yaw)
        qx, qy, qz, qw = np.moveaxis(pose[..., 3:7].copy(), -1, 0)
        pose[..., 3:7] = np.stack((cosine*qx - sine*qy, cosine*qy + sine*qx,
                                  cosine*qz + sine*qw, cosine*qw - sine*qz), axis=-1)
    result[object_ids] = pose
    return result


def collect_flash_chord_timeout_rollouts(
    env: Any,
    policy: Callable[[Any], Any],
    *,
    joint_q_ids: np.ndarray,
    applied_target: Any,
    target_ids: np.ndarray,
    object_body_ids: np.ndarray,
    world_origins: np.ndarray,
    num_steps: int,
    trace_first: Callable[[str], AbstractContextManager] = nullcontext,
    after_reset: Callable[[], None] | None = None,
) -> dict[str, np.ndarray]:
    """Capture FlashCHORD's frame-zero, timeout-only rollout in replay coordinates.

    Indices are absolute, shaped (world, ordered joint or object), and resolved
    by the caller against the embodiment contract. The policy returns a Warp
    action array for the given Warp observation.
    """
    if env.config.auto_reset:
        raise ValueError("FlashCHORD source collection requires auto_reset=False")
    with trace_first("collection reset"):
        env.reset(frame_id=0)
        if after_reset is not None:
            after_reset()
    observation = env.observation
    first_step = True

    def snapshot() -> tuple[np.ndarray, np.ndarray]:
        state = env.state_0.joint_q.numpy()[joint_q_ids]
        pose = env.state_0.body_q.numpy()[object_body_ids][..., [0, 1, 2, 6, 3, 4, 5]]
        pose[..., :3] -= world_origins[:, None, :]
        return state, pose

    def step() -> tuple[np.ndarray, np.ndarray]:
        nonlocal first_step, observation
        trace = trace_first if first_step else nullcontext
        with trace("policy inference"):
            action = policy(observation)
        with trace("physics step"):
            observation, _, terminated, timeout = env.step(action)
        first_step = False
        if np.any(terminated.numpy()):
            raise ValueError("FlashCHORD source rollout encountered a non-timeout termination")
        target = applied_target.numpy()[target_ids]
        return target, timeout.numpy()

    return collect_timeout_rollouts(snapshot, step, num_steps=num_steps)


def write_flash_chord_timeout_export(
    output: Path,
    rollout: dict[str, np.ndarray],
    contract: EmbodimentContract,
    object_names: tuple[str, ...],
    provenance: dict[str, Any],
    *,
    replace_export: bool = False,
) -> None:
    """Write completed timeout-only attempts in the existing joint-rollout format."""
    states, actions, poses, lengths = (
        rollout[key] for key in ("joint_pos", "action_target", "object_pose", "episode_lengths")
    )
    if (
        states.ndim != 3 or states.shape[2] != contract.action_dim
        or actions.shape != states.shape
        or poses.shape != (*states.shape[:2], len(object_names), 7)
        or lengths.shape != (states.shape[0],) or not lengths.size
        or np.any(lengths < 2) or np.any(lengths > states.shape[1])
    ):
        raise ValueError("episode arrays or lengths do not match the rollout contract")
    if "timeout" not in contract.source_terminations:
        raise ValueError("the embodiment contract does not allow timeout termination")
    count = len(lengths)
    terminal_steps = [
        validate_terminal_action_target(actions[index, :length])
        for index, length in enumerate(lengths)
    ]
    horizons = np.unique(lengths)
    if len(horizons) != 1:
        raise ValueError(f"timeout episodes must have one uniform horizon, got {horizons.tolist()}")
    horizon = int(horizons[0])
    diversity = summarize_trajectory_diversity(
        states[:, :horizon], actions[:, :horizon], poses[:, :horizon]
    )
    manifest = {
        **provenance,
        "format": "joint_rollout",
        "schema_version": 1,
        "embodiment_contract": contract.contract_id,
        "embodiment_contract_sha256": contract.sha256,
        "fps": float(contract.fps),
        "joint_names": list(contract.joint_names),
        "object_names": list(object_names),
        "num_envs": count,
        "episode_count": count,
        "source_successful_episode_count": count,
        "source_unsuccessful_episode_count": 0,
        "termination_reasons": {"timeout": count},
        "timeout_termination": "timeout",
        "episode_lengths": lengths.tolist(),
        "source_success_criterion": "timeout.time_out=True",
        "action_target_source": "flash_chord.control.position_target.final_substep",
        "successful_trajectory_diversity": diversity,
    }
    manifest_json = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    output.mkdir(parents=True, exist_ok=replace_export)
    if replace_export:
        for episode in output.glob("episode_*.npz"):
            episode.unlink()
        (output / "manifest.json").unlink(missing_ok=True)
    for index, terminal_step in enumerate(terminal_steps):
        np.savez_compressed(
            output / f"episode_{index:06d}.npz",
            joint_pos=states[index, :horizon],
            action_target=actions[index, :horizon],
            object_pose=poses[index, :horizon],
            source_success=np.asarray(True),
            termination_reasons=np.asarray(["timeout"]),
            terminal_action_step_l2=np.asarray(terminal_step),
            env_idx=np.asarray(index, dtype=np.int64),
        )
    (output / "manifest.json").write_text(manifest_json, encoding="utf-8")

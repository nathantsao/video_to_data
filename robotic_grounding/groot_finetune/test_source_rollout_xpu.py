"""Regression tests for FlashCHORD XPU source rollouts."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from groot_finetune.contracts import VEGA_SHARPA_JOINT
from groot_finetune.replay_export import load_replay_export
from groot_finetune.source_rollout_xpu import (
    collect_flash_chord_timeout_rollouts,
    collect_timeout_rollouts,
    perturb_reset_coordinates,
    write_flash_chord_timeout_export,
)


def test_reset_noise_is_seeded_clipped_and_does_not_change_the_reference():
    reference = np.asarray([0., 0., 0., 1., 0., 0., 0., 1.], dtype=np.float32)
    options = dict(seed=41, joints=((np.asarray([[0]]), np.asarray([[0.]]), np.asarray([[0.]]), 0.5),),
                   object_ids=np.arange(1, 8).reshape(1, 1, 7), xy_noise=0.2, yaw_noise=0.3)
    actual = perturb_reset_coordinates(reference, **options)
    np.testing.assert_array_equal(actual, perturb_reset_coordinates(reference, **options))
    np.testing.assert_array_equal(reference, [0., 0., 0., 1., 0., 0., 0., 1.])
    assert actual[0] == 0.0 and actual[3] == 1.0
    assert 0 < np.max(np.abs(actual[1:3])) <= 0.2
    np.testing.assert_allclose(np.linalg.norm(actual[4:]), 1.0)
    assert 0 < abs(2 * np.arctan2(actual[6], actual[7])) <= 0.3


def test_timeout_rollout_records_pre_step_state_and_first_timeout():
    state = np.zeros((3, 1), dtype=np.float32)
    pose = np.zeros((3, 1, 7), dtype=np.float32)

    def step():
        state[:] += 1
        return state + 10, state[:, 0] == [1, 3, 5]

    with pytest.raises(RuntimeError, match="2/3 environments completed"):
        collect_timeout_rollouts(lambda: (state, pose), step, num_steps=3)
    state.fill(0)
    result = collect_timeout_rollouts(lambda: (state, pose), step, num_steps=6)
    np.testing.assert_array_equal(result["episode_lengths"], [1, 3, 5])
    np.testing.assert_array_equal(result["joint_pos"][1, :3, 0], [0, 1, 2])
    np.testing.assert_array_equal(result["action_target"][1, :3, 0], [11, 12, 13])


def test_flash_chord_timeout_export_loads_in_existing_replay(tmp_path):
    contract = VEGA_SHARPA_JOINT
    states = np.zeros((2, 3, contract.action_dim), dtype=np.float32)
    poses = np.zeros((2, 3, 1, 7), dtype=np.float32)
    poses[..., 3] = 1.0
    rollout = {
        "joint_pos": states,
        "action_target": states + 1,
        "object_pose": poses,
        "episode_lengths": np.asarray([3, 3]),
    }
    output = tmp_path / "export"
    write_flash_chord_timeout_export(output, rollout, contract, ("box",), {"seed": 41})
    export = load_replay_export(output, contract, ("box",))
    assert export.source_successful_episode_count == 2
    assert export.manifest["successful_trajectory_diversity"]["horizon"] == 3
    np.testing.assert_array_equal(export.episodes[0].action_target, rollout["action_target"][0])


def test_flash_chord_capture_reorders_joints_and_localizes_object_pose():
    joint_q = np.asarray([3.0, 7.0], dtype=np.float32)
    body_q = np.asarray([[11.0, 22.0, 33.0, 0.1, 0.2, 0.3, 0.9]], dtype=np.float32)
    targets = np.asarray([5.0, 9.0], dtype=np.float32)
    resets = []

    def step(action):
        assert action == "policy-action"
        joint_q[:] += 1
        return "observation", None, SimpleNamespace(numpy=lambda: [0]), SimpleNamespace(numpy=lambda: [1])

    env = SimpleNamespace(
        config=SimpleNamespace(auto_reset=False),
        action=SimpleNamespace(joint_target=SimpleNamespace(numpy=lambda: targets)),
        state_0=SimpleNamespace(
            joint_q=SimpleNamespace(numpy=lambda: joint_q),
            body_q=SimpleNamespace(numpy=lambda: body_q),
        ),
        observation="observation",
        reset=lambda *, frame_id: resets.append(frame_id),
        step=step,
    )
    rollout = collect_flash_chord_timeout_rollouts(
        env,
        lambda observation: "policy-action",
        joint_q_ids=np.asarray([[1, 0]]),
        applied_target=SimpleNamespace(numpy=lambda: targets),
        target_ids=np.asarray([[1, 0]]),
        object_body_ids=np.asarray([[0]]),
        world_origins=np.asarray([[10.0, 20.0, 30.0]]),
        num_steps=2,
    )
    assert resets == [0]
    np.testing.assert_array_equal(rollout["joint_pos"], [[[7.0, 3.0]]])
    np.testing.assert_array_equal(rollout["action_target"], [[[9.0, 5.0]]])
    np.testing.assert_allclose(rollout["object_pose"], [[[[1.0, 2.0, 3.0, 0.9, 0.1, 0.2, 0.3]]]])

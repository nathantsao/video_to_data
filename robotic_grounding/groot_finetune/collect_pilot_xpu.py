"""Run the camera-free Vega source collection pilot from a FlashCHORD checkpoint."""

from __future__ import annotations

import argparse
import faulthandler
import hashlib
import logging
from math import isfinite
from contextlib import contextmanager, nullcontext
from time import perf_counter
from dataclasses import replace
from pathlib import Path

import numpy as np

from groot_finetune.contracts import VEGA_SHARPA_JOINT, load_embodiment_contract
from groot_finetune.source_rollout_xpu import (
    RESET_NOISE_OPTIONS,
    collect_flash_chord_timeout_rollouts,
    perturb_reset_coordinates,
    write_flash_chord_timeout_export,
)


def _world_indices(local_indices: tuple[int, ...], total: int, worlds: int) -> np.ndarray:
    width, remainder = divmod(total, worlds)
    if remainder or any(index < 0 or index >= width for index in local_indices):
        raise ValueError(f"cannot replicate indices {local_indices} across {worlds} worlds of {total} entries")
    return np.arange(worlds)[:, None] * width + np.asarray(local_indices, dtype=np.int64)


def run(args: argparse.Namespace) -> None:
    import newton
    import torch
    import warp as wp
    from omegaconf import OmegaConf

    from flash_chord.configuration import instantiate_typed
    from flash_chord.embodiments.base import Embodiment
    from flash_chord.envs.rl import RLEnv, RLEnvConfig
    from flash_chord.lifecycle.termination import ThresholdTerminationTermConfig, TrackingTerminationConfig
    from flash_chord.newton_compat import control_target_array
    from flash_chord.runtime.torch_interop import from_torch, to_torch
    from flash_chord.scene.collision import CollisionPolicy
    from flash_chord.scene.setup import setup_scene
    from flash_chord.training.checkpoint_metadata import (
        checkpoint_config,
        checkpoint_policy_schema,
        policy_schema,
        validate_policy_schema,
    )
    from flash_chord.training.ppo_xpu.checkpoint import load_checkpoint_for_inference, read_checkpoint_metadata
    from flash_chord.training.ppo_xpu.config import TrainingConfig
    from flash_chord.training.ppo_xpu.evaluation import EvaluationConfig, policy_action
    from flash_chord.training.ppo_xpu.learner import create_learner
    from flash_chord.training.torch_environment import WarpTorchRLEnv

    metadata = read_checkpoint_metadata(args.checkpoint)
    cfg = OmegaConf.create(checkpoint_config(metadata))
    contract = load_embodiment_contract(args.contract)
    noise = {name: getattr(args, name) for name in RESET_NOISE_OPTIONS}
    if any(not isfinite(value) or value < 0 for value in noise.values()):
        raise ValueError("reset noise bounds must be finite and non-negative")
    training = replace(
        instantiate_typed(cfg.training, TrainingConfig),
        world_count=args.pilot_attempts,
        curriculum=None,
        seed=args.seed,
    )
    disabled = ThresholdTerminationTermConfig(threshold=0.0, enabled=False)
    termination = TrackingTerminationConfig(
        wrist_position=disabled, wrist_orientation=disabled,
        object_position=disabled, object_orientation=disabled,
    )
    cfg.env.voc.max_force = 0.0
    cfg.env.voc.max_torque = 0.0
    cfg.env.reset.seed = args.seed
    cfg.env.reset.always_reset_to_first_frame = True
    cfg.env.reset.voc_decay_steps = 0
    env_config = replace(
        instantiate_typed(cfg.env, RLEnvConfig),
        termination=termination,
        auto_reset=False,
        voc_scale=0.0,
    )
    if float(env_config.sim.fps) != float(contract.fps):
        raise ValueError("checkpoint control rate does not match the embodiment contract")

    @contextmanager
    def trace(label):
        if not args.trace_first_step:
            yield
            return
        logger = logging.getLogger(__name__)
        logger.info("Starting %s", label)
        start = perf_counter()
        yield
        if label == "policy inference":
            torch.xpu.synchronize(adapter.device)
        wp.synchronize_device(training.device)
        logger.info("Finished %s in %.3f s", label, perf_counter() - start)

    with wp.ScopedDevice(training.device):
        setup = setup_scene(
            parquet=args.motion_file,
            control_fps=env_config.sim.fps,
            motion_speed=cfg.task.motion_speed,
            embodiment=instantiate_typed(cfg.embodiment, Embodiment),
            collision=instantiate_typed(cfg.collision, CollisionPolicy),
            world_count=args.pilot_attempts,
            include_support=cfg.scene.support,
            decompose_objects=cfg.scene.decompose_objects,
            object_scale_min=1.0,
            object_scale_max=1.0,
            contact_friction=cfg.scene.get("contact_friction", 1.0),
            object_free_joint_damping=cfg.scene.get("object_free_joint_damping", 0.0),
            source_frame_playback=bool(cfg.task.get("source_frame_playback", False)),
            motion_start_frame=int(cfg.task.get("motion_start_frame", 0)),
            motion_end_frame=int(cfg.task.get("motion_end_frame", -1)),
        )
        scene = setup.scene
        env = RLEnv(scene, setup.reference, config=env_config)
        validate_policy_schema(checkpoint_policy_schema(metadata), policy_schema(env.action, env.observation_strategy))
        with trace("initial reset"):
            env.reset(frame_id=0)
        with trace("physics graph capture"):
            env.capture_step()
        adapter = WarpTorchRLEnv(env, publish_diagnostics=False, publish_step_metrics=False)
        with trace("checkpoint restore"):
            learner, _ = load_checkpoint_for_inference(args.checkpoint, create_learner(adapter, training))
        evaluation = EvaluationConfig(checkpoint=str(args.checkpoint))

        def act(observation):
            tensor = to_torch(observation, (adapter.world_count, adapter.observation_dim))
            return from_torch(policy_action(learner, tensor, training, evaluation).reshape(-1), dtype=wp.float32)

        selection = env.action.selection
        order = tuple(selection.names.index(name) for name in contract.joint_names)
        worlds = scene.world_count
        model = scene.model
        if any(binding.articulations for binding in scene.objects):
            raise ValueError("source collection supports rigid scene objects only")
        target_map = env.action.target_map
        local_target_ids = target_map.target_ids([selection.dof_ids[index] for index in order])

        def perturb_reset() -> None:
            lower = model.joint_limit_lower.numpy()
            upper = model.joint_limit_upper.numpy()
            groups = []
            for group in ("arm", "finger"):
                group_indices = [selection.names.index(name) for name in contract.reset_joint_groups[group]]
                positions = _world_indices(tuple(selection.q_ids[index] for index in group_indices), model.joint_coord_count, worlds)
                dofs = _world_indices(tuple(selection.dof_ids[index] for index in group_indices), model.joint_dof_count, worlds)
                groups.append((positions, lower[dofs], upper[dofs], noise[f"reset_{group}_noise_rad"]))
            roots = _world_indices(
                tuple(index for binding in scene.objects for index in binding.root.free_q_ids),
                model.joint_coord_count, worlds,
            ).reshape(worlds, len(scene.objects), 7)
            state = env.state_0
            state.joint_q.assign(perturb_reset_coordinates(
                state.joint_q.numpy(), seed=args.seed, joints=tuple(groups), object_ids=roots,
                xy_noise=noise["reset_object_xy_noise_m"], yaw_noise=noise["reset_object_yaw_noise_rad"],
            ))
            newton.eval_fk(model, state.joint_q, state.joint_qd, state)
            env.observation_strategy.compute(state)

        rollout = collect_flash_chord_timeout_rollouts(
            env, act,
            joint_q_ids=_world_indices(tuple(selection.q_ids[index] for index in order), model.joint_coord_count, worlds),
            applied_target=control_target_array(env.control),
            target_ids=_world_indices(tuple(local_target_ids), target_map.targets_per_world * worlds, worlds),
            object_body_ids=_world_indices(tuple(binding.root.body_id for binding in scene.objects), model.body_count, worlds),
            world_origins=np.zeros((worlds, 3), dtype=np.float32),
            num_steps=args.collection_max_steps,
            trace_first=trace if args.trace_first_step else nullcontext,
            after_reset=perturb_reset if any(noise.values()) else None,
        )

    with args.checkpoint.open("rb") as checkpoint:
        checkpoint_sha256 = hashlib.file_digest(checkpoint, "sha256").hexdigest()
    write_flash_chord_timeout_export(
        args.export_dir, rollout, contract, tuple(binding.name for binding in scene.objects),
        {
            "source_task": contract.source_task,
            "motion_file": str(args.motion_file),
            "seed": args.seed,
            "checkpoint": args.checkpoint.name,
            "checkpoint_sha256": checkpoint_sha256,
            "policy_runtime": "flash_chord_torch_xpu",
            "initial_condition_noise": {
                "distribution": "independent_uniform_symmetric",
                "seed": args.seed,
                **noise,
                "reference_trajectory_perturbed": False,
                "policy_action_noise_added": False,
            },
        },
        replace_export=args.replace_export,
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--motion-file", required=True, type=Path)
    parser.add_argument("--contract", default=VEGA_SHARPA_JOINT.contract_id)
    parser.add_argument("--export-dir", required=True, type=Path)
    parser.add_argument("--replace-export", action="store_true")
    parser.add_argument("--pilot-attempts", type=int, default=32)
    parser.add_argument("--collection-max-steps", type=int, required=True)
    parser.add_argument("--seed", type=int, default=41)
    for name in RESET_NOISE_OPTIONS:
        parser.add_argument("--" + name.replace("_", "-"), type=float, default=0.0)
    parser.add_argument("--trace-first-step", action="store_true", help="time synchronized first-step phases")
    args = parser.parse_args()
    if args.pilot_attempts < 1 or args.collection_max_steps < 1:
        parser.error("--pilot-attempts and --collection-max-steps must be positive")
    if args.trace_first_step:
        faulthandler.dump_traceback_later(30, repeat=True)
    try:
        run(args)
    finally:
        if args.trace_first_step:
            faulthandler.cancel_dump_traceback_later()


if __name__ == "__main__":
    main()
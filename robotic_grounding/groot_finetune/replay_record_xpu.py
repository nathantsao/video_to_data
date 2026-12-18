"""Record calibrated Vega RGB from saved FlashCHORD states, without physics steps."""

from __future__ import annotations

import argparse
import json
import math
from contextlib import contextmanager
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from groot_finetune.contracts import VEGA_SHARPA_JOINT, load_embodiment_contract
from groot_finetune.replay_export import load_replay_export
from groot_finetune.task_profile import load_task_profile
from robotic_grounding.rendering.dr.mujoco_events import FilamentReplayMaterials
from robotic_grounding.tasks.scene_utils.visual_dr_xpu import ReplayVisualEvents, material_targets


def add_environment_light(spec, environment_map: Path) -> None:
    import mujoco as mj

    environment_map = environment_map.resolve(strict=True)
    ktx = environment_map.suffix.lower() == ".ktx"
    texture_type = mj.mjtTexture.mjTEXTURE_2D if ktx else mj.mjtTexture.mjTEXTURE_CUBE
    spec.add_texture(name="replay_environment", type=texture_type, file=str(environment_map))
    spec.worldbody.add_light(name="replay_environment", type=mj.mjtLightType.mjLIGHT_IMAGE,
                             texture="replay_environment", intensity=30000.0)
    spec.visual.headlight.active = False


@contextmanager
def replay_cameras(model, cameras, width, height, *, filament: bool, lighting: ReplayVisualEvents | None = None,
                   materials: tuple[FilamentReplayMaterials, ...] = ()):
    import mujoco as mj

    if not filament:
        with mj.Renderer(model, height=height, width=width) as renderer:
            def render(data, slot=0):
                images = {}
                for camera in cameras:
                    renderer.update_scene(data, camera=camera)
                    images[camera] = renderer.render()
                return images

            yield render
        return

    from mujoco import mjrf
    from mujoco.rendering.filament.model_scene import ModelScene
    from mujoco.rendering.filament.renderer import Renderer, View

    import_module("mujoco.experimental.studio.window")
    renderers = [Renderer(mjrf.Context(mjrf.ContextConfig(
        graphics_api=mjrf.GraphicsApi.GRAPHICS_API_VULKAN,
    ))) for _ in range(len(materials) or 1)]
    render_scenes = [renderer.scene("replay") for renderer in renderers]
    scenes = [ModelScene(renderer.context, model, scene)
              for renderer, scene in zip(renderers, render_scenes, strict=True)]
    if lighting is not None:
        for material, renderer, render_scene, scene in zip(materials, renderers, render_scenes, scenes, strict=True):
            material.start(renderer.context, render_scene, scene, model)
        lighting.start([renderer.context for renderer in renderers], render_scenes, model, materials)
    fixed_cameras = {}
    for name in cameras:
        camera = mj.MjvCamera()
        camera.type = mj.mjtCamera.mjCAMERA_FIXED
        camera.fixedcamid = model.camera(name).id
        fixed_cameras[name] = camera
    images = {name: np.empty((height, width, 3), dtype=np.uint8) for name in cameras}
    for renderer in renderers:
        for name, image in images.items():
            renderer.target(name, image)

    def render(data, slot=0):
        if lighting is not None:
            if slot == 0:
                lighting.advance()
            mj.mj_camlight(model, data)
        scenes[slot].update(data)
        if materials:
            materials[slot].apply(data)
        for name, camera in fixed_cameras.items():
            view = View(scene="replay", target=name, camera=mj.mjv_camera2GLCamera(model, data, camera))
            renderers[slot].render([view])
        return images

    yield render


def build_render_model(newton_model, calibration, environment_map: Path | None = None, *, randomized: bool = False):
    import mujoco as mj
    import newton

    spec = mj.MjSpec()
    spec.visual.global_.offwidth = calibration.CAMERA_RENDER_WIDTH
    spec.visual.global_.offheight = calibration.CAMERA_RENDER_HEIGHT
    if randomized:
        spec.visual.headlight.active = False
        spec.worldbody.add_light(name="replay_key", dir=(0, 0, -1), type=mj.mjtLightType.mjLIGHT_DIRECTIONAL,
                                 intensity=2200.0, castshadow=True)
    elif environment_map is None:
        spec.worldbody.add_light(pos=(0, 0, 3), dir=(0.2, 0.3, -1), type=mj.mjtLightType.mjLIGHT_DIRECTIONAL)
    else:
        add_environment_light(spec, environment_map)
    bodies = {}

    def body(index):
        if index < 0:
            return spec.worldbody
        if index not in bodies:
            bodies[index] = spec.worldbody.add_body(name=f"body_{index}", mocap=True)
        return bodies[index]

    types = {
        newton.GeoType.PLANE: mj.mjtGeom.mjGEOM_PLANE,
        newton.GeoType.SPHERE: mj.mjtGeom.mjGEOM_SPHERE,
        newton.GeoType.CAPSULE: mj.mjtGeom.mjGEOM_CAPSULE,
        newton.GeoType.CYLINDER: mj.mjtGeom.mjGEOM_CYLINDER,
        newton.GeoType.BOX: mj.mjtGeom.mjGEOM_BOX,
        newton.GeoType.ELLIPSOID: mj.mjtGeom.mjGEOM_ELLIPSOID,
        newton.GeoType.MESH: mj.mjtGeom.mjGEOM_MESH,
    }
    colors = newton_model.shape_color.numpy()
    ground = False
    for index, (flags, kind, owner, size, transform) in enumerate(zip(
        newton_model.shape_flags.numpy(), newton_model.shape_type.numpy(),
        newton_model.shape_body.numpy(), newton_model.shape_scale.numpy(),
        newton_model.shape_transform.numpy(), strict=True,
    )):
        if not flags & int(newton.ShapeFlags.VISIBLE) or flags & int(newton.ShapeFlags.SITE):
            continue
        if kind not in types:
            raise ValueError(f"unsupported visible geometry {kind} for shape {index}")
        params = dict(name=f"shape_{index}", type=types[kind], pos=transform[:3], quat=transform[[6, 3, 4, 5]],
                      size=size, rgba=(*colors[index], 1), contype=0, conaffinity=0)
        if kind == newton.GeoType.MESH:
            source = newton_model.shape_source[index]
            mesh = spec.add_mesh(name=f"mesh_{index}", scale=size,
                                 uservert=np.asarray(source.vertices).flatten(),
                                 userface=np.asarray(source.indices).flatten())
            params.update(meshname=mesh.name, size=(0, 0, 0))
        elif kind == newton.GeoType.PLANE:
            params["size"] = (0, 0, 0.1)
            if owner < 0 and randomized:
                params["name"] = "replay_ground"
                ground = True
        body(int(owner)).add_geom(**params)
    if randomized and not ground:
        spec.worldbody.add_geom(name="replay_ground", type=mj.mjtGeom.mjGEOM_PLANE, size=(0, 0, 0.1),
                                rgba=(0.5, 0.5, 0.5, 1), contype=0, conaffinity=0)

    mounts = (
        ("camera", "root", calibration.ego_cam_offset_in_base()),
        ("camera_right_wrist", "R_arm_l7", calibration.wrist_cam_offset_in_l7("right")),
        ("camera_left_wrist", "L_arm_l7", calibration.wrist_cam_offset_in_l7("left")),
    )
    aspect = calibration.CAMERA_RENDER_HEIGHT / calibration.CAMERA_RENDER_WIDTH
    fovy = math.degrees(2 * math.atan(aspect * 20.955 / (2 * calibration.pinhole_focal_length_mm())))
    for camera, link, (position, orientation) in mounts:
        matches = [index for index, name in enumerate(newton_model.body_label) if name.rsplit("/", 1)[-1] == link]
        if link == "root" and not matches:
            matches = [-1]
        if len(matches) != 1:
            raise ValueError(f"camera {camera} needs one body named {link!r}, got {matches}")
        qw, qx, qy, qz = orientation
        body(matches[0]).add_camera(name=camera, pos=position, quat=(-qx, qw, qz, -qy), fovy=fovy)
    model = spec.compile()
    model.vis.map.znear = 0.02 / model.stat.extent
    model.vis.map.zfar = 4.0 / model.stat.extent
    owners = np.asarray(list(bodies), dtype=np.int64)
    mocap_ids = np.asarray([model.body(f"body_{index}").mocapid[0] for index in owners])
    return model, owners, mocap_ids


@contextmanager
def _record_output(path: Path, *, replace: bool):
    import h5py

    if not replace:
        with h5py.File(path, "x") as output:
            yield output
        return

    with TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / path.name
        with h5py.File(temporary, "x") as output:
            yield output
        temporary.replace(path)


def record(args: argparse.Namespace) -> None:
    import mujoco as mj
    import newton
    import warp as wp
    from omegaconf import OmegaConf

    from flash_chord.configuration import instantiate_typed
    from flash_chord.embodiments.base import Embodiment
    from flash_chord.lifecycle.reset import reset_scene_to_frame
    from flash_chord.scene.collision import CollisionPolicy
    from flash_chord.scene.setup import setup_scene
    from flash_chord.training.checkpoint_metadata import checkpoint_config
    from flash_chord.training.ppo_xpu.checkpoint import read_checkpoint_metadata
    from robotic_grounding.assets import vega_camera_calib as calibration

    contract = load_embodiment_contract(args.contract)
    task_profile = load_task_profile(args.task_profile)
    if contract != VEGA_SHARPA_JOINT:
        raise ValueError("native replay currently supports the Vega Sharpa joint contract only")
    lighting = (ReplayVisualEvents(args.visual_assets, fps=contract.fps)
                if args.visual_assets is not None else None)
    cfg = OmegaConf.create(checkpoint_config(read_checkpoint_metadata(args.checkpoint)))
    with wp.ScopedDevice("cpu"):
        setup = setup_scene(
            parquet=args.motion_file, control_fps=contract.fps, motion_speed=cfg.task.motion_speed,
            embodiment=instantiate_typed(cfg.embodiment, Embodiment),
            collision=instantiate_typed(cfg.collision, CollisionPolicy), world_count=1,
            include_support=cfg.scene.support, decompose_objects=False,
            source_frame_playback=bool(cfg.task.get("source_frame_playback", False)),
            motion_start_frame=int(cfg.task.get("motion_start_frame", 0)),
            motion_end_frame=int(cfg.task.get("motion_end_frame", -1)),
        )
        scene = setup.scene
        newton_model = scene.model
        joint_ids = []
        for name in contract.joint_names:
            matches = [index for index, label in enumerate(newton_model.joint_label) if label.rsplit("/", 1)[-1] == name]
            if len(matches) != 1:
                raise ValueError(f"expected one replay joint named {name!r}, got {matches}")
            joint_ids.append(int(newton_model.joint_q_start.numpy()[matches[0]]))
        export = load_replay_export(args.export_dir, contract, tuple(binding.name for binding in scene.objects))
        if len(export.episodes) < args.num_demos:
            raise ValueError(f"only {len(export.episodes)} eligible demos available")
        state = newton_model.state()
        reset_scene_to_frame(scene, setup.reference, 0, state)
        joint_defaults = state.joint_q.numpy().copy()
        model, owners, mocap_ids = build_render_model(newton_model, calibration, args.environment_map,
                                 randomized=lighting is not None)
        slots = min(args.num_envs, args.num_demos)
        episodes = export.episodes[:args.num_demos]
        materials = ()
        if lighting is not None:
            if slots > 1 and len({len(episode.joint_pos) for episode in episodes}) != 1:
                raise ValueError("multi-slot replay requires a uniform selected episode horizon")
            targets = material_targets(model, scene)
            materials = tuple(FilamentReplayMaterials(args.visual_assets, targets) for _ in range(slots))
        wrist_ids = [next(index for index, name in enumerate(newton_model.body_label)
                  if name.rsplit("/", 1)[-1] == wrist) for wrist in ("R_arm_l7", "L_arm_l7")]
        data = mj.MjData(model)
        cameras = tuple(camera.sensor_name for camera in contract.cameras)
        width, height = calibration.CAMERA_RENDER_WIDTH, calibration.CAMERA_RENDER_HEIGHT
        args.record_output.parent.mkdir(parents=True, exist_ok=True)
        filament = args.environment_map is not None or lighting is not None
        with replay_cameras(model, cameras, width, height, filament=filament, lighting=lighting,
                    materials=materials) as render, _record_output(args.record_output, replace=args.replace_output) as output:
            group = output.create_group("data")
            group.attrs.update(fps=contract.fps, source="external_rollout_replay", schema_version=1,
                               motion_file=str(args.motion_file), manifest=json.dumps(export.manifest, sort_keys=True),
                               embodiment_contract=contract.contract_id, embodiment_contract_sha256=contract.sha256,
                               task_profile=task_profile.task_id, task_profile_sha256=task_profile.sha256,
                               selection_policy="source_success", source_episode_count=export.total_episode_count,
                               source_successful_episode_count=export.source_successful_episode_count,
                               source_unsuccessful_episode_count=export.source_unsuccessful_episode_count,
                               selected_episode_count=args.num_demos, num_demos=args.num_demos,
                               visual_randomization=("disabled_fixed_light" if args.environment_map is None
                                                     else "disabled_fixed_environment"))
            if args.environment_map is not None:
                group.attrs.update(renderer="filament", environment_map=args.environment_map.name)
            if lighting is not None:
                group.attrs.update(renderer="filament", visual_randomization="diagnostic_randomized")
            def write_demo_frames(demo, episode, slot):
                frames = len(episode.joint_pos)
                demo.attrs.update(num_samples=frames, source_episode=episode.path.name, source_success=True)
                obs = demo.create_group("obs")
                for part in ("arm", "finger"):
                    ordered = [contract.joint_names.index(name) for name in contract.reset_joint_groups[part]]
                    obs.create_dataset(f"{part}_joint_pos", data=episode.joint_pos[:, ordered])
                obs.create_dataset("object_position_e", data=episode.object_pose[..., :3].reshape(frames, -1))
                obs.create_dataset("object_orientation_e", data=episode.object_pose[..., 3:].reshape(frames, -1))
                wrist_position = np.empty((frames, 6), dtype=np.float32)
                wrist_orientation = np.empty((frames, 8), dtype=np.float32)
                demo.create_dataset("actions", data=episode.action_target)
                views = {camera.sensor_name: obs.create_dataset(
                    camera.observation_term, shape=(frames, height, width, 3),
                    dtype=np.uint8, chunks=(1, height, width, 3), compression="gzip",
                ) for camera in contract.cameras}
                joint_q = joint_defaults.copy()
                for frame in range(frames):
                    joint_q[joint_ids] = episode.joint_pos[frame]
                    for binding, pose in zip(scene.objects, episode.object_pose[frame], strict=True):
                        joint_q[list(binding.root.free_q_ids)] = pose[[0, 1, 2, 4, 5, 6, 3]]
                    state.joint_q.assign(joint_q)
                    newton.eval_fk(newton_model, state.joint_q, state.joint_qd, state)
                    body_q = state.body_q.numpy()
                    wrist_position[frame] = body_q[wrist_ids, :3].flatten()
                    wrist_orientation[frame] = body_q[wrist_ids][:, [6, 3, 4, 5]].flatten()
                    poses = body_q[owners]
                    data.mocap_pos[mocap_ids] = poses[:, :3]
                    data.mocap_quat[mocap_ids] = poses[:, [6, 3, 4, 5]]
                    mj.mj_kinematics(model, data)
                    mj.mj_camlight(model, data)
                    for camera, image in render(data, slot).items():
                        views[camera][frame] = image
                    yield
                obs.create_dataset("wrist_position_e", data=wrist_position)
                obs.create_dataset("wrist_orientation_e", data=wrist_orientation)

            for start in range(0, len(episodes), slots):
                batch = episodes[start:start + slots]
                demos = [group.create_group(f"demo_{start + slot}") for slot in range(len(batch))]
                if lighting is not None:
                    for demo in demos:
                        demo.attrs["visual_first_tick"] = lighting.tick + 1
                streams = [write_demo_frames(demo, episode, slot)
                           for slot, (demo, episode) in enumerate(zip(demos, batch, strict=True))]
                for _ in zip(*streams, strict=True):
                    pass
                if lighting is not None:
                    for slot, demo in enumerate(demos):
                        demo.attrs["visual_events"] = json.dumps(lighting.events_for_slot(slot))
                    lighting.events.clear()
            group.attrs["total"] = sum(len(episode.joint_pos) for episode in episodes)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--motion-file", type=Path, required=True)
    parser.add_argument("--export-dir", type=Path, required=True)
    parser.add_argument("--record-output", type=Path, required=True)
    parser.add_argument("--replace-output", action="store_true", help="replace the recording after successful replay")
    parser.add_argument("--contract", default=VEGA_SHARPA_JOINT.contract_id)
    parser.add_argument("--task-profile", required=True, type=Path)
    parser.add_argument("--num-demos", type=int, default=1)
    parser.add_argument("--num-envs", type=int, default=1, help="parallel visual slots for randomized replay")
    lighting = parser.add_mutually_exclusive_group(required=True)
    lighting.add_argument("--fixed-light", action="store_true", help="debug replay with classic lighting")
    lighting.add_argument("--environment-map", type=Path,
                          help="debug replay with a fixed Filament image-light cubemap (PNG or KTX)")
    lighting.add_argument("--visual-assets", type=Path,
                          help="diagnostic Filament replay with released HDR and material asset pools")
    args = parser.parse_args()
    if args.num_demos < 1:
        parser.error("--num-demos must be positive")
    if args.num_envs < 1 or (args.num_envs > 1 and args.visual_assets is None):
        parser.error("--num-envs must be positive; multiple slots require --visual-assets")
    record(args)


if __name__ == "__main__":
    main()
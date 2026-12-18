"""Visual event implementations for MuJoCo's Filament renderer."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from random import Random

import numpy as np

MaterialTargets = dict[str, tuple[tuple[tuple[str, ...], tuple[float, float]], tuple[int, ...]]]


def _kelvin_rgb(temperature: float) -> np.ndarray:
    # Approximate the Planckian locus in CIE xy, then convert to linear sRGB.
    inverse = 1.0 / temperature
    if temperature <= 4000:
        chroma_x = ((-0.2661239e9 * inverse - 0.2343580e6) * inverse + 0.8776956e3) * inverse + 0.179910
        chroma_y = ((-0.9549476 * chroma_x - 1.37418593) * chroma_x + 2.09137015) * chroma_x - 0.16748867
    else:
        chroma_x = ((-3.0258469e9 * inverse + 2.1070379e6) * inverse + 0.2226347e3) * inverse + 0.240390
        chroma_y = ((3.0817580 * chroma_x - 5.87338670) * chroma_x + 3.75112997) * chroma_x - 0.37001483
    xyz = np.array((chroma_x, chroma_y, 1.0 - chroma_x - chroma_y)) / chroma_y
    rgb = np.array(((3.2406, -1.5372, -0.4986), (-0.9689, 1.8758, 0.0415),
                    (0.0557, -0.2040, 1.0570))) @ xyz
    return np.clip(rgb, 0.0, None) / rgb.max()


class FilamentReplayLights:
    """Update the shared dome and distant lights in each Filament scene."""

    def __init__(self, asset_root: Path, textures: Sequence[str]) -> None:
        self._paths = [asset_root / path.parent / f"{path.stem}_ibl.ktx" for path in map(Path, textures)]
        missing = [str(path) for path in self._paths if not path.is_file()]
        if missing:
            raise FileNotFoundError("missing Filament HDR assets: " + ", ".join(missing))
        self._image_lights = []
        self._image_index = None

    def start(self, contexts, scenes, model) -> None:
        from mujoco import mjrf

        self._contexts = contexts
        self._scenes = scenes
        self._model = model
        self._key = model.light("replay_key").id
        self._texture_caches = [[] for _ in contexts]
        for path in self._paths:
            payload = path.read_bytes()
            if not payload.startswith(b"\xabKTX 11\xbb\r\n\x1a\n"):
                raise ValueError(f"expected a prefiltered KTX1 environment: {path}")
            for context, cache in zip(contexts, self._texture_caches, strict=True):
                texture = context.create_texture(mjrf.TextureConfig(
                    width=len(payload), height=1, format=mjrf.PixelFormat.PIXEL_FORMAT_KTX,
                    sampler_type=mjrf.SamplerType.TEXTURE_CUBE,
                ))
                upload = mjrf.TextureData()
                upload.set_image(payload)
                texture.upload(upload)
                cache.append(texture)

    def randomize_dome_light(self, rng: Random, *, intensity_range: tuple[float, float]) -> tuple[str, float]:
        from mujoco import mjrf

        intensity = rng.uniform(*intensity_range)
        index = rng.randrange(len(self._paths))
        if index == self._image_index:
            for light in self._image_lights:
                light.set_intensity(intensity * 8.0)
        else:
            if self._image_lights:
                for scene, light in zip(self._scenes, self._image_lights, strict=True):
                    scene.remove_light(light)
            self._image_lights = [context.create_light(mjrf.LightParams(
                type=mjrf.LightType.LIGHT_IMAGE, texture=cache[index], intensity=intensity * 8.0,
            )) for context, cache in zip(self._contexts, self._texture_caches, strict=True)]
            for scene, light in zip(self._scenes, self._image_lights, strict=True):
                scene.add_light(light)
            self._image_index = index
        return self._paths[index].name, intensity

    def randomize_distant_light(
        self, rng: Random, *, intensity_range: tuple[float, float], color_temperature_range: tuple[float, float],
        elevation_range_deg: tuple[float, float], azimuth_range_deg: tuple[float, float],
    ) -> tuple[float, float, float, float]:
        intensity = rng.uniform(*intensity_range)
        kelvin = rng.uniform(*color_temperature_range)
        elevation = math.radians(rng.uniform(*elevation_range_deg))
        azimuth = math.radians(rng.uniform(*azimuth_range_deg))
        self._model.light_intensity[self._key] = intensity
        self._model.light_diffuse[self._key] = _kelvin_rgb(kelvin)
        self._model.light_dir[self._key] = (
            -math.cos(elevation) * math.cos(azimuth),
            -math.cos(elevation) * math.sin(azimuth),
            -math.sin(elevation),
        )
        return intensity, kelvin, math.degrees(elevation), math.degrees(azimuth)


def _project_uv(triangles: np.ndarray, rotation: float) -> np.ndarray:
    edges = triangles[:, 1:] - triangles[:, :1]
    axes = np.abs(np.cross(edges[:, 0], edges[:, 1])).argmax(axis=1)
    uv_axes = np.array(((1, 2), (0, 2), (0, 1)))[axes]
    projected = np.take_along_axis(triangles, uv_axes[:, None, :], axis=2)
    cosine, sine = math.cos(rotation), math.sin(rotation)
    return (projected @ np.array(((cosine, sine), (-sine, cosine)))).reshape(-1, 2).astype(np.float32)


def _mesh_inputs(model, geom):
    import mujoco as mj

    kind = model.geom_type[geom]
    if kind == mj.mjtGeom.mjGEOM_MESH:
        mesh = model.geom_dataid[geom]
        faces = slice(model.mesh_faceadr[mesh], model.mesh_faceadr[mesh] + model.mesh_facenum[mesh])
        triangles = model.mesh_vert[model.mesh_vertadr[mesh] + model.mesh_face[faces]]
        normals = model.mesh_normal[model.mesh_normaladr[mesh] + model.mesh_facenormal[faces]]
        matrix = np.empty(9)
        mj.mju_quat2Mat(matrix, model.mesh_quat[mesh])
        local = triangles @ matrix.reshape(3, 3).T + model.mesh_pos[mesh]
        return triangles, normals, local

    import trimesh

    size = model.geom_size[geom]
    if kind == mj.mjtGeom.mjGEOM_PLANE:
        half_x, half_y = np.where(size[:2] > 0, size[:2], 0.5 * mj.mjMAXPLANEGRID)
        vertices = np.array(((-half_x, -half_y, 0), (half_x, -half_y, 0),
                             (half_x, half_y, 0), (-half_x, half_y, 0)))
        mesh = trimesh.Trimesh(vertices=vertices, faces=((0, 1, 2), (0, 2, 3)), process=False)
    elif kind == mj.mjtGeom.mjGEOM_CYLINDER:
        mesh = trimesh.creation.cylinder(radius=size[0], height=2 * size[1], sections=model.vis.quality.numslices)
    elif kind == mj.mjtGeom.mjGEOM_BOX:
        mesh = trimesh.creation.box(extents=2 * size)
    else:
        raise ValueError(f"projected materials do not support visible geom {model.geom(geom).name!r} of type {kind}")
    return mesh.triangles, np.repeat(mesh.face_normals[:, None, :], 3, axis=1), mesh.triangles


class FilamentReplayMaterials:
    def __init__(self, asset_root: Path, targets: MaterialTargets) -> None:
        self._targets = targets
        self._asset_root = asset_root
        self._textures = {}
        self._meshes = {}
        self._replacements = {}
        self._inputs = {}
        for term, ((paths, _), geom_ids) in self._targets.items():
            if not geom_ids:
                raise ValueError(f"no visible geometry bound to visual material term {term!r}")
            for path in paths:
                if not (asset_root / path).is_file():
                    raise FileNotFoundError(f"missing released material asset: {asset_root / path}")

    @property
    def terms(self) -> tuple[str, ...]:
        return tuple(self._targets)

    def start(self, context, render_scene, model_scene, model) -> None:
        import mujoco as mj

        self._context = context
        self._scene = render_scene
        self._renderables = {
            geom: model_scene.get_renderable(mj.mjtObj.mjOBJ_GEOM, geom)
            for _, geoms in self._targets.values() for geom in geoms
        }
        self._inputs = {geom: _mesh_inputs(model, geom) for geom in self._renderables}

    def sample(self, term: str, rng: Random) -> tuple[str, float]:
        (paths, rotation_range), _ = self._targets[term]
        return rng.choice(paths), rng.uniform(*rotation_range)

    def randomize(self, term: str, path: str, rotation: float) -> None:
        from mujoco import mjrf

        (_, rotation_range), geoms = self._targets[term]
        texture = self._texture(path)
        material = mjrf.Material(color=np.ones(4, dtype=np.float32), color_texture=texture,
                                 roughness=0.5, metallic=0.0)
        for geom in geoms:
            if geom not in self._meshes or rotation_range[0] != rotation_range[1]:
                self._update_mesh(geom, rotation)
            self._replacements[geom].set_material(material)

    def apply(self, data) -> None:
        for geom, renderable in self._replacements.items():
            renderable.set_pose(data.geom_xpos[geom].astype(np.float32),
                                data.geom_xmat[geom].astype(np.float32))

    def _texture(self, path: str):
        import mujoco as mj
        from mujoco import mjrf

        if path not in self._textures:
            spec = mj.MjSpec()
            spec.add_texture(name="base_color", type=mj.mjtTexture.mjTEXTURE_2D,
                             file=str((self._asset_root / path).resolve()), nchannel=3)
            pixels, _ = mj.mj_loadTexture(spec.compile(), 0)
            height, width, _ = pixels.shape
            texture = self._context.create_texture(mjrf.TextureConfig(
                width=width, height=height, format=mjrf.PixelFormat.PIXEL_FORMAT_RGB8,
                color_space=mjrf.ColorSpace.COLORSPACE_SRGB,
            ))
            upload = mjrf.TextureData()
            upload.set_image(pixels.tobytes())
            texture.upload(upload)
            self._textures[path] = texture
        return self._textures[path]

    def _update_mesh(self, geom: int, rotation: float) -> None:
        from mujoco import mjrf

        positions, normals, local = self._inputs[geom]
        count = positions.size // 3
        usage, dtype = mjrf.VertexAttributeUsage, mjrf.VertexAttributeType
        config = mjrf.MeshConfig(max_vertices=count, max_indices=count, interleaved=False,
                                 index_type=mjrf.IndexType.INDEX_TYPE_U32, attributes=[
            mjrf.VertexAttribute(usage.VERTEX_ATTRIBUTE_USAGE_POSITION, dtype.VERTEX_ATTRIBUTE_TYPE_FLOAT3),
            mjrf.VertexAttribute(usage.VERTEX_ATTRIBUTE_USAGE_NORMAL, dtype.VERTEX_ATTRIBUTE_TYPE_FLOAT3),
            mjrf.VertexAttribute(usage.VERTEX_ATTRIBUTE_USAGE_UV, dtype.VERTEX_ATTRIBUTE_TYPE_FLOAT2),
        ])
        data = mjrf.MeshData()
        data.set_vertices(config, positions.astype(np.float32).tobytes() + normals.astype(np.float32).tobytes()
                          + _project_uv(local, rotation).tobytes())
        data.set_indices(config, np.arange(count, dtype=np.uint32).tobytes())
        data.compute_bounds = True
        if geom not in self._meshes:
            mesh = self._context.create_mesh(config)
            mesh.upload(data)
            renderable = self._context.create_renderable(mjrf.RenderableParams(cast_shadow=True, receive_shadow=True))
            renderable.set_mesh(mesh, 0, count)
            renderable.set_size(np.ones(3, dtype=np.float32))
            self._scene.remove_renderable(self._renderables[geom])
            self._scene.add_renderable(renderable)
            self._replacements[geom] = renderable
            self._meshes[geom] = mesh
        else:
            self._meshes[geom].upload(data)
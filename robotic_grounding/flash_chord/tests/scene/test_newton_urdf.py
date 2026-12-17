import inspect

import newton
import numpy as np
import pytest
import warp as wp
from newton._src.utils.mesh import load_meshes_from_file


@pytest.mark.skipif(
    "bake_vertex_colors" not in inspect.signature(load_meshes_from_file).parameters,
    reason="Requires the Newton importer patch installed by the XPU image",
)
def test_urdf_shares_colored_mesh_without_using_colors_for_collision(tmp_path):
    mesh_path = tmp_path / "colored.obj"
    mesh_path.write_text(
        "v 0 0 0 1 0 0\nv 1 0 0 0 1 0\nv 0 1 0 0 0 1\nv 0 0 1 1 1 1\n"
        "f 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n"
    )
    urdf_path = tmp_path / "object.urdf"
    geometry = '<geometry><mesh filename="colored.obj" scale="2 3 4"/></geometry>'
    urdf_path.write_text(
        '<robot name="object"><link name="object">'
        '<inertial><origin xyz="0.1 0.2 0.3"/><mass value="0.3"/>'
        '<inertia ixx="1" ixy="0" ixz="0" iyy="2" iyz="0" izz="3"/></inertial>'
        f'<visual>{geometry}</visual><collision>{geometry}</collision></link></robot>'
    )

    with wp.ScopedDevice("cpu"):
        builder = newton.ModelBuilder()
        builder.add_urdf(str(urdf_path), floating=True, ignore_inertial_definitions=False)

    shapes = list(zip(builder.shape_source, builder.shape_flags, strict=True))
    visual, = [mesh for mesh, flags in shapes if flags & newton.ShapeFlags.VISIBLE]
    collider, = [mesh for mesh, flags in shapes if flags & newton.ShapeFlags.COLLIDE_SHAPES]
    assert visual is not collider
    assert collider.texture is None
    assert collider.uvs is None
    np.testing.assert_array_equal(collider.vertices, [[0, 0, 0], [2, 0, 0], [0, 3, 0], [0, 0, 4]])
    np.testing.assert_array_equal(visual.vertices[visual.indices], collider.vertices[collider.indices])
    colors = np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 255]])
    texels = np.floor(visual.uvs * visual.texture.shape[:2][::-1]).astype(int)
    sampled = visual.texture[visual.texture.shape[0] - 1 - texels[:, 1], texels[:, 0]]
    np.testing.assert_array_equal(sampled, colors[collider.indices])
    assert builder.body_mass[0] == pytest.approx(0.3)
    np.testing.assert_allclose(tuple(builder.body_com[0]), [0.1, 0.2, 0.3])
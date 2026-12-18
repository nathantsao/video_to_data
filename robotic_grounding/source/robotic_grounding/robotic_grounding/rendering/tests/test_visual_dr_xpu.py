from collections import defaultdict

import numpy as np

from robotic_grounding.rendering.dr.mujoco_events import _project_uv
from robotic_grounding.tasks.scene_utils.visual_dr_xpu import ReplayVisualClock


def test_visual_intervals_continue_after_warmup_and_between_demos():
    terms = ("dome", "directional", "robot", "object")

    def events():
        clock = ReplayVisualClock(terms, fps=20, interval_s=(4.0, 6.0), seed=42)
        for _ in range(60):
            assert not clock.advance()
        ticks = defaultdict(list)
        for _ in range(2):
            for _ in range(518):
                for term in clock.advance():
                    ticks[term].append(clock.tick)
        return ticks

    ticks = events()
    assert ticks == events()
    assert tuple(sorted(ticks)) == tuple(sorted(terms))
    assert len({times[0] for times in ticks.values()}) > 1
    for times in ticks.values():
        assert 80 <= times[0] <= 120
        assert times[0] <= 578 < times[-1]
        assert all(80 <= end - start <= 120 for start, end in zip(times, times[1:]))


def test_visual_interval_expires_on_exact_boundary():
    clock = ReplayVisualClock(("dome",), fps=20, interval_s=(4.0, 4.0), seed=0)
    for tick in range(1, 161):
        assert clock.advance() == (("dome",) if tick % 80 == 0 else ())


def test_projected_uvs_rotate_in_plane_without_changing_geometry():
    triangles = np.array([[[0, 0, 3], [2, 0, 3], [0, 1, 3]],
                          [[3, 0, 0], [3, 2, 0], [3, 0, 1]]])
    original = triangles.copy()
    uv = _project_uv(triangles, 0.0)
    rotated = _project_uv(triangles, np.pi / 2)
    np.testing.assert_array_equal(uv, [[0, 0], [2, 0], [0, 1]] * 2)
    np.testing.assert_allclose(rotated, [[0, 0], [0, 2], [-1, 0]] * 2, atol=1e-7)
    np.testing.assert_array_equal(triangles, original)
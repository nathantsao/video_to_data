"""Visual randomization terms for dynamics-free MuJoCo replay."""

from __future__ import annotations

import math
from collections.abc import Sequence
from functools import partial
from pathlib import Path
from random import Random
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from robotic_grounding.rendering.dr.mujoco_events import MaterialTargets

DOME_TEXTURES = (
    "Assets/Skies/Clear/noon_grass_4k.hdr",
    "Assets/Skies/Indoor/adams_place_bridge_4k.hdr",
    "Assets/Skies/Cloudy/kloofendal_48d_partly_cloudy_4k.hdr",
    "Assets/Skies/Cloudy/abandoned_parking_4k.hdr",
    "Assets/Skies/Cloudy/evening_road_01_4k.hdr",
    "Assets/Skies/Cloudy/lakeside_4k.hdr",
    "Assets/Skies/Indoor/autoshop_01_4k.hdr",
    "Assets/Skies/Indoor/carpentry_shop_01_4k.hdr",
    "Assets/Skies/Indoor/hospital_room_4k.hdr",
    "Assets/Skies/Indoor/old_bus_depot_4k.hdr",
    "Assets/Skies/Studio/photo_studio_01_4k.hdr",
)

_SURFACE_TEXTURES = (
    "Materials/Base/Wood/Ash/Ash_BaseColor.png",
    "Materials/Base/Wood/Bamboo_Planks/Bamboo_Planks_BaseColor.png",
    "Materials/Base/Wood/Birch/Birch_BaseColor.png",
    "Materials/Base/Wood/Cherry/Cherry_BaseColor.png",
    "Materials/Base/Wood/Mahogany_Planks/Mahogany_Planks_BaseColor.png",
    "Materials/Base/Wood/Oak/Oak_BaseColor.png",
    "Materials/Base/Wood/Plywood/Plywood_BaseColor.png",
    "Materials/Base/Wood/Timber/Timber_BaseColor.png",
    "Materials/Base/Wood/Timber_Cladding/Timber_Cladding_BaseColor.png",
    "Materials/Base/Wood/Walnut_Planks/Walnut_Planks_BaseColor.png",
    "Materials/Base/Stone/Marble/Marble_BaseColor.png",
    "Materials/Base/Metals/Steel_Stainless/Steel_Stainless_BaseColor.png",
)
MATERIAL_POOLS = {
    "ground": (
        (
            "Materials/Base/Wood/Oak/Oak_BaseColor.png",
            "Materials/Base/Wood/Plywood/Plywood_BaseColor.png",
            "Materials/Base/Wood/Timber/Timber_BaseColor.png",
            "Materials/Base/Wood/Walnut_Planks/Walnut_Planks_BaseColor.png",
            "Materials/Base/Stone/Marble/Marble_BaseColor.png",
            "Materials/Base/Metals/Steel_Stainless/Steel_Stainless_BaseColor.png",
        ),
        (0.0, math.tau),
    ),
    "robot": (
        (
            "Materials/Base/Metals/Aluminum_Cast/Aluminum_Cast_BaseColor.png",
            "Materials/Base/Metals/Aluminum_Polished/Aluminum_Polished_BaseColor.png",
            "Materials/Base/Metals/Brass/Brass_BaseColor.png",
            "Materials/Base/Metals/Bronze/Bronze_BaseColor.png",
            "Materials/Base/Metals/Brushed_Antique_Copper/Brushed_Antique_Copper_BaseColor.png",
            "Materials/Base/Metals/Cast_Metal_Silver_Vein/Cast_Metal_Silver_Vein_BaseColor.png",
            "Materials/Base/Metals/Copper/Copper_BaseColor.png",
            "Materials/Base/Metals/Gold/Gold_BaseColor.png",
            "Materials/Base/Metals/Iron/Iron_BaseColor.png",
            "Materials/Base/Metals/RustedMetal/RustedMetal_BaseColor.png",
            "Materials/Base/Metals/Silver/Silver_BaseColor.png",
            "Materials/Base/Metals/Steel_Carbon/Steel_Carbon_BaseColor.png",
            "Materials/Base/Metals/Steel_Stainless/Steel_Stainless_BaseColor.png",
        ),
        (0.0, 0.0),
    ),
    "object": (_SURFACE_TEXTURES, (0.0, math.pi)),
    "support": (_SURFACE_TEXTURES, (0.0, math.tau)),
}


class ReplayVisualClock:
    """Advance Isaac-style global interval terms once per render tick."""

    def __init__(
        self, terms: Sequence[str], *, fps: int, interval_s: tuple[float, float], seed: int
    ) -> None:
        self._random = Random(seed)
        self._dt = 1.0 / fps
        self._interval_s = interval_s
        self._remaining = {term: self._random.uniform(*interval_s) for term in terms}
        self.tick = 0

    def advance(self) -> tuple[str, ...]:
        self.tick += 1
        due = []
        for term, remaining in self._remaining.items():
            remaining -= self._dt
            if remaining < 1e-6:
                due.append(term)
                remaining = self._random.uniform(*self._interval_s)
            self._remaining[term] = remaining
        return tuple(due)


def material_targets(model, scene) -> MaterialTargets:
    """Resolve replay material terms after the motion scene has been built."""
    import mujoco as mj

    def geoms(span):
        ids = (mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, f"shape_{index}") for index in span.ids())
        return tuple(geom for geom in ids if geom >= 0)

    layout = scene.collision_layout
    targets = {
        "ground": (MATERIAL_POOLS["ground"], (model.geom("replay_ground").id,)),
        "robot": (MATERIAL_POOLS["robot"], geoms(layout.robot)),
    }
    for binding in scene.objects:
        targets[f"object:{binding.name}"] = (MATERIAL_POOLS["object"], geoms(binding.shapes))
    if scene.support is not None:
        targets["support"] = (MATERIAL_POOLS["support"], geoms(layout.support))
    return targets


class ReplayVisualEvents:
    """Run startup light terms and independently timed global visual terms."""

    def __init__(self, asset_root: Path, *, fps: int, seed: int = 42) -> None:
        from robotic_grounding.rendering.dr.mujoco_events import FilamentReplayLights

        self._random = Random(seed)
        self._fps = fps
        self._clock_seed = Random(seed).getrandbits(64)
        self._lights = FilamentReplayLights(asset_root, DOME_TEXTURES)
        self._light_terms = {
            "dome": partial(self._lights.randomize_dome_light, intensity_range=(1500.0, 6000.0)),
            "directional": partial(
                self._lights.randomize_distant_light,
                intensity_range=(1800.0, 2600.0),
                color_temperature_range=(3500.0, 6500.0),
                elevation_range_deg=(35.0, 58.0),
                azimuth_range_deg=(0.0, 360.0),
            ),
        }
        self.events = []

    @property
    def tick(self) -> int:
        return self._clock.tick

    def start(self, contexts, scenes, model, materials) -> None:
        self._lights.start(contexts, scenes, model)
        self._materials = materials
        self._clock = ReplayVisualClock((*self._light_terms, *materials[0].terms), fps=self._fps,
                                        interval_s=(4.0, 6.0), seed=self._clock_seed)
        self.events.extend((0, term, sample(self._random)) for term, sample in self._light_terms.items())
        for _ in range(60):
            self.advance()

    def advance(self) -> None:
        for term in self._clock.advance():
            if term in self._light_terms:
                value = self._light_terms[term](self._random)
            else:
                if term == "ground":
                    value = [self._materials[0].sample(term, self._random)] * len(self._materials)
                else:
                    value = [material.sample(term, self._random) for material in self._materials]
                for material, sample in zip(self._materials, value, strict=True):
                    material.randomize(term, *sample)
            self.events.append((self.tick, term, value))

    def events_for_slot(self, slot: int) -> list:
        return [(tick, term, value if term in self._light_terms else value[slot])
                for tick, term, value in self.events]
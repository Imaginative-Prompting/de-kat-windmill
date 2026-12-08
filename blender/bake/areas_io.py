"""Load blender/bake/areas.json with its floor-keyed heights put back into model metres.

An entry carrying "above": "<floor id>" holds, in the z of position_b, target_b, bounds_min_b and bounds_max_b, a height
above that floor (blender/dimensions.json floors.z), so it moves when the floor does. x and y are model metres as
everywhere else. The app resolves the window portals the same way (app/src/render/shafts.ts)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

KEYED = ("position_b", "target_b", "bounds_min_b", "bounds_max_b")
DIMENSIONS = Path(__file__).resolve().parents[1] / "dimensions.json"


def floor_heights(path: Path = DIMENSIONS) -> dict:
    return json.loads(path.read_text())["dims"]["floors.z"]["value"]


def resolve(node, floors: dict):
    if isinstance(node, list):
        return [resolve(v, floors) for v in node]
    if not isinstance(node, dict):
        return node
    out = {k: resolve(v, floors) for k, v in node.items()}
    key = out.pop("above", None)
    if key is not None:
        for field in KEYED:
            if field in out:
                x, y, z = out[field]
                out[field] = [x, y, round(z + floors[key], 4)]
    return out


def load_areas(path: str | Path) -> dict:
    return resolve(json.loads(Path(path).read_text()), floor_heights())


def bake_lights(cfg: dict, lamps_only: bool = False) -> tuple[list, list]:
    """What lights an area's bake: its window openings and its lamps. By night (--lamps-only) the lamps alone: a window's
    portal and its sky fill are daylight."""
    return ([] if lamps_only else list(cfg.get("window_portals", [])), list(cfg.get("interior_lamps", [])))


def flat_fills(lamps_only: bool = False) -> tuple[float, float]:
    """The linear light painted by hand into a lightmap: on clear window panes (by day full light, so the map never
    darkens the glass) and on the faces no eye sees (a dim shadow, never a black hole). Both are daylight values: kept in
    a night bake they would shine brighter than anything a lamp lights."""
    return (0.0, 0.003) if lamps_only else (1.0, 0.06)


def outdoors(name: str) -> bool:
    """A static mesh that stands outdoors: the yard's props, the quay, the dock, the crane. No lamp hangs out there."""
    return name.startswith("obj:ext-") or name in ("part:quay", "part:dock", "part:crane")


def uv_layout_sha256(layouts: dict) -> str:
    """One bake's lightmap atlas as a hash: each static object's lightmap UVs, to 1/4096. The app puts a night bake's
    lightmap on the day bake's copies only when the two atlases hash the same (a lightmap on another layout is noise)."""
    h = hashlib.sha256()
    for name in sorted(layouts):
        h.update(name.encode())
        h.update(b"\0")
        h.update(",".join(f"{round(u * 4096)} {round(v * 4096)}" for u, v in layouts[name]).encode())
        h.update(b"\0")
    return h.hexdigest()


def night_fit(night: dict, day: dict) -> str | None:
    """Why a lamps-only bake can't light its day bake's copies, or None: the app (baked.ts) takes it only from the same
    export and on the same lightmap atlas."""
    if night.get("source_glb_sha256") != day.get("source_glb_sha256"):
        return "baked from another export than the day bake"
    a, b = (m.get("uv_atlas", {}).get("layout_sha256") for m in (night, day))
    if not a or not b:
        return "a bake without an atlas hash: both need baking with this bake_area.py"
    return None if a == b else "its lightmap atlas is laid out differently from the day bake's"


def bake_folder(out_dir: Path, area: str, lamps_only: bool) -> str:
    """The folder name the bake's URLs use. A lamps-only bake goes to a folder of its own and never over a day bake,
    nor a day bake over it."""
    manifest = out_dir / "manifest.json"
    was_night = manifest.exists() and bool(json.loads(manifest.read_text()).get("lamps_only"))
    if lamps_only:
        if out_dir.name == area:
            raise SystemExit(f"--lamps-only needs a folder of its own (e.g. {area}-lamps): {area} is the day bake's")
        if manifest.exists() and not was_night:
            raise SystemExit(f"--lamps-only: {out_dir} holds a day bake")
        return out_dir.name
    if was_night:
        raise SystemExit(f"{out_dir} holds a lamps-only bake: give the day bake its own folder")
    return area

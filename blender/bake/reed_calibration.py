"""The tower thatch's calibrated gains (app/src/render/reed-calibration.json), as the bake needs them.

The app's reed shader (app/src/render/reed-surface.ts) multiplies the tower's reed albedo by these; the bake gives Cycles
the same albedo, so its bounce light is the light of the thatch the app draws. No gain is written here: both read the
file, which tools/materials/calibrate_r13_thatch.py derives from the photographs.

    python3 blender/bake/reed_calibration.py [calibration file]     # prints each photo band's gain
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

CALIBRATION = Path(__file__).resolve().parents[2] / "app" / "src" / "render" / "reed-calibration.json"
# The reed photo's bands (bake_area.py) by the gain the app's shader gives them on the tower. The straw under open wire by
# the west door lies in the netted band but is reed. The cap's roll is not here: the calibration is the tower's.
NETTED_BAND = ("north-green-net",)
BARE_REED = ("upper-bare-reed", "north-bare-reed", "west-wire-over-straw")


def tower_gains(path: Path | str = CALIBRATION) -> dict[str, tuple[float, float, float]]:
    """Linear RGB gain per photo band."""
    tower = json.loads(Path(path).read_text())["tower"]
    return {**{band: tuple(tower["net"]) for band in NETTED_BAND}, **{band: tuple(tower["bare"]) for band in BARE_REED}}


if __name__ == "__main__":
    print(json.dumps(tower_gains(*sys.argv[1:2])))

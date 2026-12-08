"""The shed's calibrated tar and tile gains (app/src/render/shed-calibration.json), as the bake needs them.

The app multiplies those albedos by these (app/src/render/shed-surface.ts); the bake gives Cycles the same albedo, so its
bounce light is the light of the surfaces the app draws. No gain is written here: both read the file, which
tools/materials/calibrate_r13_shed.py derives from the videos.

    python3 blender/bake/shed_calibration.py [calibration file]     # prints each library variant's gain
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

CALIBRATION = Path(__file__).resolve().parents[2] / "app" / "src" / "render" / "shed-calibration.json"
LIBRARY = "exterior-projected"
# The drying shed wears one material for tar, roof and chalk: the app gains only its dark texels, between these linear
# luminances (shed-surface.ts).
DARK_FROM, DARK_TO = 0.02, 0.06
DARK_ONLY = ("drying-shed",)


def shed_gains(path: Path | str = CALIBRATION) -> dict[str, tuple[float, float, float]]:
    """Linear RGB gain per `exterior-projected` variant."""
    gains = json.loads(Path(path).read_text())
    tar, roof = tuple(gains["tar"]), tuple(gains["roof"])
    return {"shed-walls": tar, "drying-shed": tar, "shed-roof": roof}


if __name__ == "__main__":
    print(json.dumps(shed_gains(*sys.argv[1:2])))

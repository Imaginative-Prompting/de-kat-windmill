"""Walk 2 (IMG_2053) -> the model, for ground-floor geometry that is built AS READ on walk 2 and then moved as one piece.

The shed-room walls, their ceiling and what hangs on them were read in walk 2's own coordinates, which are 5.3 % short and turned
4.11 deg (recon). Their code keeps the numbers as read; `matrix(floor_z)` moves them to the model: recon's plan similarity
(blender/props/ground_measured.json "walk2", written by tools/ground/export_measured.py from tools/recon/truemetres.py) and every
height scaled about the ground floor `floor_z` (the model's own floor-0 key). Numbers that come from the MODEL (the shed shell,
floor 1) are not walk-2 readings: convert them back with `inverse` before they join a walk-2 group.
"""
import json
import math
from pathlib import Path

from mathutils import Matrix, Vector

_W = json.loads((Path(__file__).resolve().parent.parent / "props" / "ground_measured.json").read_text())["walk2"]
K = float(_W["k"])
(_A, _B, _TX), (_C, _D, _TY) = _W["plan"]
TURN = math.atan2(_C, _A)            # the plan rotation, radians counter-clockwise
SHED_CEIL_ABOVE = 2.66               # the flat shed-room ceiling above floor 0, as read on walk 2 (2.55..2.75): 2.80 true


def shed_ceil(floor_z: float) -> float:
    """The flat shed-room ceiling as a walk-2 z (for walk-2 groups); the model's is `height(shed_ceil(f), f)`."""
    return floor_z + SHED_CEIL_ABOVE


def matrix(floor_z: float) -> Matrix:
    return Matrix(((_A, _B, 0.0, _TX), (_C, _D, 0.0, _TY), (0.0, 0.0, K, floor_z * (1.0 - K)), (0.0, 0.0, 0.0, 1.0)))


def point(p, floor_z: float) -> Vector:
    return matrix(floor_z) @ Vector(p)


def height(z: float, floor_z: float) -> float:
    """A walk-2 z (height above its floor + the model's floor) -> the model z."""
    return floor_z + K * (z - floor_z)


def height_inverse(z: float, floor_z: float) -> float:
    """A model z (the shell, a ceiling the model owns) -> the walk-2 z that lands there."""
    return floor_z + (z - floor_z) / K


def direction(v) -> Vector:
    """A walk-2 direction (unit vector in plan) -> the model's."""
    return Matrix.Rotation(TURN, 3, "Z") @ Vector(v)


def frame(F: Matrix, floor_z: float) -> Matrix:
    """A node frame (rotation + origin, no scale) built in walk-2 coordinates -> the model."""
    return Matrix.Translation(point(F.translation, floor_z)) @ (Matrix.Rotation(TURN, 3, "Z") @ F.to_3x3()).to_4x4()

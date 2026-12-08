"""The mill's outer wall: ONE leaning octagon (recon's shell, 7 Dec 2026, review/recon/walls/shell.json).

The boards' INSIDE face is a flat distance r_in(z) from the centre, their outer face is `board_thickness` beyond it, and
the corner-post centres stand on a corner radius post_r(z).  Both lines lean in with height, one straight line from the
ground to the thatch, with no step at any floor.  Every number is a dimensions.json key (octagon.rotation_deg,
centre_xy, board_face, board_thickness, post_line, post_section); nothing is typed here.

Flats are numbered as build_mill numbers them: flat i runs from corner i to corner i + 1 (corners at
rot + 22.5 + 45 i, counter-clockwise from +X), so it faces rot + 45 (i + 1): 0 NNE, 1 NNW, 2 WNW (the stage door),
3 WSW, 4 SSW, 5 SSE, 6 ESE, 7 ENE.  `s` runs along a flat from its middle, + towards corner i + 1; `d` is measured
outwards from the boards' inside face (negative = into the room).

Plain math on tuples, so it can be tested outside Blender.
"""
from __future__ import annotations

import math

C8 = math.cos(math.pi / 8)
S8 = math.sin(math.pi / 8)
T8 = math.tan(math.pi / 8)
QUARTER = math.pi / 4
COMPASS = {'N': 0.0, 'NE': 45.0, 'E': 90.0, 'SE': 135.0, 'S': 180.0, 'SW': 225.0, 'W': 270.0, 'NW': 315.0}
LIP = 0.008                     # the weeg's clapboards: lower edges this far proud of the boards' outer face
MITRE_GAP = 0.0015              # each side of a corner: the post covers it inside, the corner board outside


class Shell:
    def __init__(self, V):
        self.rot = math.radians(V['octagon.rotation_deg'])
        self.cx, self.cy = V['octagon.centre_xy']
        self.board = V['octagon.board_face']            # {z, flat_r, in_per_m}
        self.thickness = V['octagon.board_thickness']
        self.line = V['octagon.post_line']              # {z, corner_r, in_per_m}
        self.post_w, self.post_depth = V['octagon.post_section']
        # the old vertical wall (still the ground floor's): inside face of the boards
        self.old_face = V['octagon.base_flat_r'] - 0.07
        # posts measured on their own (their inside face beyond the fitted line), by the compass corner they stand in
        self.post_off = [0.0] * 8
        for name, off in V.get('octagon.post_face_offset', {}).items():
            k = min(range(8), key=lambda j: abs((90.0 - math.degrees(self.corner_angle(j)) - COMPASS[name] + 180) % 360 - 180))
            self.post_off[k] = off

    # --- the two lines -----------------------------------------------------------------------------------------------
    def r_in(self, z: float) -> float:
        """Flat distance of the boards' inside face at height z."""
        return self.board['flat_r'] - self.board['in_per_m'] * (z - self.board['z'])

    def r_out(self, z: float) -> float:
        """Flat distance of the boards' outside face."""
        return self.r_in(z) + self.thickness

    def post_r(self, z: float) -> float:
        """Corner radius of the post centres."""
        return self.line['corner_r'] - self.line['in_per_m'] * (z - self.line['z'])

    @property
    def lean(self) -> float:
        """Metres in per metre up (the boards')."""
        return self.board['in_per_m']

    # --- directions --------------------------------------------------------------------------------------------------
    def bearing(self, i: int) -> float:
        """Math angle (rad, CCW from +X) that flat i faces."""
        return self.rot + QUARTER * (i + 1)

    def normal(self, i: int) -> tuple[float, float, float]:
        a = self.bearing(i)
        return (math.cos(a), math.sin(a), 0.0)

    def tangent(self, i: int) -> tuple[float, float, float]:
        a = self.bearing(i)
        return (-math.sin(a), math.cos(a), 0.0)

    def corner_angle(self, k: int) -> float:
        return self.rot + math.pi / 8 + QUARTER * k

    def flat_of(self, x: float, y: float) -> int:
        a = math.atan2(y - self.cy, x - self.cx) - self.rot
        return int(math.floor(a / QUARTER - 0.5)) % 8

    # --- points ------------------------------------------------------------------------------------------------------
    def point(self, i: int, s: float, z: float, d: float = 0.0) -> tuple[float, float, float]:
        """On flat i, `s` along it from its middle, at height z, `d` outwards from the boards' inside face."""
        a = self.bearing(i)
        c, sn = math.cos(a), math.sin(a)
        r = self.r_in(z) + d
        return (self.cx + c * r - sn * s, self.cy + sn * r + c * s, z)

    def corner(self, k: int, z: float, d: float = 0.0) -> tuple[float, float, float]:
        """Corner k (between flats k - 1 and k) of the octagon whose flats are r_in(z) + d."""
        a = self.corner_angle(k)
        rc = (self.r_in(z) + d) / C8
        return (self.cx + rc * math.cos(a), self.cy + rc * math.sin(a), z)

    def local(self, i: int, p) -> tuple[float, float, float]:
        """The inverse of point(): (s, z, d) of a point on flat i."""
        a = self.bearing(i)
        c, sn = math.cos(a), math.sin(a)
        x, y = p[0] - self.cx, p[1] - self.cy
        return (y * c - x * sn, p[2], x * c + y * sn - self.r_in(p[2]))

    def half_width(self, z: float, d: float = 0.0) -> float:
        """From a flat's middle to its corner, at height z and offset d."""
        return (self.r_in(z) + d) * T8

    def post_face_s(self, z: float, d: float = 0.0) -> float:
        """How far from a flat's middle its corner posts' side faces stand, at height z and offset d (where a timber
        running along the flat ends)."""
        return (self.r_in(z) + d) * T8 - self.post_w / 2 / C8

    def radial(self, k: int, u: float, v: float, z: float) -> tuple[float, float, float]:
        """In corner k's frame: u out along the corner's bisector from the centre, v across it (+ counter-clockwise)."""
        a = self.corner_angle(k)
        c, s = math.cos(a), math.sin(a)
        return (self.cx + c * u - s * v, self.cy + s * u + c * v, z)

    def post_section_at(self, k: int, z: float, gap: float = 0.002, width: float | None = None):
        """The corner post's five corners at height z: the inside face half the depth inside the post line (plus that
        corner's own measured offset), the two outer faces `gap` inside the boards, meeting in the corner."""
        w = self.post_w if width is None else width
        u0 = self.post_inner_r(z, k)
        face = self.r_in(z) - gap
        u_side = (face - (w / 2) * S8) / C8
        return [self.radial(k, u, v, z) for u, v in
                ((u0, -w / 2), (u_side, -w / 2), (face / C8, 0.0), (u_side, w / 2), (u0, w / 2))]

    def post_inner_r(self, z: float, k: int | None = None) -> float:
        """Corner radius of the posts' inside faces (corner k's, with its measured offset)."""
        return self.post_r(z) - self.post_depth / 2 + (0.0 if k is None else self.post_off[k])

    # --- boards and what rides on them -------------------------------------------------------------------------------
    def lip(self, z: float) -> float:
        """Flat distance of the weeg clapboards' lower edges."""
        return self.r_out(z) + LIP

    def slab(self, i: int, sa, sb, za: float, zb: float, d_in: float, d_out_a: float, d_out_b: float | None = None):
        """A board on flat i from s = sa to sb (None: mitred at that corner), heights za..zb, from d_in out to d_out_a
        at za and d_out_b at zb: the eight corners in MeshBuilder.hexa's order (bottom ring counter-clockwise, then top).
        """
        top = d_out_a if d_out_b is None else d_out_b
        pts = []
        for z, d_out in ((za, d_out_a), (zb, top)):
            for end, d in ((0, d_out), (1, d_out), (1, d_in), (0, d_in)):
                s = sb if end else sa
                if s is None:
                    s = (1 if end else -1) * (self.half_width(z, d) - MITRE_GAP)
                pts.append(self.point(i, s, z, d))
        return pts

    def on_face(self, i: int, r_ref: float):
        """For things built against a vertical face at flat distance r_ref on flat i: moves each point along the flat's
        normal so that face becomes the leaning clapboard face."""
        nx, ny, _ = self.normal(i)

        def move(p):
            dr = self.lip(p[2]) - r_ref
            return (p[0] + nx * dr, p[1] + ny * dr, p[2])

        return move

    # --- items that stood against the old, vertical wall -------------------------------------------------------------
    def from_old(self, i: int, z: float) -> tuple[float, float, float]:
        """How far flat i's inside face at height z stands beyond the old vertical face (as a vector): what an item
        placed against the old wall moves by.  Items stand plumb, so give the item's top, where the wall is nearest."""
        d = self.r_in(z) - self.old_face
        nx, ny, _ = self.normal(i)
        return (nx * d, ny * d, 0.0)

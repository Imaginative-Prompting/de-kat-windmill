"""Projection and colour calibration shared by the gallery's painted and tarred boards."""
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "blender"))
sys.path.insert(0, str(ROOT / "tools/texture"))
from camera_match import cam_R_from_ypr, project_points
from rectify import rectify_pixels

def paint_quad(cam, centre, dims, extent, z_bounds=(7.26, 8.30), setback=0.0, face_offset=.5):
    pos = np.array(cam["pos"])
    rot = cam_R_from_ypr(*cam["ypr"])
    w,h = cam["width"],cam["height"]
    ray = np.array([(centre[0]-.5)*36, (.5-centre[1])*h/w*36, -cam["f_mm"]]) @ rot
    radius = dims["octagon.weeg_corner_r"]["value"]
    yaw = math.radians(dims["octagon.rotation_deg"]["value"])
    hits = []
    for face in range(8):
        ang = yaw+(face+face_offset)*math.pi/4
        n = np.array([math.cos(ang),math.sin(ang),0.])
        right = np.array([-n[1],n[0],0.])
        if ray@n >= 0:
            continue
        t = (radius*math.cos(math.pi/8)-setback-pos@n)/(ray@n)
        p = pos + t*ray
        if t>0 and abs(p@right)+extent[0]/2 < radius*math.sin(math.pi/8) and z_bounds[0] < p[2] < z_bounds[1]:
            hits.append((t,p,right))
    if not hits:
        raise ValueError(f"Paint crop {centre} missed the uninterrupted weeg face.")
    _,p,right = min(hits,key=lambda x:x[0])
    up = np.array([0.,0.,1.])
    corners = [p+u*extent[0]*right+v*extent[1]*up for u,v in [(-.5,.5),(.5,.5),(.5,-.5),(-.5,-.5)]]
    return project_points(np.array(corners),pos,rot,cam["f_mm"],w,h)[0]


def linear(rgb):
    s = np.asarray(rgb) / 255
    return np.where(s <= .04045, s / 12.92, ((s + .055) / 1.055) ** 2.4)


def inverse_neutral(rgb):
    # Inverse of the renderer's NeutralToneMapping for the three channel medians.
    # Exposure cancels in photo/render ratios. The footage camera response is
    # approximated with the same transfer; this is a radiometric estimate.
    toned = linear(rgb)
    peak = toned.max()
    if peak > .76:
        high = .52 + .24**2 / (1 - peak)
        grey = 1 - 1 / (1 + .15 * (high - peak))
        toned = (toned - grey * peak) / (1 - grey) * (high / peak)
    minimum = toned.min()
    offset = .04 if minimum >= .04 else np.sqrt(max(0, minimum) / 6.25) - minimum
    return toned + offset

"""Box geometry shared by the inventory tools: az clockwise from north, el up; L along the axis."""
import numpy as np


def box_corners(g):
    """g: {c, az, el, size [L, W, H]} -> 8 corners. az clockwise from north, el up; L along the axis."""
    az, el = np.radians(g.get("az", 0.0)), np.radians(g.get("el", 0.0))
    u = np.array([np.sin(az) * np.cos(el), np.cos(az) * np.cos(el), np.sin(el)])
    w = np.array([np.cos(az), -np.sin(az), 0.0])
    v = np.cross(u, w)
    if abs(g.get("el", 0.0)) > 89:  # vertical member: W east-west, H north-south
        u, w, v = np.array([0, 0, 1.0]), np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
    L, W, H = g["size"]
    c = np.array(g["c"], float)
    return np.array([c + su * L / 2 * u + sw * W / 2 * w + sv * H / 2 * v
                     for su in (-1, 1) for sw in (-1, 1) for sv in (-1, 1)])


EDGES = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)]

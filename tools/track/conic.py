"""Calibrated first-order image distance from an observed bearing to a projected spatial circle."""
import numpy as np


def circle_error(center_from_camera, normal, radius, rays, camera_x, camera_y, focal):
    """Return signed pixel distances using the gradient of the projected conic in image x/y."""
    p = np.asarray(center_from_camera)
    n = np.asarray(normal)
    h = np.sum(n*p, axis=-1)
    w = rays @ n
    v = np.asarray(h)[..., None]*rays - w[:, None]*p
    value = np.sum(v*v, axis=1) - (radius*w)**2
    gradient = 2*(np.asarray(h)[..., None]*v - (np.sum(v*p, axis=1)+radius**2*w)[:, None]*n)
    gx = np.sum(gradient*camera_x, axis=1)
    gy = np.sum(gradient*camera_y, axis=1)
    return focal*value/np.maximum(np.hypot(gx,gy), 1e-10)

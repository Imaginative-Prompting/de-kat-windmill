"""Spherical Harmonics (L2, 9 coefficients) utilities matched verbatim to Three.js SphericalHarmonics3 / LightProbe / LightProbeGridWebGL.

Generalized from the bake's blender/bake/sh_probes.py (WP-22, De Kat).

Coordinate convention:
  - Blender world is Z-up: (+X east, +Y north, +Z up).
  - glTF / Three.js world is Y-up: (x_gl, y_gl, z_gl) = (x_b, z_b, -y_b).
  - All exported SH coefficients are in glTF / Three.js world space, storing incoming radiance L(w)
    projected onto orthonormal real SH basis functions Y_0..8 (matching THREE.SphericalHarmonics3.getBasisAt
    and THREE.LightProbeGenerator).
  - In Three.js:
      shGetIrradianceAt(normal_gl, sh) evaluates irradiance E(N) = integral_{H(N)} L(w) (N.w) dw.
      For uniform L(w) = 1.0: c0 = 2*sqrt(pi) = 3.544908, shGetIrradianceAt = c0 * 0.886227 = pi,
      and Lambertian BRDF divides by pi -> outgoing radiance = albedo * 1.0.
"""
from __future__ import annotations

import math
import numpy as np


def blender_to_gltf_vec(v: np.ndarray) -> np.ndarray:
    """Convert (..., 3) vector(s) from Blender Z-up to glTF Y-up: (x, y, z) -> (x, z, -y)."""
    out = np.empty_like(v, dtype=np.float64)
    out[..., 0] = v[..., 0]
    out[..., 1] = v[..., 2]
    out[..., 2] = -v[..., 1]
    return out


def blender_to_gltf_bounds(bmin_b: list[float], bmax_b: list[float]) -> tuple[list[float], list[float]]:
    """Convert an AABB from Blender Z-up to glTF Y-up."""
    mn = [float(bmin_b[0]), float(bmin_b[2]), float(-bmax_b[1])]
    mx = [float(bmax_b[0]), float(bmax_b[2]), float(-bmin_b[1])]
    return mn, mx


def sh_basis_threejs(dirs_gl: np.ndarray) -> np.ndarray:
    """Evaluate the 9 Three.js L2 SH basis functions at unit directions dirs_gl (..., 3).

    Exact match to THREE.SphericalHarmonics3.getBasisAt (three@0.187.0).
    Returns array of shape (..., 9).
    """
    x = dirs_gl[..., 0]
    y = dirs_gl[..., 1]
    z = dirs_gl[..., 2]
    b = np.empty(dirs_gl.shape[:-1] + (9,), dtype=np.float64)
    b[..., 0] = 0.282095
    b[..., 1] = 0.488603 * y
    b[..., 2] = 0.488603 * z
    b[..., 3] = 0.488603 * x
    b[..., 4] = 1.092548 * x * y
    b[..., 5] = 1.092548 * y * z
    b[..., 6] = 0.315392 * (3.0 * z * z - 1.0)
    b[..., 7] = 1.092548 * x * z
    b[..., 8] = 0.546274 * (x * x - y * y)
    return b


def sh_irradiance_threejs(normal_gl: np.ndarray, coeffs: np.ndarray) -> np.ndarray:
    """Evaluate Three.js shGetIrradianceAt(normal_gl, coeffs) -> irradiance RGB (..., 3).

    Exact match to Three.js lights_pars_begin / lightprobes_pars_fragment.
    normal_gl: (..., 3) unit vectors in glTF Y-up space.
    coeffs: (9, 3) SH coefficients.
    """
    x = normal_gl[..., 0:1]
    y = normal_gl[..., 1:2]
    z = normal_gl[..., 2:3]
    res = coeffs[0] * 0.886227
    res = res + coeffs[1] * (2.0 * 0.511664) * y
    res = res + coeffs[2] * (2.0 * 0.511664) * z
    res = res + coeffs[3] * (2.0 * 0.511664) * x
    res = res + coeffs[4] * (2.0 * 0.429043) * (x * y)
    res = res + coeffs[5] * (2.0 * 0.429043) * (y * z)
    res = res + coeffs[6] * (0.743125 * z * z - 0.247708)
    res = res + coeffs[7] * (2.0 * 0.429043) * (x * z)
    res = res + coeffs[8] * 0.429043 * (x * x - y * y)
    return np.maximum(res, 0.0)


def equirect_ray_directions_blender(width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute world ray directions (H, W, 3) in Blender Z-up and solid-angle weights (H, W)
    for a Blender Cycles EQUIRECTANGULAR panoramic camera with rotation_euler = (pi/2, 0, 0).

    With rotation_euler = (pi/2, 0, 0):
      - Camera -Z (forward, center of image u=0.5, v=0.5) points along Blender +Y (north).
      - Camera +X (right, u=0.75, v=0.5) points along Blender +X (east).
      - Camera +Y (up, v=1.0 top of image) points along Blender +Z (up).

    Note: Blender image buffers are stored bottom-to-top (row 0 = bottom, row H-1 = top).
    This function assumes row 0 = bottom (theta = pi, -Z) and row H-1 = top (theta = 0, +Z),
    matching bpy.types.Image.pixels / Render Result readback!

    Returns:
      dirs_b: (H, W, 3) unit vectors in Blender Z-up
      weights: (H, W) solid-angle weights sin(theta) * dtheta * dphi summing to ~4*pi
    """
    # Column u in [0, 1]: center u=0.5 -> phi=0 (forward = +Y), right u=0.75 -> +X, left u=0.25 -> -X
    u = (np.arange(width, dtype=np.float64) + 0.5) / width
    # Row v in [0, 1] bottom-to-top: v=0 -> south pole (-Z), v=0.5 -> equator, v=1 -> north pole (+Z)
    v = (np.arange(height, dtype=np.float64) + 0.5) / height

    # In Cycles equirectangular camera:
    #   phi = -(u - 0.5) * 2*pi around camera +Y? Wait:
    #   As u increases (left -> right across image), ray sweeps from camera -X -> -Z -> +X -> +Z -> -X:
    #   At u=0.5: -Z_cam = +Y_b
    #   At u=0.75: +X_cam = +X_b
    #   At u=0.25: -X_cam = -X_b
    #   At u=0.0 / 1.0: +Z_cam = -Y_b
    az = (u - 0.5) * 2.0 * math.pi  # 0 at center (+Y_b), +pi/2 at right (+X_b), -pi/2 at left (-X_b)
    theta = (1.0 - v) * math.pi     # pi at bottom (-Z_b), pi/2 at equator, 0 at top (+Z_b)

    sin_t = np.sin(theta)[:, None]
    cos_t = np.cos(theta)[:, None]
    sin_a = np.sin(az)[None, :]
    cos_a = np.cos(az)[None, :]

    dx = sin_t * sin_a  # +X_b at az = +pi/2 (u=0.75)
    dy = sin_t * cos_a  # +Y_b at az = 0     (u=0.50)
    dz = np.broadcast_to(cos_t, (height, width))

    dirs_b = np.stack([dx, dy, dz], axis=-1)
    dphi = 2.0 * math.pi / width
    # Exact solid angle per pixel strip: (cos(theta_top) - cos(theta_bot)) * dphi
    v_edges = np.linspace(0.0, 1.0, height + 1, dtype=np.float64)
    theta_edges = (1.0 - v_edges) * math.pi  # pi at v=0 down to 0 at v=1
    row_solid = (np.cos(theta_edges[1:]) - np.cos(theta_edges[:-1])) * dphi
    weights = np.broadcast_to(row_solid[:, None], (height, width)).copy()
    return dirs_b, weights


def project_equirect_to_sh(rgb_bottom_up: np.ndarray, clamp_max: float = 50.0) -> np.ndarray:
    """Project a linear-RGB equirectangular radiance image (H, W, 3), stored bottom-to-top
    (matching Blender pixel order), onto Three.js L2 SH coefficients (9, 3) in glTF Y-up space.
    """
    h, w, _ = rgb_bottom_up.shape
    dirs_b, weights = equirect_ray_directions_blender(w, h)
    dirs_gl = blender_to_gltf_vec(dirs_b)
    basis = sh_basis_threejs(dirs_gl)  # (H, W, 9)

    rad = np.nan_to_num(rgb_bottom_up.astype(np.float64), nan=0.0, posinf=clamp_max, neginf=0.0)
    rad = np.clip(rad, 0.0, clamp_max)

    # Integrate: c_j = (4*pi / sum(w)) * sum_{h,w} w * Y_j * L
    norm = (4.0 * math.pi) / float(weights.sum())
    w_rad = rad * weights[..., None]  # (H, W, 3)
    coeffs = np.einsum("hwb,hwc->bc", basis, w_rad) * norm  # (9, 3)
    return coeffs


def dering_sh(coeffs: np.ndarray, window: tuple[float, float, float] = (1.0, 0.98, 0.85)) -> np.ndarray:
    """Apply gentle Hanning/Lanczos windowing to L1/L2 bands to prevent negative ringing under high contrast."""
    out = coeffs.copy()
    out[0] *= window[0]
    out[1:4] *= window[1]
    out[4:9] *= window[2]
    return out


def self_test() -> None:
    """Verify exact mathematical identities for SH projection and Three.js irradiance evaluation."""
    w, h = 64, 32
    # Test 1: Uniform radiance L = (1.0, 0.5, 0.25) -> irradiance = pi * L everywhere
    rgb = np.broadcast_to(np.array([1.0, 0.5, 0.25]), (h, w, 3)).copy()
    c = project_equirect_to_sh(rgb)
    assert np.allclose(c[0], np.array([1.0, 0.5, 0.25]) * 2.0 * math.sqrt(math.pi), rtol=1e-4), f"DC mismatch: {c[0]}"
    assert np.max(np.abs(c[1:])) < 5e-3, f"Non-DC should be ~0 for uniform sky: {c[1:]}"
    for n in ([1, 0, 0], [0, 1, 0], [0, 0, 1], [-1, 0, 0], [0, -1, 0], [0, 0, -1]):
        irr = sh_irradiance_threejs(np.array(n, dtype=np.float64), c)
        assert np.allclose(irr, np.array([1.0, 0.5, 0.25]) * math.pi, rtol=3e-3), f"Uniform irr mismatch for {n}: {irr}"

    # Test 2: Upper hemisphere L=1 (+Z in Blender = +Y in glTF), lower hemisphere L=0
    # Irradiance at +Y_gl normal = pi, at equator = pi/2, at -Y_gl normal = 0
    rgb_top = np.zeros((h, w, 3), dtype=np.float64)
    rgb_top[h // 2 :, :, :] = 1.0
    c_top = project_equirect_to_sh(rgb_top)
    irr_up = sh_irradiance_threejs(np.array([0.0, 1.0, 0.0]), c_top)[0]
    irr_eq = sh_irradiance_threejs(np.array([1.0, 0.0, 0.0]), c_top)[0]
    irr_dn = sh_irradiance_threejs(np.array([0.0, -1.0, 0.0]), c_top)[0]
    assert abs(irr_up - math.pi) < 0.08, f"Top hemisphere irr_up expected ~pi, got {irr_up}"
    assert abs(irr_eq - math.pi / 2) < 0.08, f"Top hemisphere irr_eq expected ~pi/2, got {irr_eq}"
    assert irr_dn < 0.08, f"Top hemisphere irr_dn expected ~0, got {irr_dn}"

    # Test 3: Pure +X_b (= +X_gl) directional lobe vs +Y_b (= -Z_gl)
    dirs_b, _ = equirect_ray_directions_blender(w, h)
    rgb_north = np.clip(dirs_b[..., 1:2], 0.0, 1.0) * np.array([1.0, 0.0, 0.0])  # Red in +Y_b (-Z_gl)
    c_n = project_equirect_to_sh(rgb_north)
    irr_neg_z = sh_irradiance_threejs(np.array([0.0, 0.0, -1.0]), c_n)[0]
    irr_pos_z = sh_irradiance_threejs(np.array([0.0, 0.0, 1.0]), c_n)[0]
    assert irr_neg_z > 1.8 and irr_pos_z < 0.05, f"North (+Y_b -> -Z_gl) check failed: {irr_neg_z} vs {irr_pos_z}"
    print("sh_probes.py self_test PASSED")


if __name__ == "__main__":
    self_test()

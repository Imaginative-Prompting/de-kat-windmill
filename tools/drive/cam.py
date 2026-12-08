"""Measuring on IMG_2052 with its raw v4 cameras (drive-floor work).

Pixels are COLMAP's (centres at half-integers) in the full 3840x2160 frame.  World positions are v4 (metres, X east,
Y north, Z up; deck 7.10, drive floor 5.270).  Model metres come only from tools/recon/truemetres.py (imported, never
copied).  The model's wall and floor are turned into v4 planes with the same module, so a back-projected pick follows any
later change of frame or scale.

  visible(X)          which frames see a v4 point, sharpest first
  tri(picks)          triangulate [(frame, u, v), ...]
  on_floor(pick, h)   the point of a pick's ray h metres above the drive floor
  on_wall(pick, k, d) the point of a pick's ray d metres inside the boards' face of flat k
  on_plane(pick, n, c)
  crop(frame, u, v)   a native-resolution crop
"""
from __future__ import annotations

import importlib.util
import json
import math
import sys
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

LANE = Path(__file__).resolve().parents[2]

def _main_checkout(here):
    """The main checkout, whose local/ every worktree shares: git's common dir's parent; a plain clone is its own."""
    import subprocess
    try:
        common = subprocess.run(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"], cwd=here,
                                capture_output=True, text=True, check=True).stdout.strip()
        return Path(common).parent
    except (OSError, subprocess.CalledProcessError):
        return here

PROJ = _main_checkout(LANE)                                    # holds local/ (the footage tracks)
FRAMES = LANE / "local/f2052"
CAMERAS = PROJ / "local/track/2052/world-candidate-r13-v4/cameras.json"


def _truemetres():
    path = next(r / "tools/recon/truemetres.py" for r in (LANE, PROJ) if (r / "tools/recon/truemetres.py").is_file())
    sys.path.insert(0, str(path.parent))
    try:
        spec = importlib.util.spec_from_file_location("windmill_truemetres", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(str(path.parent))
    return mod


TM = _truemetres()
FLOOR_V4 = 5.270                                               # the drive floor in v4


def model(X):
    """v4 -> model metres."""
    return TM.model_from_v4(X)


def v4(M):
    """model metres -> v4 (the inverse of TM.model_from_v4)."""
    M = np.asarray(M, float)
    return TM.F + (M - TM.M0) @ TM.T / TM.K


@lru_cache(maxsize=1)
def cameras():
    d = json.loads(CAMERAS.read_text())
    out = {}
    for r in d["frames"]:
        if r.get("rvec") is None or r.get("tvec") is None:
            continue
        R = cv2.Rodrigues(np.array(r["rvec"], float))[0]
        t = np.array(r["tvec"], float).ravel()
        out[int(r["frame"])] = dict(
            R=R, t=t, C=-R.T @ t, rvec=np.array(r["rvec"], float), K=np.array(r["K"], float),
            dist=np.array(r["distCoeffs"], float), reliable=bool(r.get("reliable")),
            sharp=float(r.get("sharpness") or 0.0), blurred=bool(r.get("blurred")), w=r["width"], h=r["height"])
    return out


def project(f, X):
    """v4 points (..., 3) -> pixels (..., 2) and depth (...)."""
    c = cameras()[f]
    X = np.asarray(X, float).reshape(-1, 3)
    uv, _ = cv2.projectPoints(X, c["rvec"], c["t"], c["K"], c["dist"])
    z = (X @ c["R"].T + c["t"])[:, 2]
    return uv.reshape(-1, 2), z


def ray(f, u, v):
    """The v4 ray of a pixel: (camera centre, unit direction)."""
    c = cameras()[f]
    p = cv2.undistortPoints(np.array([[[u, v]]], float), c["K"], c["dist"]).reshape(2)
    d = c["R"].T @ np.array([p[0], p[1], 1.0])
    return c["C"], d / np.linalg.norm(d)


def tri(picks, report=False):
    """Triangulate picks [(f, u, v), ...]: the point nearest all rays.  Returns X (and rms px, ray gap m)."""
    A, b = np.zeros((3, 3)), np.zeros(3)
    rays = [ray(*p) for p in picks]
    for C, d in rays:
        P = np.eye(3) - np.outer(d, d)
        A += P
        b += P @ C
    X = np.linalg.solve(A, b)
    err = [np.linalg.norm(project(f, X)[0][0] - [u, v]) for f, u, v in picks]
    gap = [np.linalg.norm((np.eye(3) - np.outer(d, d)) @ (X - C)) for C, d in rays]
    if report:
        ang = max(math.degrees(math.acos(max(-1, min(1, float(rays[i][1] @ rays[j][1])))))
                  for i in range(len(rays)) for j in range(len(rays))) if len(rays) > 1 else 0.0
        return X, dict(rms_px=float(np.sqrt(np.mean(np.square(err)))), gap_cm=float(max(gap) * 100),
                       angle_deg=float(ang), px=[round(float(e), 1) for e in err])
    return X


def on_plane(pick, n, c):
    """Where a pick's ray meets the v4 plane n . X = c."""
    C, d = ray(*pick)
    n = np.asarray(n, float)
    s = (c - n @ C) / (n @ d)
    return C + s * d


def on_floor(pick, h=0.0):
    """A pick's point h metres (model) above the drive floor."""
    return on_plane(pick, (0, 0, 1), FLOOR_V4 + h / TM.K)


def flat_dir(k):
    """Outward unit normal (model) of wall flat k: compass 20.45 + 45k (flat 0 faces NNE)."""
    az = math.radians(TM.SHELL["flat0_az"] + 45 * k)
    return np.array([math.sin(az), math.cos(az), 0.0])


def wall_point_model(k, s, z, inset=0.0):
    """Model point on flat k: s metres along it (clockwise seen from above, from the flat's middle), height z, inset
    metres inside the boards' face."""
    n = flat_dir(k)
    along = np.array([n[1], -n[0], 0.0])                       # clockwise seen from above
    r = TM.board_face(z) - inset
    return n * r + along * s + np.array([0.0, 0.0, z])


def on_wall(pick, k, inset=0.0):
    """Where a pick's ray meets the leaning board face of flat k (inset m inside it).  Returns v4."""
    n = flat_dir(k)
    # the face: n . M = r0 - lean (z - zref) - inset  <=>  (n + lean ez) . M = r0 + lean zref - inset  (model)
    S = TM.SHELL
    nm = n + np.array([0.0, 0.0, S["lean"]])
    dm = S["inner_r"] + S["lean"] * S["z_ref"] - inset
    # into v4: M = M0 + K T (X - F)  =>  nm . M = dm  <=>  (K T^T nm) . X = dm - nm . M0 + (K T^T nm) . F
    nv = TM.K * (TM.T.T @ nm)
    cv = dm - nm @ TM.M0 + nv @ TM.F
    return on_plane(pick, nv, cv)


def wall_coords(M):
    """Model point -> (flat k, along s, height z, distance inside the face) on the nearest flat."""
    M = np.asarray(M, float)
    best = None
    for k in range(8):
        n = flat_dir(k)
        along = np.array([n[1], -n[0], 0.0])
        r = M @ n
        inset = TM.board_face(M[2]) - r
        s = M @ along
        if best is None or r > best[4]:
            best = (k, float(s), float(M[2]), float(inset), float(r))
    return best[:4]


FLAT_NAMES = ["NNE", "ENE", "ESE", "SSE", "SSW", "WSW", "WNW", "NNW"]


def visible(X, frames=None, margin=60, max_d=8.0, sharp_first=True):
    """Frames that see v4 point X: (frame, u, v, depth, sharpness), sharpest first."""
    out = []
    for f, c in cameras().items():
        if frames is not None and f not in frames:
            continue
        if not c["reliable"]:
            continue
        uv, z = project(f, X)
        u, v, z = uv[0, 0], uv[0, 1], z[0]
        if z > 0.15 and z < max_d and margin <= u < c["w"] - margin and margin <= v < c["h"] - margin:
            out.append((f, float(u), float(v), float(z), c["sharp"]))
    out.sort(key=(lambda r: -r[4]) if sharp_first else (lambda r: r[0]))
    return out


def image(f):
    img = cv2.imread(str(FRAMES / f"f{f:06d}.jpg"))
    if img is None:
        raise FileNotFoundError(f"frame {f} not extracted")
    return img


def crop(f, u, v, half=240, size=None, marks=(), label=True):
    """Native crop of half*2 square round (u, v); marks = [(u, v, bgr)] drawn as crosses; optional resize to size."""
    img = image(f)
    h, w = img.shape[:2]
    pad = half + 2
    big = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(40, 40, 40))
    x0, y0 = int(round(u - half)) + pad, int(round(v - half)) + pad
    out = big[y0:y0 + 2 * half, x0:x0 + 2 * half].copy()
    for mu, mv, col in marks:
        p = (int(round(mu - 0.5 - (u - half))), int(round(mv - 0.5 - (v - half))))
        cv2.drawMarker(out, p, col, cv2.MARKER_CROSS, 24, 2)
    if size:
        out = cv2.resize(out, (size, size), interpolation=cv2.INTER_AREA if size < 2 * half else cv2.INTER_CUBIC)
    if label:
        cv2.putText(out, f"f{f}", (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(out, f"f{f}", (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def grid(tiles, cols=4, pad=4):
    """Equal-size tiles into one image."""
    h, w = tiles[0].shape[:2]
    rows = (len(tiles) + cols - 1) // cols
    out = np.full((rows * (h + pad) + pad, cols * (w + pad) + pad, 3), 20, np.uint8)
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols)
        out[pad + r * (h + pad):pad + r * (h + pad) + h, pad + c * (w + pad):pad + c * (w + pad) + w] = t
    return out

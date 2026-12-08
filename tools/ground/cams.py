"""(the ground-floor work copy of the stage-door work's tools/interior, 7877ad0, clip-parametrised: GROUND_CLIP, default 2053.)
The solved cameras (local/track/<clip>/cameras.json): projection, rays, triangulation. World metres, X east, Y north, Z up.
COLMAP convention: x_cam = R(rvec) @ X + tvec; RADIAL model params [f, cx, cy, k1, k2] at source resolution (3840 x 2160)."""
import json
import os
from pathlib import Path
import numpy as np
import cv2

ROOT = Path(__file__).resolve().parents[2]
MAIN = ROOT   # data/ (the footage) and local/ are this checkout's
CLIP = os.environ.get("GROUND_CLIP", "2053")
FR = MAIN / "local/ground-r13" / f"f4k-{CLIP}"  # the native 4K frames, by zero-based ordinal


def load(clip=None, path=None):
    clip = clip or CLIP
    p = Path(path) if path else MAIN / "local/track" / clip / "cameras.json"
    return {f["frame"]: f for f in json.loads(p.read_text())["frames"] if f.get("pos")}


class Cam:
    def __init__(self, row):
        self.row = row
        self.frame = row["frame"]
        self.R = cv2.Rodrigues(np.array(row["rvec"], float))[0]
        self.t = np.array(row["tvec"], float)
        f, cx, cy, k1, k2 = row["params"]
        self.K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
        self.dist = np.array([k1, k2, 0, 0, 0], float)
        self.C = -self.R.T @ self.t
        self.reliable = bool(row.get("reliable"))

    def project(self, X):
        X = np.atleast_2d(np.asarray(X, float))
        uv, _ = cv2.projectPoints(X.reshape(-1, 1, 3), cv2.Rodrigues(self.R)[0], self.t, self.K, self.dist)
        depth = (X @ self.R.T + self.t)[:, 2]
        return uv.reshape(-1, 2), depth

    def ray(self, uv):
        """Unit world ray directions through pixel(s) uv (source resolution, pixel centres at half-integers)."""
        uv = np.atleast_2d(np.asarray(uv, float)).reshape(-1, 1, 2)
        n = cv2.undistortPoints(uv, self.K, self.dist).reshape(-1, 2)
        d = np.c_[n, np.ones(len(n))] @ self.R  # R.T @ dcam
        return d / np.linalg.norm(d, axis=1, keepdims=True)


def triangulate(cams, uvs):
    """Least-squares midpoint of rays, then Gauss-Newton on reprojection. Returns X, per-view px residuals, max ray angle."""
    C = np.array([c.C for c in cams]); D = np.vstack([c.ray(u) for c, u in zip(cams, uvs)])
    A = np.zeros((3, 3)); b = np.zeros(3)
    for c, d in zip(C, D):
        P = np.eye(3) - np.outer(d, d); A += P; b += P @ c
    X = np.linalg.lstsq(A, b, rcond=None)[0]
    for _ in range(10):
        J, r = [], []
        for c, u in zip(cams, uvs):
            p0 = c.project(X)[0][0]
            r.append(p0 - u)
            Jc = np.zeros((2, 3))
            for k in range(3):
                dX = np.zeros(3); dX[k] = 1e-4
                Jc[:, k] = (c.project(X + dX)[0][0] - p0) / 1e-4
            J.append(Jc)
        J = np.vstack(J); r = np.concatenate(r)
        step = np.linalg.lstsq(J, -r, rcond=None)[0]
        X = X + step
        if np.linalg.norm(step) < 1e-6:
            break
    res = np.array([np.linalg.norm(c.project(X)[0][0] - u) for c, u in zip(cams, uvs)])
    ang = 0.0
    for i in range(len(D)):
        for j in range(i + 1, len(D)):
            ang = max(ang, np.degrees(np.arccos(np.clip(D[i] @ D[j], -1, 1))))
    return X, res, ang

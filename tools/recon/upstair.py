"""Walk 2's up-stair (ground floor to floor-1), measured from the pictures, in the model's true metres.

  local/venv/bin/python tools/recon/upstair.py [--picks tools/recon/picks/2053-upstair.json] [--out review/recon/ground]

Method. Straight edges of the two stringers, picked by hand on walk-2 keyframes, are snapped to the image gradient and
undistorted. One shape is then fitted to all of their pixels at once: three parallel, coplanar front arrises (west
stringer outer and inner, east stringer inner) over walk 2's floor; parameters foot x, y, climb bearing, pitch and the
two offsets across. Walk-2 coordinates inside; every number printed goes through truemetres (walk2_place, walk2_az).
Uncertainty: 60 refits with the two cameras shaken by 0.1 deg and 1 cm, on top of walk 2's own placement (about +-8 cm).

Checks printed with the fit:
  - the tread edges' own direction (level, square to the climb), from the same frame;
  - a frame NOT used in the fit that looks from behind: there the east stringer's front edge is hidden, so the edge the
    camera can see (its back edge, `depth_m` behind) is compared with where the treads run behind it.
Writes <out>/upstair-fit.png (Okabe-Ito colours) and <out>/upstair.json.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

import truemetres as TM

ROOT = Path(__file__).resolve().parents[2]
TRACK = ROOT / "local/track/2053/release-current"
FLOOR_1 = 5.22                                     # measured drive floor, model z
COLS = ((0, 159, 230), (66, 228, 240), (233, 180, 86))          # orange, yellow, sky blue (BGR)
EDGES = ("west-outer", "west-inner", "east-inner")


def load_cams():
    return {r["frame"]: r for r in json.loads((TRACK / "cameras.json").read_text())["frames"]}


def intrinsics(r):
    K = np.array(r["K"], float)
    D = np.array(r["distCoeffs"] + [0.0] * (4 - len(r["distCoeffs"])), float)
    return K, D


def pose(r):
    return cv2.Rodrigues(np.array(r["rvec"], float))[0], np.array(r["tvec"], float).ravel()


def picture(frame):
    img = cv2.imread(str(TRACK / "keyframes" / f"f{frame:06d}.jpg"))
    if img is None:
        raise SystemExit(f"no keyframe {frame} in {TRACK / 'keyframes'}")
    return img


def snap(gray, p0, p1, half, step=6, tol=1.8, min_share=0.35):
    """Edge pixels near the segment p0-p1: across it, the strongest gradient of one sign; kept where they make a line."""
    rng = np.random.default_rng(1)
    p0, p1 = np.array(p0, float), np.array(p1, float)
    d = p1 - p0
    length = np.linalg.norm(d)
    d /= length
    n = np.array([-d[1], d[0]])
    t = np.arange(0, length, step)
    o = np.arange(-half, half + 1.0, 0.5)
    base = p0 + t[:, None] * d
    xy = base[:, None, :] + o[None, :, None] * n[None, None, :]
    prof = cv2.remap(gray, xy[..., 0].astype(np.float32), xy[..., 1].astype(np.float32), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)
    g = np.gradient(prof, axis=1)
    found = []
    for sign in (1, -1):
        sg = sign * g
        i = np.argmax(sg, axis=1)
        val = sg[np.arange(len(t)), i]
        i = np.clip(i, 1, len(o) - 2)
        a, b, c = (sg[np.arange(len(t)), i + k] for k in (-1, 0, 1))
        curve = a - 2 * b + c
        sub = np.divide(0.5 * (a - c), curve, out=np.zeros_like(curve), where=np.abs(curve) > 1e-6)
        pts = base + (o[i] + 0.5 * np.clip(sub, -1, 1))[:, None] * n
        strong = val > 1.2
        pts, val = pts[strong], val[strong]
        if len(pts) < 8:
            continue
        best = None
        for _ in range(300):
            a_, b_ = pts[rng.choice(len(pts), 2, replace=False)]
            u = b_ - a_
            if np.linalg.norm(u) < 0.3 * length:
                continue
            u /= np.linalg.norm(u)
            if abs(u @ d) < np.cos(np.radians(8)):
                continue
            m = np.abs((pts - a_) @ np.array([-u[1], u[0]])) < tol
            if best is None or m.sum() > best.sum():
                best = m
        if best is not None:
            found.append((best.sum() * np.median(val[best]), pts[best], best.sum() / len(t)))
    if not found:
        return None
    _, pts, share = max(found, key=lambda f: f[0])
    return pts if share >= min_share else None


def one_line(r, pts, tol):
    """The single image line through all snapped pixels of one 3D edge in one frame (undistorted, in pixel units of the
    focal length), and those pixels that lie on it."""
    K, D = intrinsics(r)
    u = cv2.undistortPoints(pts.reshape(-1, 1, 2).astype(float), K, D).reshape(-1, 2) * K[0, 0]
    rng = np.random.default_rng(3)
    best = None
    for _ in range(2000):
        a, b = u[rng.choice(len(u), 2, replace=False)]
        v = b - a
        if np.linalg.norm(v) < 150:
            continue
        v /= np.linalg.norm(v)
        m = np.abs((u - a) @ np.array([-v[1], v[0]])) < tol
        if best is None or m.sum() > best.sum():
            best = m
    if best is None:
        raise SystemExit("an edge has no two picked pixels 150 px apart")
    for _ in range(3):
        mu = u[best].mean(0)
        _, _, vt = np.linalg.svd(u[best] - mu)
        best = np.abs((u - mu) @ vt[1]) < tol
    n = vt[1]
    return np.array([n[0], n[1], -n @ mu]), u[np.abs((u - mu) @ n) < 2.5 * tol], K[0, 0]


def plane_of(r, line, f):
    """(world unit normal, camera centre) of the plane through the camera and an image line."""
    R, t = pose(r)
    n = np.array([line[0], line[1], line[2] / f])
    return R.T @ (n / np.linalg.norm(n)), -R.T @ t


class Stair:
    """q = (x0, y0, climb azimuth, pitch, across to the west inner arris, across to the east inner arris), walk frame."""

    def __init__(self, q):
        x0, y0, az, pitch, wm, we = q
        a, e = np.radians(az), np.radians(pitch)
        self.run = np.array([np.sin(a), np.cos(a), 0.0])
        self.across = np.array([self.run[1], -self.run[0], 0.0])           # level, to the climber's right (east)
        self.d = self.run * np.cos(e) + np.array([0.0, 0.0, np.sin(e)])
        self.front = np.cross(self.across, self.d)                          # out of the stair, to the climber's side
        self.front /= np.linalg.norm(self.front)
        if self.front @ self.run > 0:
            self.front = -self.front
        fa, fb, fc = TM.W2_FLOOR
        self.base = np.array([x0, y0, fa + fb * x0 + fc * y0])
        self.off = (0.0, wm, we)
        self.az, self.pitch, self.wm, self.we = az, pitch, wm, we

    def line(self, k, back=0.0):
        """A point on arris k and the stair direction; back = metres (walk) behind the front face."""
        return self.base + self.across * self.off[k] - self.front * back, self.d

    def at(self, k, height):
        """Arris k at a model height above floor 0, in model coordinates."""
        p, d = self.line(k)
        fa, fb, fc = TM.W2_FLOOR
        t = (height / TM.W2_K + fa + fb * p[0] + fc * p[1] - p[2]) / (d[2] - fb * d[0] - fc * d[1])
        return TM.walk2_place(p + t * d)

    def centre(self, height):
        return (self.at(1, height) + self.at(2, height)) / 2


def residuals(q, data, cams):
    s = Stair(q)
    out = []
    for frame, k, u, f in data:
        R, t = pose(cams[frame])
        p, d = s.line(k)
        P = np.array([p + d * 0.6, p + d * 2.4]) @ R.T + t
        uv = P[:, :2] / P[:, 2:] * f
        v = uv[1] - uv[0]
        n = np.array([-v[1], v[0]]) / np.linalg.norm(v)
        out.append(((u - uv[0]) @ n) / np.sqrt(len(u)) * 12.0)             # each arris-in-a-frame weighs the same
    return np.concatenate(out)


def fit(data, cams, q0):
    return least_squares(residuals, q0, args=(data, cams), loss="soft_l1", f_scale=2.0).x


def start(data, cams):
    """A first guess: the west outer arris where its planes in the two frames cross."""
    planes = {}
    for frame, k, u, f in data:
        if k == 0:
            mu = u.mean(0)
            _, _, vt = np.linalg.svd(u - mu)
            planes[frame] = plane_of(cams[frame], np.array([vt[1][0], vt[1][1], -vt[1] @ mu]), f)
    (n1, c1), (n2, c2) = list(planes.values())[:2]
    d = np.cross(n1, n2)
    d /= np.linalg.norm(d)
    if d[2] < 0:
        d = -d
    p = np.linalg.solve(np.array([n1, n2, d]), [n1 @ c1, n2 @ c2, 0.0])
    fa, fb, fc = TM.W2_FLOOR
    foot = p + d * ((fa + fb * p[0] + fc * p[1] - p[2]) / d[2])
    return np.array([foot[0], foot[1], np.degrees(np.arctan2(d[0], d[1])), np.degrees(np.arcsin(d[2])), 0.065, 0.61])


def tread_direction(picks, cams):
    """The treads' own direction from their edges in one frame: (model bearing of the climb they imply, elevation, used)."""
    frame = picks["treads"]["frame"]
    gray = cv2.GaussianBlur(cv2.cvtColor(picture(frame), cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.0)
    rows = []
    for p0, p1 in picks["treads"]["edges"]:
        pts = snap(gray, p0, p1, half=picks["treads"]["half"])
        if pts is None:
            continue
        line, u, f = one_line(cams[frame], pts, 2.0)
        n, _ = plane_of(cams[frame], line, f)
        rows.append((n, float(np.ptp(u @ np.array([-line[1], line[0]])))))
    if len(rows) < 2:
        return None
    normals = np.array([n for n, _ in rows])
    keep = np.ones(len(rows), bool)
    for _ in range(4):
        _, _, vt = np.linalg.svd(np.array([n * w for (n, w), k in zip(rows, keep) if k]))
        d = vt[2]
        off = np.degrees(np.arcsin(np.clip(np.abs(normals @ d), 0, 1)))
        keep = off < max(0.25, 2.0 * np.median(off))
    m = TM._w2_turn() @ d
    if m[0] < 0:
        m = -m
    az = np.degrees(np.arctan2(m[0], m[1])) % 360
    return (az - 90) % 360, float(np.degrees(np.arcsin(m[2]))), int(keep.sum()), len(rows)


def project(r, p, d, t0=-0.5, t1=3.5):
    """Pixels of the part of the line p + t d that is in front of the camera and above walk 2's floor."""
    R, t = pose(r)
    K, D = intrinsics(r)
    P = p + np.linspace(t0, t1, 4000)[:, None] * d
    fa, fb, fc = TM.W2_FLOOR
    P = P[((P @ R.T + t)[:, 2] > 0.3) & (P[:, 2] - (fa + fb * P[:, 0] + fc * P[:, 1]) > -0.02)]
    q = cv2.projectPoints(P, np.array(r["rvec"], float), t, K, D)[0].reshape(-1, 2)
    inside = (q[:, 0] > -50) & (q[:, 0] < 3890) & (q[:, 1] > -50) & (q[:, 1] < 2210)
    return q[inside], P[inside]


def behind_check(s, picks, cams):
    """The unused frame from behind: how far the edge it sees (east stringer, back inner arris) is from the fit, in cm."""
    c = picks["check"]
    r = cams[c["frame"]]
    K, _ = intrinsics(r)
    C = np.array(r["pos"], float)
    p, d = s.line(2, back=c["depth_m"] / TM.W2_K)
    q, P = project(r, p, d)
    fa, fb, fc = TM.W2_FLOOR
    out = []
    for e in np.array(c["tread_ends"], float):
        i = int(np.argmin(np.linalg.norm(q - e, axis=1)))
        v = q[min(i + 40, len(q) - 1)] - q[max(i - 40, 0)]
        n = np.array([-v[1], v[0]]) / np.linalg.norm(v)
        if n[0] < 0:
            n = -n
        cm = float((e - q[i]) @ n) * np.linalg.norm(P[i] - C) * TM.W2_K / K[0, 0] * 100
        height = (P[i, 2] - (fa + fb * P[i, 0] + fc * P[i, 1])) * TM.W2_K
        out.append((height, cm))
    out = np.array(out)
    slope, at_floor = np.polyfit(out[:, 0], out[:, 1], 1)
    return dict(frame=c["frame"], depth_m=c["depth_m"], heights_m=out[:, 0].round(2).tolist(), off_cm=out[:, 1].round(1).tolist(),
                mean_cm=round(float(out[:, 1].mean()), 1), at_foot_cm=round(float(at_floor), 1))


def sheet(s, picks, cams, text, path):
    panels = []
    for p in picks["sheet"]:
        r = cams[p["frame"]]
        img = picture(p["frame"])
        if p.get("brighten"):
            img = (np.power(img.astype(np.float32) / 255.0, p["brighten"]) * 255).astype(np.uint8)
        for k in range(3):
            back = picks["check"]["depth_m"] / TM.W2_K if (p.get("behind") and k == 2) else 0.0
            q, _ = project(r, *s.line(k, back=back))
            cv2.polylines(img, [q.astype(np.int32)], False, COLS[k], 5, cv2.LINE_AA)
        y0, y1, x0, x1 = p["crop"]
        c = img[y0:y1, x0:x1]
        c = cv2.resize(c, (p["width"], int(c.shape[0] * p["width"] / c.shape[1])), interpolation=cv2.INTER_AREA)[:1080]
        cv2.rectangle(c, (0, 0), (c.shape[1], 40), (0, 0, 0), -1)
        cv2.putText(c, p["title"], (10, 29), 0, 0.85, (255, 255, 255), 2, cv2.LINE_AA)
        panels.append(c)
    h = max(p.shape[0] for p in panels)
    panels = [cv2.copyMakeBorder(p, 0, h - p.shape[0], 0, 0, cv2.BORDER_CONSTANT) for p in panels]
    gap = np.full((h, 10, 3), 255, np.uint8)
    top = np.hstack([panels[0]] + [x for p in panels[1:] for x in (gap, p)])
    band = np.zeros((86, top.shape[1], 3), np.uint8)
    for i, (name, col) in enumerate(zip(("orange: west stringer, outer front edge", "yellow: west stringer, inner front edge",
                                         "blue: east stringer, inner edge"), COLS)):
        cv2.putText(band, name, (12 + i * 660, 34), 0, 0.75, col, 2, cv2.LINE_AA)
    cv2.putText(band, text, (12, 70), 0, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(str(path), np.vstack([top, band]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--picks", default=str(ROOT / "tools/recon/picks/2053-upstair.json"))
    ap.add_argument("--out", default=str(ROOT / "review/recon/ground"))
    a = ap.parse_args()
    picks = json.loads(Path(a.picks).read_text())
    cams = load_cams()
    data = []                                                   # (frame, arris, pixels on one line, focal length)
    for frame, edges in picks["edges"].items():
        frame = int(frame)
        gray = cv2.GaussianBlur(cv2.cvtColor(picture(frame), cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.0)
        for name, spec in edges.items():
            got = [snap(gray, s[:2], s[2:], half=spec["half"]) for s in spec["segments"]]
            got = [g for g in got if g is not None]
            if not got:
                raise SystemExit(f"f{frame} {name}: no segment found an edge")
            line, u, f = one_line(cams[frame], np.concatenate(got), spec["tol"])
            data.append((frame, EDGES.index(name), u, f))
    q = fit(data, cams, start(data, cams))
    s = Stair(q)
    for frame, k, u, f in data:
        e = residuals(q, [(frame, k, u, f)], cams) * np.sqrt(len(u)) / 12.0
        print(f"f{frame} {EDGES[k]}: {len(u)} px, median {np.median(e):+.2f}, rms {np.sqrt(np.mean(e ** 2)):.2f} px from the fit")

    rng = np.random.default_rng(7)
    got = []
    frames = sorted({d[0] for d in data})
    for _ in range(60):
        shaken = dict(cams)
        for frame in frames:
            R, t = pose(cams[frame])
            C = -R.T @ t + rng.normal(size=3) * 0.01
            R2 = cv2.Rodrigues(rng.normal(size=3) * np.radians(0.1))[0] @ R
            shaken[frame] = dict(cams[frame], rvec=cv2.Rodrigues(R2)[0].ravel().tolist(), tvec=(-R2 @ C).tolist())
        j = Stair(fit(data, shaken, q))
        got.append([(j.az - TM.W2_TURN) % 360, j.pitch, *j.centre(0.0)[:2], *j.centre(FLOOR_1 - TM.W2_FLOOR_Z)[:2], (j.we - j.wm) * TM.W2_K])
    sd = np.array(got).std(0)

    c0, c1 = s.centre(0.0), s.centre(FLOOR_1 - TM.W2_FLOOR_Z)
    result = dict(
        climb_bearing_deg=round((s.az - TM.W2_TURN) % 360, 2), pitch_deg=round(float(s.pitch), 2),
        clear_width_m=round(float((s.we - s.wm) * TM.W2_K), 3), stringer_face_m=round(float(s.wm * TM.W2_K), 3),
        centre_floor0=c0[:2].round(3).tolist(), centre_floor1=c1[:2].round(3).tolist(),
        edges_floor0={n: s.at(k, 0.0)[:2].round(3).tolist() for k, n in enumerate(EDGES)},
        edges_floor1={n: s.at(k, FLOOR_1 - TM.W2_FLOOR_Z)[:2].round(3).tolist() for k, n in enumerate(EDGES)},
        shaken_1sigma=dict(bearing_deg=round(float(sd[0]), 2), pitch_deg=round(float(sd[1]), 2),
                           centre_floor0_cm=(sd[2:4] * 100).round(1).tolist(), centre_floor1_cm=(sd[4:6] * 100).round(1).tolist(),
                           clear_width_cm=round(float(sd[6] * 100), 1)))
    tread = tread_direction(picks, cams)
    if tread:
        result["treads_say"] = dict(climb_bearing_deg=round(float(tread[0]), 2), elevation_deg=round(tread[1], 2),
                                    edges_used=f"{tread[2]} of {tread[3]}")
    result["unused_frame_from_behind"] = behind_check(s, picks, cams)
    print(json.dumps(result, indent=1))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "upstair.json").write_text(json.dumps(result, indent=1))
    text = (f"up-stair, true metres: climbs {result['climb_bearing_deg']:.1f} deg at {result['pitch_deg']:.1f} deg, "
            f"{result['clear_width_m'] * 100:.0f} cm clear; centre ({c0[0]:.2f}, {c0[1]:.2f}) on floor 0, ({c1[0]:.2f}, {c1[1]:.2f}) at floor-1")
    sheet(s, picks, cams, text, out / "upstair-fit.png")
    print("wrote", out / "upstair.json", "and", out / "upstair-fit.png")


if __name__ == "__main__":
    main()

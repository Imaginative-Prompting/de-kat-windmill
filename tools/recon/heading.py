#!/usr/bin/env python
"""How far walk 1's compass (the measurement world v4) is off map north, from mapped things seen from the stage.

  local/venv/bin/python tools/recon/heading.py --picks tools/recon/picks/2052-heading.json --out review/recon/heading
  (queue it: --class cpu --mem-gb 2)

Each target's bearing is read from the frames through the raw v4 cameras (no heading applied), and the turn psi (true
bearing = v4 bearing + psi) is solved by least squares together with where the upright really stands relative to the
model's origin (held near it by upright_prior_m; far targets fix psi almost by themselves).  Distances inside the mill
use truemetres' scale and fixed point, not its heading, so this tool measures what truemetres.HEADING should be.

Writes heading.md, heading.json and heading.png: each mapped target drawn into the frames as a pole, grey with the turn
alone, blue with the fitted upright place too; the orange cross is what was read.
"""
import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

import truemetres as TM

ROOT = Path(__file__).resolve().parents[2]
SKY, VERMILLION, GREY = (233, 180, 86), (0, 94, 213), (110, 110, 110)          # Okabe-Ito, BGR


class Frames:
    def __init__(self, cfg):
        self.dir = ROOT / cfg["frames"]
        self.rows = {r["frame"]: r for r in json.loads((ROOT / cfg["cameras"]).read_text())["frames"] if r.get("rvec") is not None}
        self.cache = {}

    def image(self, f):
        img = cv2.imread(str(self.dir / f"f{f:06d}.jpg"))
        if img is None:
            raise SystemExit(f"no keyframe f{f:06d} in {self.dir}")
        return img

    def gray(self, f):
        if f not in self.cache:
            g = cv2.cvtColor(self.image(f), cv2.COLOR_BGR2GRAY).astype(np.float32)
            self.cache[f] = cv2.GaussianBlur(g, (0, 0), 0.8)
        return self.cache[f]

    def camera_xy(self, f, psi, upright):
        """The camera's map position when v4 is turned by psi about the upright, which stands at `upright`."""
        c = TM.K * (np.array(self.rows[f]["pos"], float) - TM.F)
        a = math.radians(psi)
        return np.array([upright[0] + math.cos(a) * c[0] + math.sin(a) * c[1], upright[1] - math.sin(a) * c[0] + math.cos(a) * c[1]])

    def bearing(self, f, u, v):
        """Compass bearing, in v4, of the ray through a pixel."""
        r = self.rows[f]
        n = cv2.undistortPoints(np.array([[[u, v]]], float), np.array(r["K"], float), np.array(r["distCoeffs"], float)).ravel()
        d = cv2.Rodrigues(np.array(r["rvec"], float))[0].T @ np.array([n[0], n[1], 1.0])
        return math.degrees(math.atan2(d[0], d[1])) % 360.0

    def project(self, f, X_model, psi):
        """Model points (turned frame, upright at the origin) -> pixels of frame f."""
        r = self.rows[f]
        a = math.radians(psi)
        back = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.0]])
        X = (np.atleast_2d(X_model) - TM.M0) @ back.T / TM.K + TM.F
        return cv2.projectPoints(X, np.array(r["rvec"], float), np.array(r["tvec"], float).reshape(3, 1),
                                 np.array(r["K"], float), np.array(r["distCoeffs"], float))[0].reshape(-1, 2)


def robust_line(ys, xs, floor):
    keep = np.ones(len(ys), bool)
    for _ in range(6):
        coef = np.linalg.lstsq(np.stack([np.ones(keep.sum()), ys[keep]], 1), xs[keep], rcond=None)[0]
        res = xs - coef[0] - coef[1] * ys
        s = max(floor, 1.4826 * float(np.median(np.abs(res[keep]))))
        keep = np.abs(res) < 2.5 * s
    y = float(ys[keep].mean())
    return float(coef[0] + coef[1] * y), y, float(s), int(keep.sum())


def edge_peak(g, lo, hi, sign):
    seg = sign * g[lo:hi]
    i = int(np.argmax(seg)) + lo
    if i <= lo or i >= hi - 1:
        return None
    a, b, c = sign * g[i - 1], sign * g[i], sign * g[i + 1]
    if b <= 1.5:
        return None
    return i + (0.5 * (a - c) / (a - 2 * b + c) if a - 2 * b + c != 0 else 0.0)


def read_edges(gray, view):
    """The middle of a dark upright thing: per row its two sides (strongest opposite gradients), then a robust line."""
    (l0, l1), (r0, r1) = view["edges"]
    (y0, y1), reach = view["rows"], view["reach"]
    ys, mids = [], []
    for y in range(y0, y1 + 1):
        t = (y - y0) / max(1, y1 - y0)
        g = np.gradient(gray[y])
        left, right = l0 + (l1 - l0) * t, r0 + (r1 - r0) * t
        a = edge_peak(g, int(left - reach), int(left + reach) + 1, -1)
        b = edge_peak(g, int(right - reach), int(right + reach) + 1, +1)
        if a is not None and b is not None and b - a > 1:
            ys.append(y)
            mids.append((a + b) / 2)
    return robust_line(np.array(ys, float), np.array(mids), 0.2)


def read_dip(gray, view, half=7):
    """The middle of a very thin dark line on a flat sky: its darkness-weighted centre per row, then a robust line."""
    ys, xs = [], []
    for y in range(view["rows"][0], view["rows"][1] + 1):
        lo, hi = int(view["dip"]) - half, int(view["dip"]) + half + 1
        seg = gray[y, lo:hi].astype(float)
        sky = np.median(np.r_[gray[y, lo - 6:lo], gray[y, hi:hi + 6]])
        w = np.clip(sky - seg - 0.25 * (sky - seg.min()), 0, None)
        if w.sum() > 5:
            ys.append(y)
            xs.append(lo + float((w * np.arange(len(seg))).sum() / w.sum()))
    return robust_line(np.array(ys, float), np.array(xs), 0.15)


def measure(target, frames):
    out = []
    for view in target["views"]:
        f = view["frame"]
        if "pixel" in view:
            u, v, scatter, n, sd_px = view["pixel"][0], view["pixel"][1], None, 1, view["pick_sd_px"]
        else:
            u, v, scatter, n = (read_edges if "edges" in view else read_dip)(frames.gray(f), view)
            sd_px = 0.5
        out.append(dict(frame=f, u=round(u, 2), v=round(v, 1), bearing_v4=round(frames.bearing(f, u, v), 3),
                        rows=n, scatter_px=None if scatter is None else round(scatter, 2), sd_px=sd_px))
    return out


def solve(targets, frames, cfg, free_upright=True, prior=True):
    """Least squares for (psi, upright x, upright y)."""
    prior_m = cfg["upright_prior_m"]
    p = np.array([2.0, 0.0, 0.0])
    idx = [0, 1, 2] if free_upright else [0]

    def one(q, t):
        f = t["measured"][0]["frame"]
        seen = np.degrees(np.angle(np.mean([np.exp(1j * np.radians(m["bearing_v4"])) for m in t["measured"]]))) % 360.0
        v = np.array(t["map_xy"]) - frames.camera_xy(f, q[0], q[1:])
        dist = float(np.linalg.norm(v))
        err = (math.degrees(math.atan2(v[0], v[1])) - q[0] - seen + 180.0) % 360.0 - 180.0
        fx = frames.rows[f]["K"][0][0]
        sd = math.sqrt(math.degrees(t["map_sd_m"] / dist) ** 2 + math.degrees(t["measured"][0]["sd_px"] / fx) ** 2 + cfg["pose_sd_deg"] ** 2)
        return err, sd, dist

    for _ in range(30):
        r, J = [], []
        for t in targets:
            err, sd, _ = one(p, t)
            r.append(err / sd)
            row = []
            for i in idx:
                q = p.copy()
                q[i] += 1e-4
                row.append((one(q, t)[0] - err) / 1e-4 / sd)
            J.append(row)
        if prior and free_upright:
            for i in (1, 2):
                r.append(p[i] / prior_m)
                J.append([1.0 / prior_m if j == i else 0.0 for j in idx])
        r, J = np.array(r), np.array(J)
        step = np.linalg.lstsq(J, -r, rcond=None)[0]
        p[idx] += step
        if np.abs(step).max() < 1e-9:
            break
    sd = np.zeros(3)
    sd[idx] = np.sqrt(np.diag(np.linalg.inv(J.T @ J)))
    chi = float((r ** 2).sum()) / max(1, len(r) - len(idx))
    per = []
    for t in targets:
        err, s, dist = one(p, t)
        alone = p[0] + one(np.array([p[0], 0.0, 0.0]), t)[0]
        per.append(dict(id=t["id"], distance_m=round(dist), residual_deg=round(err, 2), sigma_deg=round(s, 2), alone_deg=round(alone, 2)))
    return dict(psi=round(float(p[0]), 3), psi_sd=round(float(sd[0]), 3), upright=[round(float(p[1]), 2), round(float(p[2]), 2)],
                upright_sd=[round(float(sd[1]), 2), round(float(sd[2]), 2)], chi2_per_dof=round(chi, 2), n=len(targets), targets=per)


def registry_wall(cfg):
    """Compass bearing mod 45 of the mill's own north wall in the registry (3D BAG footprint)."""
    d = json.loads((ROOT / cfg["registry_wall"]["file"]).read_text())
    f = d.get("feature", d)
    tr = d.get("metadata", {}).get("transform") or d.get("transform") or f.get("transform")
    V = np.array(f["vertices"], float) * np.array(tr["scale"]) + np.array(tr["translate"])
    origin = np.array([116312.2, 498741.13])
    best = None
    for obj in f["CityObjects"].values():
        for g in obj.get("geometry", []):
            if str(g.get("lod")) != "0":
                continue
            for surf in g["boundaries"]:
                P = V[surf[0]][:, :2] - origin
                for i in range(len(P)):
                    a, b = P[i], P[(i + 1) % len(P)]
                    e, mid = b - a, (a + b) / 2
                    n = np.array([e[1], -e[0]]) / np.linalg.norm(e)
                    n = n if n @ mid > 0 else -n
                    if np.linalg.norm(mid) < 6.5 and mid[1] > 0:
                        best = dict(bearing=round(math.degrees(math.atan2(n[0], n[1])) % 360.0, 2), length_m=round(float(np.linalg.norm(e)), 2))
    best["mod45"] = round(best["bearing"] % 45.0, 2)
    return best


def picture(targets, frames, fit, path):
    tiles = []
    for t in targets:
        m = t["measured"][0]
        f, u, v = m["frame"], m["u"], m["v"]
        img = frames.image(f)
        zs = np.linspace(-2.0, 20.0, 45)
        for upright, colour in (((0.0, 0.0), GREY), (fit["upright"], SKY)):        # the turn alone, then as fitted
            x, y = np.array(t["map_xy"]) - np.array(upright)
            q = frames.project(f, np.stack([np.full_like(zs, x), np.full_like(zs, y), zs], 1), fit["psi"])
            cv2.polylines(img, [q.astype(np.int32)], False, colour, 1, cv2.LINE_AA)
        for view in t["measured"]:
            if view["frame"] == f:
                cv2.drawMarker(img, (int(round(view["u"])), int(round(view["v"]))), VERMILLION, cv2.MARKER_TILTED_CROSS, 14, 1, cv2.LINE_AA)
        x0, y0 = int(np.clip(u - 160, 0, img.shape[1] - 320)), int(np.clip(v - 120, 0, img.shape[0] - 240))
        crop = cv2.resize(img[y0:y0 + 240, x0:x0 + 320], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        cv2.rectangle(crop, (0, 0), (640, 26), (0, 0, 0), -1)
        cv2.putText(crop, f"{t['id']}  f{f}{'  (check only)' if t.get('check_only') else ''}", (6, 19), 0, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(crop)
    while len(tiles) % 2:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.concatenate([tiles[i], np.zeros((tiles[0].shape[0], 6, 3), np.uint8), tiles[i + 1]], 1) for i in range(0, len(tiles), 2)]
    cv2.imwrite(str(path), np.concatenate([np.concatenate([r, np.zeros((6, r.shape[1], 3), np.uint8)]) for r in rows]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--picks", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = json.loads(Path(a.picks).read_text())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    frames = Frames(cfg)
    for t in cfg["targets"]:
        t["measured"] = measure(t, frames)
    fitted = [t for t in cfg["targets"] if not t.get("check_only")]
    main_fit = solve(fitted, frames, cfg)
    variants = {
        "upright free": solve(fitted, frames, cfg, prior=False),
        "upright held at the model's origin": solve(fitted, frames, cfg, free_upright=False),
        "far chimneys only, upright at the origin": solve([t for t in fitted if t["id"].startswith("chimney")], frames, cfg, free_upright=False),
        "with the check-only chimney": solve(cfg["targets"], frames, cfg),
    }
    for t in fitted:
        variants[f"without {t['id']}"] = solve([o for o in fitted if o is not t], frames, cfg)
    wall = registry_wall(cfg)
    psi = main_fit["psi"]
    check_wall = round(wall["mod45"] - cfg["v4_wall_fit_face_deg"] % 45.0, 2)
    result = dict(main=main_fit, variants=variants, registry_north_wall=wall, psi_from_that_wall_deg=check_wall,
                  truemetres_heading=TM.HEADING, measured={t["id"]: t["measured"] for t in cfg["targets"]})
    (out / "heading.json").write_text(json.dumps(result, indent=1) + "\n")
    picture(cfg["targets"], frames, main_fit, out / "heading.png")
    md = ["# Walk 1's compass against map north", "",
          f"**True bearing = v4 bearing + {psi:.2f} ± {main_fit['psi_sd']:.2f}°** ({main_fit['n']} targets, 72 to 727 m, chi² {main_fit['chi2_per_dof']}); "
          f"`truemetres.HEADING` is {TM.HEADING}.", "",
          f"The same fit puts the upright at ({main_fit['upright'][0]:+.2f}, {main_fit['upright'][1]:+.2f}) ± ({main_fit['upright_sd'][0]}, {main_fit['upright_sd'][1]}) m "
          "from the model's origin (the mill's place on its site; not applied).", "",
          f"Not in the fit: the mill's own registry wall ({wall['length_m']} m) faces {wall['bearing']}° (= {wall['mod45']} mod 45); the v4 wall fit's faces are "
          f"{cfg['v4_wall_fit_face_deg']} mod 45, so that wall alone says {check_wall:+.2f}°.", "",
          "| target | distance | residual | sigma | alone (upright at the origin) |", "|---|---|---|---|---|"]
    md += [f"| {r['id']} | {r['distance_m']} m | {r['residual_deg']:+.2f}° | {r['sigma_deg']} | {r['alone_deg']:+.2f}° |" for r in main_fit["targets"]]
    md += ["", "| variant | heading | upright | chi² |", "|---|---|---|---|"]
    md += [f"| {k} | {v['psi']:+.2f} ± {v['psi_sd']:.2f} | ({v['upright'][0]:+.2f}, {v['upright'][1]:+.2f}) | {v['chi2_per_dof']} |" for k, v in variants.items()]
    (out / "heading.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()

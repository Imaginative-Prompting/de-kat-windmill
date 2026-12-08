"""Which model parts were moving while it was filmed: the optical flow minus the flow a standing scene would give.

  motion_check.py views --workspace <ws> ... --cameras <v4 cameras.json> --out <views.json>
      frame pairs 2-6 frames apart from the workspaces' images (spread over them) and their cameras, to ray cast.
  motion_check.py score --views <views.json> --raycast <dir> [--people dir] --out <motion.json>
      DIS flow from the first to the second frame of each pair, checked backwards; per part (px at 960 wide):
      off epipolar: how far the flow lands from the epipolar line (75th percentile of the part's pixels, median over pairs):
      poses only, no depth; a standing thing stays on it, a turning one leaves it.
      left px: the flow minus the one predicted from the model's depth (also grows where the model is wrong).
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pycolmap


def intrinsics(ws):
    rec = pycolmap.Reconstruction(str(Path(ws) / "sparse"))
    cam = next(iter(rec.cameras.values()))
    fx, fy, cx, cy = cam.params[:4] if len(cam.params) >= 4 else (cam.params[0], cam.params[0], cam.params[1], cam.params[2])
    return (fx, fy, cx, cy), cam.width, cam.height


def cmd_views(a):
    rows = {r["frame"]: r for r in json.loads(Path(a.cameras).read_text())["frames"]}
    views, pairs = [], []
    for ws in a.workspace:
        (fx, fy, cx, cy), w, h = intrinsics(ws)
        frames = sorted(int(p.stem[1:7]) for p in (Path(ws) / "images").glob("f*.jpg"))
        frames = [f for f in frames if rows.get(f, {}).get("reliable")]
        cand = [(f, g) for f, g in zip(frames, frames[1:]) if 2 <= g - f <= 6]
        take = [cand[int(i)] for i in np.linspace(0, len(cand) - 1, min(a.per_workspace, len(cand)))] if cand else []
        for f, g in take:
            pairs.append(dict(ws=ws, first=f, second=g))
            for fr in (f, g):
                R = cv2.Rodrigues(np.array(rows[fr]["rvec"], float))[0]
                V = np.eye(4)
                V[:3, :3], V[:3, 3] = R, -R @ np.array(rows[fr]["pos"], float)
                views.append(dict(name=f"m{fr:06d}", frame=fr, viewmat=V.tolist(), K=[[fx, 0, cx], [0, fy, cy], [0, 0, 1]],
                                  width=w, height=h))
    seen, unique = set(), []
    for v in views:
        if v["name"] not in seen:
            seen.add(v["name"])
            unique.append(v)
    Path(a.out).write_text(json.dumps(dict(views=unique, pairs=pairs)))
    print(f"{len(pairs)} pairs, {len(unique)} cameras -> {a.out}")


def cmd_score(a):
    spec = json.loads(Path(a.views).read_text())
    cam = {v["frame"]: v for v in spec["views"]}
    meta = json.loads((Path(a.raycast) / "parts.json").read_text())
    names, moving = meta["names"], meta["moving"]
    per = {}                                                   # part -> list of (median left-over, pixels, piece, predicted flow)
    for p in spec["pairs"]:
        f, g = p["first"], p["second"]
        d = np.load(Path(a.raycast) / f"m{f:06d}.npz")
        depth, ids = d["depth"], d["part"]
        h, w = depth.shape
        img = [cv2.resize(cv2.imread(str(Path(p["ws"]) / "images" / f"f{x:06d}.jpg"), 0), (w, h), interpolation=cv2.INTER_AREA)
               for x in (f, g)]
        dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        fwd = dis.calc(img[0], img[1], None)
        bwd = dis.calc(img[1], img[0], None)
        y, x = np.mgrid[0:h, 0:w].astype(np.float32)
        back = cv2.remap(bwd, x + fwd[..., 0], y + fwd[..., 1], cv2.INTER_LINEAR, borderValue=(1e3, 1e3))
        good = np.linalg.norm(fwd + back, axis=2) < 1.0
        v, u = cam[f], cam[g]
        K = np.array(v["K"], float)
        s = np.array([w / v["width"], h / v["height"]])
        fx, fy, cx, cy = K[0, 0] * s[0], K[1, 1] * s[1], K[0, 2] * s[0], K[1, 2] * s[1]
        V0, V1 = np.array(v["viewmat"]), np.array(u["viewmat"])
        X = np.stack([(x + 0.5 - cx) / fx * depth, (y + 0.5 - cy) / fy * depth, depth], -1).reshape(-1, 3)
        Xw = (X - V0[:3, 3]) @ V0[:3, :3]
        X1 = Xw @ V1[:3, :3].T + V1[:3, 3]
        z1 = np.maximum(X1[:, 2], 1e-6)
        pred = np.stack([X1[:, 0] / z1 * fx + cx - 0.5, X1[:, 1] / z1 * fy + cy - 0.5], -1).reshape(h, w, 2)
        pred = pred - np.stack([x, y], -1)
        left = np.linalg.norm(fwd - pred, axis=2)
        # off the epipolar line: needs the two poses only, no depth, so a wrong model cannot fake it
        R01 = V1[:3, :3] @ V0[:3, :3].T
        t01 = V1[:3, 3] - R01 @ V0[:3, 3]
        base = float(np.linalg.norm(t01))
        Ki = np.linalg.inv(np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]]))
        tx = np.array([[0, -t01[2], t01[1]], [t01[2], 0, -t01[0]], [-t01[1], t01[0], 0]])
        F = Ki.T @ tx @ R01 @ Ki
        p0 = np.stack([x + 0.5, y + 0.5, np.ones_like(x)], -1).reshape(-1, 3)
        p1 = np.stack([x + 0.5 + fwd[..., 0], y + 0.5 + fwd[..., 1], np.ones_like(x)], -1).reshape(-1, 3)
        line = p0 @ F.T
        off = (np.abs(np.sum(line * p1, 1)) / np.maximum(np.linalg.norm(line[:, :2], axis=1), 1e-12)).reshape(h, w)
        ok = good & (depth > 0.3) & (X1[:, 2].reshape(h, w) > 0.3)
        if a.people:
            mp = Path(a.people) / f"{f:06d}.png"
            if mp.exists():
                m = cv2.resize(cv2.imread(str(mp), 0), (w, h)) > 127
                ok &= cv2.dilate(m.astype(np.uint8), np.ones((9, 9), np.uint8)) == 0
        for i in np.unique(ids[ok]):
            if i == 0:
                continue
            m = ok & (ids == i)
            if m.sum() < 400:
                continue
            per.setdefault(int(i), []).append((float(np.median(left[m])), int(m.sum()), int(f >= 978),
                                               float(np.median(np.linalg.norm(pred[m], axis=1))),
                                               float(np.percentile(off[m], 75)), base))
    rows = []
    for i, obs in per.items():
        med = np.array([o[0] for o in obs])
        ep = np.array([o[4] for o in obs if o[5] >= 0.02])      # below 2 cm of camera travel the epipolar line is noise
        rows.append(dict(part=names[i - 1], turns_with=moving[i - 1] or None, pairs=len(obs), epipolar_pairs=len(ep),
                         off_epipolar_px=round(float(np.median(ep)), 2) if len(ep) else None,
                         off_epipolar_over_2px=int((ep > 2).sum()),
                         leftover_px=round(float(np.median(med)), 2), leftover_px_max=round(float(med.max()), 2),
                         camera_flow_px=round(float(np.median([o[3] for o in obs])), 1),
                         drive_pairs=int(sum(o[2] for o in obs))))
    rows.sort(key=lambda r: -(r["off_epipolar_px"] or 0))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(dict(pairs=len(spec["pairs"]), parts=rows), indent=1))
    print(f"{'part':44s} {'off epi':>7s} {'>2px':>5s} {'pairs':>5s} {'left px':>7s}  turns with")
    for r in rows:
        if r["epipolar_pairs"] >= 3:
            print(f"{r['part']:44s} {r['off_epipolar_px']:7.2f} {r['off_epipolar_over_2px']:5d} {r['epipolar_pairs']:5d} "
                  f"{r['leftover_px']:7.2f}  {r['turns_with'] or ''}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("views")
    p.add_argument("--workspace", action="append", required=True)
    p.add_argument("--cameras", required=True)
    p.add_argument("--per-workspace", type=int, default=16)
    p.add_argument("--out", required=True)
    p = sub.add_parser("score")
    p.add_argument("--views", required=True)
    p.add_argument("--raycast", required=True)
    p.add_argument("--people")
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    {"views": cmd_views, "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    main()

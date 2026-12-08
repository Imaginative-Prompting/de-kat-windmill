"""Where do flat things (signs, pictures) really sit? Depth cannot say: a board slid along its own wall still lies on it.

  flat_check.py crops --data <splat job in/data> --glb <model.glb> --moves <replace.json> --parts part[:drive|:stair],... --out <dir>
      three sharp, well-spread, face-on views of each part: crops around where the part should appear (its model centre
      moved with the drive or stair cameras), with pixel rulers, to pick the real thing on.
  flat_check.py solve --workspace <ws> --world <world.json> [--workspace <ws2> --world <world2.json>] --points <points.ply>
      --glb <...> --picks picks.json --moves <replace.json> --out measured.json
      picks.json {"points": {part: pick}}, pixels in the full undistorted frame. A pick is one of
        {"views": [[frame, u, v], ...]}                 the same centre in two or more frames: triangulated;
        {"frame": f, "corners": [TL, TR, BR, BL]}       the board's corners in one sharp frame: their rays meet a plane
                                                        fitted to the dense stereo points inside the outline (gives size);
        {"frame": f, "top": [TL, TR], "region": quad}   the same where only the top edge shows (plane from "region").
      Both kinds may be given: the triangulation is then the cross-check. Where stereo has too little on the board (glass),
      "splat_depth": <median depth npz of that frame> gives the plane's direction and "anchor": [[frame, u, v], ...] (one
      point of the board in far-apart frames) its position. "move" ("drive" | "stair") says which camera frame the part was
      placed through. Reports position (and size) against the model, as built and moved.

Cameras: the reconstruction workspaces in their world metres (the frame of the dense points), so a pick and the stereo
depth agree. 'crops' uses the splat job's copy of the same images.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pycolmap

import glb as glbio
from plyio import read_ply

ROOT = Path(__file__).resolve().parents[2]                       # the repo root


def workspace_cameras(pairs):
    """{frame number: camera} over the (workspace, world) pairs, in world metres, with each frame's image path."""
    from fit import cams_world
    out = {}
    for ws, world in pairs:
        for c in cams_world(ws, world):
            out[int(c["name"][1:7])] = dict(c, image=Path(ws) / "images" / c["name"])
    return out


def cameras(data):
    rec = pycolmap.Reconstruction(str(Path(data) / "sparse" / "0"))
    out = {}
    for im in rec.images.values():
        c = rec.cameras[im.camera_id]
        fx, fy, cx, cy = c.params[:4]
        R = im.cam_from_world().rotation.matrix()
        out[int(im.name[1:7])] = dict(name=im.name, R=R, C=np.asarray(im.projection_center()), K=(fx, fy, cx, cy),
                                      w=c.width, h=c.height)
    return out


def centre_and_face(tris):
    """Bounding-box centre of a part and the area-weighted normal of its largest face direction."""
    v = tris.reshape(-1, 3)
    centre = (v.min(0) + v.max(0)) / 2
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    big = n[np.argmax(np.linalg.norm(n, axis=1))]
    big = big / np.linalg.norm(big)
    return centre, big


def moved(T, P):
    return T["scale"] * np.array(T["R"]) @ P + np.array(T["t"])


def project(c, P):
    X = c["R"] @ (P - c["C"])
    fx, fy, cx, cy = c["K"]
    return np.array([fx * X[0] / X[2] + cx, fy * X[1] / X[2] + cy]), X[2]


def cmd_crops(a):
    cams = cameras(a.data)
    tris = glbio.load(a.glb)
    moves = json.loads(Path(a.moves).read_text())["transforms"]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for spec in a.parts.split(","):
        name, how = spec.rsplit(":", 1) if spec.endswith((":drive", ":stair")) else (spec, "drive")
        T = moves[how]
        centre, face = centre_and_face(tris[name])
        guess = moved(T, centre)
        face = np.array(T["R"]) @ face
        cand = []
        for f, c in cams.items():
            uv, z = project(c, guess)
            if not (0.4 < z < 6 and 120 < uv[0] < c["w"] - 120 and 120 < uv[1] < c["h"] - 120):
                continue
            view = c["C"] - guess
            facing = abs(float(view @ face)) / np.linalg.norm(view)
            if facing < 0.35:
                continue
            img = cv2.imread(str(Path(a.data) / "images" / c["name"]), cv2.IMREAD_GRAYSCALE)
            x, y = int(uv[0]), int(uv[1])
            sharp = cv2.Laplacian(img[max(y - 110, 0):y + 110, max(x - 110, 0):x + 110], cv2.CV_64F).var()
            cand.append((sharp * facing / max(z, 0.8), f, uv, z))
        chosen = []
        for score, f, uv, z in sorted(cand, reverse=True, key=lambda t: t[0]):
            if all(np.linalg.norm(cams[f]["C"] - cams[g]["C"]) > 0.25 for _, g, _, _ in chosen):
                chosen.append((score, f, uv, z))
            if len(chosen) == 3:
                break
        if not chosen:
            print(f"{name}: no view of it")
            continue
        tiles, frame_of = [], []
        for _, f, uv, z in chosen:
            img = cv2.imread(str(Path(a.data) / "images" / cams[f]["name"]))
            half = int(np.clip(0.55 * cams[f]["K"][0] / z, 170, 420))
            x0, y0 = int(uv[0]) - half, int(uv[1]) - half
            crop = cv2.copyMakeBorder(img, half, half, half, half, cv2.BORDER_CONSTANT)[y0 + half:y0 + 3 * half, x0 + half:x0 + 3 * half]
            scale = 800 / (2 * half)
            tile = cv2.resize(crop, (800, 800), interpolation=cv2.INTER_CUBIC)
            step = 20 if half <= 220 else 50
            for u in range((x0 // step + 1) * step, x0 + 2 * half, step):
                X = int((u - x0) * scale)
                cv2.line(tile, (X, 0), (X, 12), (0, 255, 255), 1)
                if (u // step) % 2 == 0:
                    cv2.putText(tile, str(u), (X - 16, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 255), 1)
            for v in range((y0 // step + 1) * step, y0 + 2 * half, step):
                Y = int((v - y0) * scale)
                cv2.line(tile, (0, Y), (12, Y), (0, 255, 255), 1)
                if (v // step) % 2 == 0:
                    cv2.putText(tile, str(v), (14, Y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 255), 1)
            cv2.putText(tile, f"{name} f{f} {z:.2f} m", (60, 790), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
            tiles.append(tile)
            frame_of.append(dict(frame=f, x0=x0, y0=y0, image_px_per_tile_px=1 / scale))
        while len(tiles) < 3:
            tiles.append(np.zeros((800, 800, 3), np.uint8))
        p = out / f"{name.split(':')[1]}.png"
        cv2.imwrite(str(p), np.concatenate(tiles, 1))
        (out / f"{name.split(':')[1]}.json").write_text(json.dumps(frame_of) + "\n")
        print(f"{p}: " + "; ".join(f"f{t['frame']} x0 {t['x0']} y0 {t['y0']} s {t['image_px_per_tile_px']:.4f}" for t in frame_of))


def triangulate(cams, views):
    A, b = [], []
    for f, u, v in views:
        c = cams[f]
        fx, fy, cx, cy = c["K"]
        d = c["R"].T @ np.array([(u - cx) / fx, (v - cy) / fy, 1.0])
        d /= np.linalg.norm(d)
        M = np.eye(3) - np.outer(d, d)
        A.append(M)
        b.append(M @ c["C"])
    X = np.linalg.solve(sum(A), sum(b))
    for _ in range(10):
        J, r = [], []
        for f, u, v in views:
            uv, _ = project(cams[f], X)
            r += list(uv - [u, v])
            J.append(np.stack([(project(cams[f], X + h)[0] - uv) / 1e-5 for h in np.eye(3) * 1e-5], 1))
        X = X - np.linalg.lstsq(np.concatenate(J), np.array(r), rcond=None)[0]
    err = [float(np.linalg.norm(project(cams[f], X)[0] - [u, v])) for f, u, v in views]
    base = max(np.linalg.norm(cams[f]["C"] - cams[g]["C"]) for f, _, _ in views for g, _, _ in views)
    return X, err, float(base)


def board_plane(cam, quad, P, tol=0.015, seed=0):
    """The plane of the board seen inside an image quad: RANSAC over the dense points projecting into the quad (shrunk by
    an eighth, away from frame edges), nearest surface first. Returns (normal, point on it, inliers, rms)."""
    quad = np.array(quad, float)
    inner = quad.mean(0) + (quad - quad.mean(0)) * 0.875
    X = (P - cam["C"]) @ cam["R"].T
    fx, fy, cx, cy = cam["K"]
    front = X[:, 2] > 0.2
    u = np.where(front, fx * X[:, 0] / np.where(front, X[:, 2], 1) + cx, -1)
    v = np.where(front, fy * X[:, 1] / np.where(front, X[:, 2], 1) + cy, -1)
    mask = np.zeros((cam["h"], cam["w"]), np.uint8)
    cv2.fillConvexPoly(mask, inner.round().astype(np.int32), 1)
    on = front & (u >= 0) & (u < cam["w"] - 0.5) & (v >= 0) & (v < cam["h"] - 0.5)
    i = np.flatnonzero(on)
    i = i[mask[v[i].astype(int), u[i].astype(int)] == 1]
    if len(i) < 50:
        raise SystemExit(f"only {len(i)} dense points inside the picked outline")
    cell = (v[i] // 8).astype(np.int64) * 10_000 + (u[i] // 8).astype(np.int64)     # nothing seen through the board
    order = np.lexsort((X[i, 2], cell))
    first = np.r_[True, np.diff(cell[order]) != 0]
    near = np.empty(len(i))
    near[order] = np.repeat(X[i[order][first], 2], np.diff(np.r_[np.flatnonzero(first), len(i)]))
    Q = P[i[X[i, 2] <= near + 0.06]]
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(1500):
        a, b, c = Q[rng.choice(len(Q), 3, replace=False)]
        n = np.cross(b - a, c - a)
        L = np.linalg.norm(n)
        if L < 1e-5:
            continue
        inl = np.abs((Q - a) @ (n / L)) < tol
        if best is None or inl.sum() > best.sum():
            best = inl
    for _ in range(3):
        m = Q[best].mean(0)
        n = np.linalg.svd(Q[best] - m, full_matrices=False)[2][2]
        best = np.abs((Q - m) @ n) < tol
    return n, m, int(best.sum()), float(np.sqrt(np.mean(((Q[best] - m) @ n) ** 2)))


def splat_points(npz):
    """World points of a splat median-depth render (splat_median.py: <job>/out/renders/<view>.npz, <job>/in/cameras.json),
    for boards the stereo cannot hold (glass, plain paint)."""
    npz = Path(npz)
    view = next(v for v in json.loads((npz.parents[2] / "in" / "cameras.json").read_text())["views"] if v["name"] == npz.stem)
    z = np.load(npz)["depth"]
    h, w = z.shape
    V, K = np.array(view["viewmat"]), np.array(view["K"], float)
    k, kh = w / view["width"], h / view["height"]
    y, x = np.nonzero(z > 0.2)
    ray = np.stack([(x + 0.5 - K[0, 2] * k) / (K[0, 0] * k), (y + 0.5 - K[1, 2] * kh) / (K[1, 1] * kh), np.ones(len(x))], 1)
    return (ray * z[y, x][:, None] - V[:3, 3]) @ V[:3, :3]


def on_plane(cam, uv, n, p0):
    """Where the pixel's ray meets the plane."""
    fx, fy, cx, cy = cam["K"]
    d = cam["R"].T @ np.array([(uv[0] - cx) / fx, (uv[1] - cy) / fy, 1.0])
    return cam["C"] + d * float((p0 - cam["C"]) @ n / (d @ n))


def model_board(tris):
    """Centre, width, height and the in-plane up direction of a model board (extents along its largest face's own axes)."""
    centre, n = centre_and_face(tris)
    up = np.array([0.0, 0.0, 1.0]) - n[2] * n
    up /= np.linalg.norm(up)
    side = np.cross(up, n)
    v = tris.reshape(-1, 3)
    return centre, float(np.ptp(v @ side)), float(np.ptp(v @ up)), up


def solve_one(name, pick, cams, P, tris, moves):
    cm = lambda v: np.round(100 * np.asarray(v), 1).tolist()
    centre, width, height, up = model_board(tris[name])
    T = moves[pick["move"]]
    r = dict(move=pick["move"], note=pick.get("note", ""), model_centre=np.round(centre, 3).tolist(),
             model_size_cm=[round(100 * width), round(100 * height)])
    tri = None
    if "views" in pick:
        tri, err, base = triangulate(cams, pick["views"])
        r.update(views=len(pick["views"]), reprojection_px=[round(e, 1) for e in err], baseline_m=round(base, 2),
                 triangulated=np.round(tri, 3).tolist())
        measured, ours, what = tri, centre, "centre"
        frames = [v[0] for v in pick["views"]]
    if "frame" in pick:
        cam = cams[pick["frame"]]
        quad = pick.get("region", pick.get("corners"))
        source = splat_points(ROOT / pick["splat_depth"]) if "splat_depth" in pick else P
        n, p0, inliers, rms = board_plane(cam, quad, source)
        r.update(plane_from="splat depth" if "splat_depth" in pick else "stereo points", plane_points=inliers,
                 plane_rms_cm=round(100 * rms, 1))
        if "anchor" in pick:    # one point of the board seen from far apart: the plane keeps its direction, moves through it
            anchor, err, base = triangulate(cams, pick["anchor"])
            r.update(anchor_off_plane_cm=round(100 * abs(float((anchor - p0) @ n)) / float(np.linalg.norm(n)), 1),
                     anchor_reprojection_px=[round(e, 1) for e in err], anchor_baseline_m=round(base, 2))
            p0 = anchor
        frames = [pick["frame"]] + [v[0] for v in pick.get("views", [])] + [v[0] for v in pick.get("anchor", [])]
        if "corners" in pick:
            C = [on_plane(cam, uv, n, p0) for uv in pick["corners"]]
            measured, ours, what = np.mean(C, 0), centre, "centre"
            w = (np.linalg.norm(C[1] - C[0]) + np.linalg.norm(C[2] - C[3])) / 2
            h = (np.linalg.norm(C[3] - C[0]) + np.linalg.norm(C[2] - C[1])) / 2
            r.update(size_cm=[round(100 * w), round(100 * h)])
        else:
            C = [on_plane(cam, uv, n, p0) for uv in pick["top"]]
            measured, ours, what = np.mean(C, 0), centre + up * height / 2, "top edge"
            r.update(size_cm=[round(100 * np.linalg.norm(C[1] - C[0])), None])
        if tri is not None and what == "centre":
            r["frames_vs_stereo_cm"] = round(100 * float(np.linalg.norm(tri - measured)), 1)
    outline = {}
    if "corners" in pick:
        outline["real"] = [np.round(c, 3).tolist() for c in C]
    elif "top" in pick:
        outline["real"] = [np.round(c, 3).tolist() for c in C]
    side = np.cross(up, centre_and_face(tris[name])[1])
    ring = [(-1, 1), (1, 1), (1, -1), (-1, -1)]          # TL TR BR BL, matching the picks
    outline["ours"] = [np.round(centre + side * a * width / 2 + up * b * height / 2, 3).tolist() for a, b in ring]
    r["outline"] = outline
    shifted_centre = T["scale"] * np.array(T["R"]) @ ours + np.array(T["t"])
    r.update(what=what, frames=list(dict.fromkeys(frames)), measured=np.round(measured, 3).tolist(),
             off_as_built_cm=cm(measured - ours), off_as_built_norm_cm=round(100 * float(np.linalg.norm(measured - ours)), 1),
             off_after_move_cm=cm(measured - shifted_centre),
             off_after_move_norm_cm=round(100 * float(np.linalg.norm(measured - shifted_centre)), 1))
    return r


REAL, OURS = (233, 180, 86), (0, 159, 230)              # sky blue, orange (Okabe-Ito), BGR


def sheet(path, results, picks, cams):
    """One row a board: the frame it was measured on and a second frame, with the measured outline (blue; a cross for a
    point) and our model's outline (orange) projected into each. The second frame is the check: nothing was sized on it."""
    rows = []
    for name, r in results.items():
        pick = picks[name]
        frames = [pick["frame"]] if "frame" in pick else [pick["views"][0][0]]
        other = [pick["check_frame"]] if "check_frame" in pick else [v[0] for v in pick.get("anchor", pick.get("views", []))]
        frames += [f for f in other if f != frames[0]][:1]
        pts = [np.array(p) for p in r["outline"].get("real", [r["measured"]])]
        tiles = []
        for f in frames:
            c = cams[f]
            img = cv2.imread(str(c["image"]))
            seen = []
            for key, P, colour in (("ours", [np.array(p) for p in r["outline"]["ours"]], OURS), ("real", pts, REAL)):
                uv = [project(c, p) for p in P]
                if any(z < 0.1 for _, z in uv):
                    continue
                q = np.array([u for u, _ in uv]).round().astype(np.int32)
                seen.append(q)
                if len(q) == 1:
                    cv2.drawMarker(img, tuple(q[0]), colour, cv2.MARKER_CROSS, 34, 2)
                else:
                    cv2.polylines(img, [q], len(q) > 2, colour, 2, cv2.LINE_AA)
            q = seen[-1]                                    # centre the crop on the real thing
            cx, cy = q.mean(0).astype(int)
            half = int(np.clip(1.1 * max(np.ptp(q[:, 0]), np.ptp(q[:, 1]), 200), 260, 520))
            pad = cv2.copyMakeBorder(img, half, half, half, half, cv2.BORDER_CONSTANT)
            x0, y0 = np.clip(cx, 0, c["w"] - 1), np.clip(cy, 0, c["h"] - 1)
            tile = cv2.resize(pad[y0:y0 + 2 * half, x0:x0 + 2 * half], (640, 640), interpolation=cv2.INTER_AREA)
            role = "measured on" if f == frames[0] else "check"
            cv2.putText(tile, f"f{f} ({role})", (10, 628), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(tile)
        while len(tiles) < 2:
            tiles.append(np.zeros((640, 640, 3), np.uint8))
        strip = np.concatenate(tiles, 1)
        size = f"; real {r['size_cm'][0]} x {r['size_cm'][1] or '?'} cm, ours {r['model_size_cm'][0]} x {r['model_size_cm'][1]}" if "size_cm" in r else ""
        cv2.putText(strip, f"{name}: {r['what']} off {r['off_as_built_norm_cm']:.0f} cm{size}", (10, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
        rows.append(strip)
    head = np.zeros((40, 1280, 3), np.uint8)
    cv2.putText(head, "blue: measured from the frames    orange: our model", (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), np.concatenate([head] + rows, 0))


def cmd_solve(a):
    cams = workspace_cameras(zip(a.workspace, a.world))
    tris = glbio.load(a.glb)
    moves = json.loads(Path(a.moves).read_text())["transforms"]
    d = read_ply(a.points)
    P = np.stack([d["x"], d["y"], d["z"]], 1).astype(float)[d["confidence"] >= 0.3]
    out = {}
    picks = json.loads(Path(a.picks).read_text())["points"]
    for name, pick in picks.items():
        r = out[name] = solve_one(name, pick, cams, P, tris, moves)
        size = f" | size {r['size_cm']} cm vs ours {r['model_size_cm']}" if "size_cm" in r else ""
        check = f" | plane {r['plane_points']} pts rms {r['plane_rms_cm']} cm" if "plane_points" in r else ""
        check += f" | triangulated within {r['frames_vs_stereo_cm']} cm of it" if "frames_vs_stereo_cm" in r else ""
        check += f" | reprojection {r['reprojection_px']} px, base {r['baseline_m']} m" if "reprojection_px" in r else ""
        print(f"{name}: {r['what']} {r['measured']} off as built {r['off_as_built_norm_cm']} cm {r['off_as_built_cm']}, after "
              f"{r['move']} move {r['off_after_move_norm_cm']} cm{size}{check}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    if a.sheet:
        sheet(a.sheet, out, picks, cams)
        print(f"sheet: {a.sheet}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for cmd, extra in (("crops", ["data", "parts"]), ("solve", ["picks", "points"])):
        p = sub.add_parser(cmd)
        for k in ["glb", "moves", "out", *extra]:
            p.add_argument(f"--{k}", required=True)
        if cmd == "solve":
            p.add_argument("--workspace", action="append", required=True)
            p.add_argument("--world", action="append", required=True)
            p.add_argument("--sheet", help="also draw measured vs model outlines on the frames")
    a = ap.parse_args()
    {"crops": cmd_crops, "solve": cmd_solve}[a.cmd](a)


if __name__ == "__main__":
    main()

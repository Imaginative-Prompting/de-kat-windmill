"""Checks on the trained splat (step 3b), from the renders splat_render.py made on the CUDA machine (<job>/out/renders).

  splat_check.py score <job> --eval <Brush eval_N dir> --out <dir>
                                                     Brush's held-out renders against the frames (PSNR, SSIM, sheet)
  splat_check.py trust <job> --eval <eval_N> --raycast <dir> --people <dir> --out <dir>
                                                     the same, per model part (turning parts and people apart)
  splat_check.py validate <job> --out <dir>          this renderer against Brush's own held-out score and images
  splat_check.py slices <job> --out <dir>            the 20 cm slabs across the join, as pictures
  splat_check.py drop <job> --drop <drop.json> --transform <candidate.json> --out <dir>
  splat_check.py points <job> --out <points.ply> [--near-stereo <points.ply>]
                                                     the splat's surfaces as a point cloud for fit.py (piece 0 = stage walk)
  splat_check.py compare <job> --renders <model renders dir> --cameras <cameras.json> --median <median views job>
                         --raycast <raycast views dir> --people <dir> --glb <model glb> --motion <motion.json>
                         --points <dense stereo points.ply> --out <dir>
                                                     the frame | splat | our model | depth difference, at the job's views

Frames below 978 are the stage walk (piece 0), from 978 on the drive floor (piece 1). In 'drop' and 'points' a pixel counts
only where alpha >= 0.98 and the depth does not jump (no mixed edges); 'compare' counts it only where the dense stereo
points confirm the splat's depth (see depth_difference). gsplat's own depth is an alpha-weighted mean that sits ~6 cm in
front of the surfaces, so 'compare' takes the median depth (splat_median.py).
"""
import argparse
import json
import math
import re
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

import glb as glbio
from plyio import read_ply

SPLIT = 978
OKABE = dict(black=(0, 0, 0), orange=(0, 159, 230), sky=(233, 180, 86), blue=(178, 114, 0), vermillion=(0, 94, 213))


def views(job):
    return json.loads((job / "in" / "cameras.json").read_text())["views"]


def render(job, name):
    return np.load(job / "out" / "renders" / f"{name}.npz")


def source(job, frame):
    hits = sorted((job / "in" / "data" / "images").glob(f"f{frame:06d}.*"))
    if not hits:
        raise SystemExit(f"no training image for frame {frame}")
    return cv2.imread(str(hits[0]))


def psnr(a, b):
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 99.0 if mse == 0 else 10 * math.log10(255.0 ** 2 / mse)


def to_world(v, depth, ok):
    """Pixels of a rendered view -> world points. v: the camera (viewmat world->camera, OpenCV axes, K)."""
    V, K = np.array(v["viewmat"]), np.array(v["K"])
    R, t = V[:3, :3], V[:3, 3]
    y, x = np.nonzero(ok)
    z = depth[y, x]
    X = np.stack([(x + 0.5 - K[0, 2]) / K[0, 0] * z, (y + 0.5 - K[1, 2]) / K[1, 1] * z, z], 1)
    return (X - t) @ R, y, x


def solid(d, jump=0.02):
    """Pixels the splat covers fully and whose depth does not step against their neighbours."""
    depth, alpha = d["depth"], d["alpha"]
    ok = (alpha >= 250) & (depth > 0.2) & (depth < 15)
    k = np.ones((3, 3), np.uint8)
    hi, lo = cv2.dilate(depth, k), cv2.erode(depth, k)
    return ok & ((hi - lo) < jump * depth)


def normals(P, shape, y, x):
    """World normals from the neighbouring points of the same view (unit, sign free); nan where a neighbour is missing."""
    grid = np.full((*shape, 3), np.nan)
    grid[y, x] = P
    s = 3
    du = np.full_like(grid, np.nan)
    dv = np.full_like(grid, np.nan)
    du[:, s:-s] = grid[:, 2 * s:] - grid[:, :-2 * s]
    dv[s:-s] = grid[2 * s:] - grid[:-2 * s]
    n = np.cross(du[y, x], dv[y, x])
    return n / np.linalg.norm(n, axis=1, keepdims=True)


def cmd_validate(a):
    rows = []
    out = Path(a.job) / "out"
    brush = {}
    for p in out.rglob("*.png"):
        m = re.search(r"f(\d{6})", p.stem)
        if m and "renders" not in p.parts:
            it = re.search(r"eval_?(\d+)", str(p.parent))
            brush.setdefault(int(m.group(1)), {})[int(it.group(1)) if it else 0] = p
    for v in views(Path(a.job)):
        if not v["name"].startswith("eval-"):
            continue
        r = render(Path(a.job), v["name"])
        mine = cv2.cvtColor(r["rgb"], cv2.COLOR_RGB2BGR)
        src = source(Path(a.job), v["frame"])
        if src.shape[:2] != mine.shape[:2]:
            src = cv2.resize(src, (mine.shape[1], mine.shape[0]), interpolation=cv2.INTER_AREA)
        row = dict(frame=v["frame"], piece=int(v["frame"] >= SPLIT), psnr_mine_vs_his=round(psnr(mine, src), 2))
        if v["frame"] in brush:
            p = brush[v["frame"]][max(brush[v["frame"]])]
            b = cv2.imread(str(p))
            h, w = b.shape[:2]
            row.update(brush_image=str(p.relative_to(out)),
                       psnr_brush_vs_his=round(psnr(b, cv2.resize(src, (w, h), interpolation=cv2.INTER_AREA)), 2),
                       psnr_mine_vs_brush=round(psnr(b, cv2.resize(mine, (w, h), interpolation=cv2.INTER_AREA)), 2))
        rows.append(row)
    said = []
    for log in ("brush.out", "brush.err"):
        f = out / log
        if f.exists():
            said += [x.strip() for x in f.read_text(errors="replace").splitlines() if re.search(r"(?i)psnr|ssim", x)]
    res = dict(brush_log=said[-12:], eval_views=rows)
    for piece, label in ((0, "stage_walk"), (1, "drive_floor")):
        v = [r["psnr_mine_vs_his"] for r in rows if r["piece"] == piece]
        if v:
            res[f"psnr_{label}_median"] = float(np.median(v))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "validate.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "eval_views"}, indent=1))
    for r in rows:
        print(r)


def ssim(a, b):
    """Mean structural similarity of two 8-bit images' luminance (Wang et al. 2004: 11x11 Gaussian window, sigma 1.5), and
    the per-pixel map."""
    x = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float64)
    y = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY).astype(np.float64)
    blur = lambda v: cv2.GaussianBlur(v, (11, 11), 1.5)
    mx, my = blur(x), blur(y)
    vx, vy, cov = blur(x * x) - mx * mx, blur(y * y) - my * my, blur(x * y) - mx * my
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    m = ((2 * mx * my + c1) * (2 * cov + c2)) / ((mx * mx + my * my + c1) * (vx + vy + c2))
    return float(m.mean()), m


def cmd_score(a):
    """Brush's held-out renders (<eval dir>/fNNNNNN.png) against the frames at their size, plus a contact sheet."""
    job, out = Path(a.job), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, pairs = [], {}
    for p in sorted(Path(a.eval).glob("f*.png")):
        f = int(p.stem[1:7])
        r = cv2.imread(str(p))
        his = cv2.resize(source(job, f), (r.shape[1], r.shape[0]), interpolation=cv2.INTER_AREA)
        s, _ = ssim(r, his)
        rows.append(dict(frame=f, piece=int(f >= SPLIT), psnr=round(psnr(r, his), 2), ssim=round(s, 4)))
        pairs[f] = (his, r)
    res = dict(eval=str(a.eval), views=len(rows))
    for piece, label in ((0, "stage_walk"), (1, "drive_floor")):
        sel = [r for r in rows if r["piece"] == piece]
        if sel:
            res[label] = dict(views=len(sel), psnr_median=float(np.median([r["psnr"] for r in sel])),
                              psnr_min=min(r["psnr"] for r in sel), ssim_median=float(np.median([r["ssim"] for r in sel])),
                              ssim_min=min(r["ssim"] for r in sel))
    res["rows"] = rows
    (out / f"score-{Path(a.eval).name}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=1))
    for r in rows:
        print(r)
    tiles = []
    for r in rows:
        his, ren = pairs[r["frame"]]
        pair = np.concatenate([cv2.resize(his, (480, 270), interpolation=cv2.INTER_AREA),
                               cv2.resize(ren, (480, 270), interpolation=cv2.INTER_AREA)], 1)
        cv2.rectangle(pair, (0, 0), (330, 22), (0, 0, 0), -1)
        cv2.putText(pair, f"f{r['frame']}  footage | splat   {r['psnr']} dB  SSIM {r['ssim']}", (6, 16), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(pair)
    while len(tiles) % 3:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.concatenate([np.concatenate(tiles[i:i + 3], 1) for i in range(0, len(tiles), 3)], 0)
    cv2.imwrite(str(out / f"heldout-{Path(a.eval).name}.png"), sheet)


def cmd_trust(a):
    """Where the splat can be trusted to look like the video: Brush's held-out renders against the frames, per model part
    (parts from raycast_blender.py at the same cameras; people from the gate's person masks, left out of the parts)."""
    job, out = Path(a.job), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((Path(a.raycast) / "parts.json").read_text())
    names, moving = meta["names"], meta["moving"]
    acc = {}                                                   # part -> [pixels, ssim sum, squared error sum, views, drive pixels]
    groups = {}                                                # group -> same
    for p in sorted(Path(a.eval).glob("f*.png")):
        f = int(p.stem[1:7])
        r = cv2.imread(str(p))
        h, w = r.shape[:2]
        his = cv2.resize(source(job, f), (w, h), interpolation=cv2.INTER_AREA)
        _, smap = ssim(r, his)
        err = np.mean((r.astype(np.float64) - his.astype(np.float64)) ** 2, axis=2)
        ids = np.load(Path(a.raycast) / f"eval-f{f:06d}.npz")["part"]
        ids = cv2.resize(ids, (w, h), interpolation=cv2.INTER_NEAREST)
        person = np.zeros((h, w), bool)
        mp = Path(a.people) / f"{f:06d}.png"
        if mp.exists():
            m = cv2.resize(cv2.imread(str(mp), 0), (w, h), interpolation=cv2.INTER_LINEAR) > 127
            person = cv2.dilate(m.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        piece = "drive" if f >= SPLIT else "stage"
        turning = np.isin(ids, [i + 1 for i, m in enumerate(moving) if m])
        masks = {"people": person, "turning parts": turning & ~person, "still parts": (ids > 0) & ~turning & ~person,
                 "outside the model": (ids == 0) & ~person}
        for key, mask in masks.items():
            if mask.any():
                g = groups.setdefault((piece, key), [0, 0.0, 0.0])
                g[0] += int(mask.sum()); g[1] += float(smap[mask].sum()); g[2] += float(err[mask].sum())
        for i in np.unique(ids[~person]):
            if i == 0:
                continue
            mask = (ids == i) & ~person
            if mask.sum() < 600:                               # slivers say nothing about the part
                continue
            q = acc.setdefault(int(i), [0, 0.0, 0.0, 0, 0])
            q[0] += int(mask.sum()); q[1] += float(smap[mask].sum()); q[2] += float(err[mask].sum()); q[3] += 1
            q[4] += int(mask.sum()) if piece == "drive" else 0
    db = lambda se, n: 10 * math.log10(255.0 ** 2 / max(se / n, 1e-9))
    rows = [dict(part=names[i - 1], turns_with=moving[i - 1] or None, pixels=q[0], views=q[3], ssim=round(q[1] / q[0], 3),
                 psnr=round(db(q[2], q[0]), 1), drive_share=round(q[4] / q[0], 2)) for i, q in acc.items()]
    rows.sort(key=lambda r: r["ssim"])
    summary = {f"{piece}: {key}": dict(pixels=n, ssim=round(s / n, 3), psnr=round(db(se, n), 1))
               for (piece, key), (n, s, se) in sorted(groups.items())}
    (out / "trust.json").write_text(json.dumps(dict(eval=str(a.eval), summary=summary, parts=rows), indent=1))
    print(json.dumps(summary, indent=1))
    print(f"{'part':44s} {'SSIM':>5s} {'PSNR':>5s} {'views':>5s} {'Mpx':>6s}  turns with")
    for r in rows:
        if r["pixels"] > 20000:
            print(f"{r['part']:44s} {r['ssim']:5.3f} {r['psnr']:5.1f} {r['views']:5d} {r['pixels'] / 1e6:6.2f}  {r['turns_with'] or ''}")


def cmd_slices(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for v in views(Path(a.job)):
        if not v["name"].startswith("slice-"):
            continue
        r = render(Path(a.job), v["name"])
        img = cv2.cvtColor(r["rgb"], cv2.COLOR_RGB2BGR)
        bg = np.full_like(img, 255)
        w = (r["alpha"].astype(np.float32) / 255.0)[..., None]
        img = np.clip(img * w + bg * (1 - w), 0, 255).astype(np.uint8)
        img = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
        px_per_10cm = int(round(100 / v["mm_per_px"] * 2))
        cv2.line(img, (20, img.shape[0] - 20), (20 + px_per_10cm, img.shape[0] - 20), OKABE["vermillion"], 4)
        cv2.putText(img, f"{v['name']}  ({v['spec']})  bar = 10 cm", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    OKABE["black"], 2, cv2.LINE_AA)
        cv2.imwrite(str(out / f"{v['name']}.png"), img)
        print(out / f"{v['name']}.png")


def cmd_drop(a):
    drop = json.loads(Path(a.drop).read_text())
    T = json.loads(Path(a.transform).read_text())["drive_to_candidate"]
    s, R, t = float(T.get("scale", 1.0)), np.array(T["R"]), np.array(T["t"])
    dc = np.array(drop["deck_in_A"]["centre"])
    f1 = drop["floor1_in_B"]
    corners = np.array([[x, y, f1["level_height_along_up"]] for x in f1["x_range"] for y in f1["y_range"]])
    box = s * corners @ R.T + t
    boxes = {"deck": (dc[:2] - 0.45, dc[:2] + 0.45, 6.95, 7.25), "floor-1": (box[:, :2].min(0), box[:, :2].max(0), 5.10, 5.45)}
    got = {(k, p): [] for k in boxes for p in (0, 1)}
    for v in views(Path(a.job)):
        if not v["name"].startswith(("depth-", "view-")):
            continue
        d = render(Path(a.job), v["name"])
        ok = solid(d)
        P, y, x = to_world(v, d["depth"], ok)
        n = normals(P, ok.shape, y, x)
        level = np.abs(n[:, 2]) > 0.95
        for k, (lo, hi, z0, z1) in boxes.items():
            m = level & np.all((P[:, :2] >= lo) & (P[:, :2] <= hi), axis=1) & (P[:, 2] > z0) & (P[:, 2] < z1)
            if m.sum() >= 200:
                got[(k, int(v["frame"] >= SPLIT))].append((v["frame"], float(np.median(P[m, 2])), int(m.sum())))
    res = {}
    for (k, p), rows in got.items():
        if rows:
            z = np.array([r[1] for r in rows])
            res[f"{k} from {'drive' if p else 'stage'} views"] = dict(
                views=len(rows), z_median=round(float(np.median(z)), 4), z_iqr=[round(float(np.percentile(z, q)), 4) for q in (25, 75)])
    deck = res.get("deck from stage views")
    floor = res.get("floor-1 from drive views")
    if deck and floor:
        res["drop_m"] = round(deck["z_median"] - floor["z_median"], 4)
        res["step2_drop_m"] = drop["drop_m"]
        res["step2_error_m"] = drop["error_m"]
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "drop-splat.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def cmd_points(a):
    P_all, piece_all = [], []
    for v in views(Path(a.job)):
        if not v["name"].startswith("depth-"):
            continue
        d = render(Path(a.job), v["name"])
        P, _, _ = to_world(v, d["depth"], solid(d))
        P_all.append(P.astype(np.float32))
        piece_all.append(np.full(len(P), int(v["frame"] >= SPLIT), np.uint8))
    P, piece = np.concatenate(P_all), np.concatenate(piece_all)
    if a.near_stereo:   # a floater hangs in the air; a real surface the stereo missed lies close to one it measured
        d = read_ply(a.near_stereo)
        keep = (d["confidence"] >= 0.3) if "confidence" in d else slice(None)
        Q = np.stack([d["x"], d["y"], d["z"]], 1)[keep].astype(np.float64)
        cell = np.floor(Q / 0.02).astype(np.int64)                    # the stereo surfaces, one point per 2 cm cell
        Q = Q[np.unique(cell, axis=0, return_index=True)[1]]
        dist, _ = cKDTree(Q).query(P.astype(np.float64), distance_upper_bound=a.near, workers=1)
        near = np.isfinite(dist)
        print(f"{near.mean():.1%} of the splat's pixels lie within {a.near * 100:.0f} cm of a stereo surface")
        P, piece = P[near], piece[near]
    keys = np.concatenate([np.floor(P / 0.005).astype(np.int64), piece[:, None].astype(np.int64)], 1)
    _, inv, count = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    Q = np.stack([np.bincount(inv, P[:, i]) / count for i in range(3)], 1)
    pc = (np.bincount(inv, piece) / count).round().astype(np.uint8)
    conf = np.minimum(count / 3.0, 1.0).astype(np.float32)       # a voxel three renders agree on is certain
    rec = np.zeros(len(Q), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("confidence", "<f4"), ("piece", "u1")])
    rec["x"], rec["y"], rec["z"], rec["confidence"], rec["piece"] = Q[:, 0], Q[:, 1], Q[:, 2], conf, pc
    head = ("ply\nformat binary_little_endian 1.0\n" f"element vertex {len(rec)}\n"
            "property float x\nproperty float y\nproperty float z\nproperty float confidence\nproperty uchar piece\nend_header\n")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_bytes(head.encode() + rec.tobytes())
    print(f"{len(rec):,} points ({int((pc == 0).sum()):,} stage walk, {int((pc == 1).sum()):,} drive floor) -> {a.out}")


VIEW_LABELS = {"door": "at the stage door", "stair-head": "head of the stair", "drive-floor": "the drive floor",
               "at-53s": "at 53 s, the other side"}
# model depth minus the real (splat) depth, in metres: (low, high, colour or None, legend). Okabe-Ito, BGR.
BANDS = ((-99.0, -0.15, OKABE["blue"], "ours sticks out > 15 cm"), (-0.15, -0.05, OKABE["sky"], "ours sticks out 5-15 cm"),
         (-0.05, 0.05, None, "within 5 cm"), (0.05, 0.15, (66, 228, 240), "ours is farther back 5-15 cm"),
         (0.15, 99.0, OKABE["vermillion"], "farther back / missing > 15 cm"))


def turning_names(glb, motion, names):
    """The model parts that were turning while it was filmed: those on a shaft whose own parts motion_check.py measured moving
    off the epipolar lines (spindles and stones measured as standing, so they are judged like anything else)."""
    rows = json.loads(Path(motion).read_text())["parts"]
    shafts = {r["turns_with"] for r in rows if r["turns_with"] and (r["off_epipolar_px"] or 0) > 1.5}
    on = glbio.turning(glb)
    return {n for n in names if on.get(n) in shafts}, sorted(shafts)


def corroborated(v, points, depth):
    """Where the splat's depth is confirmed by the dense stereo points, which are an independent measurement of the same
    walk: a point within 6 px whose depth agrees with the splat's there (3 cm or 5 %). Floaters in dark, plain areas
    (where stereo has nothing) are never confirmed."""
    h, w = depth.shape
    V, K = np.array(v["viewmat"]), np.array(v["K"], float)
    k = w / v["width"]
    X = points @ V[:3, :3].T + V[:3, 3]
    X = X[X[:, 2] > 0.15]
    x = np.floor((X[:, 0] / X[:, 2] * K[0, 0] + K[0, 2]) * k).astype(np.int64)
    y = np.floor((X[:, 1] / X[:, 2] * K[1, 1] + K[1, 2]) * k).astype(np.int64)
    on = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    x, y, z = x[on], y[on], X[on, 2]
    agree = np.abs(z - depth[y, x]) <= np.maximum(0.03, 0.05 * depth[y, x])
    hit = np.zeros((h, w), np.uint8)
    hit[y[agree], x[agree]] = 1
    return cv2.dilate(hit, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))) > 0


def depth_difference(v, median_job, raycast, people, glb, motion, his, points):
    """Our model's depth against the splat's median depth at one of the job's views. Returns the picture (the frame in
    grey, painted where we are more than 5 cm off, our model's outlines in white, hatched where not judged) and the share
    of the judged pixels in each band. Not judged: where the splat is unsure of its own depth (not opaque, on a depth
    step, or not confirmed by the stereo points), on a person, and on a turning part of ours unless something real stands
    more than 15 cm in front of it (any other difference there may only be where in its turn the wheel stood)."""
    d = np.load(Path(median_job) / "out" / "renders" / f"{v['name']}.npz")
    sd = cv2.medianBlur(d["depth"], 5)
    h, w = sd.shape
    k = np.ones((3, 3), np.uint8)
    sure = (d["alpha"] >= 240) & (sd > 0.2) & (sd < 15) & ((cv2.dilate(sd, k) - cv2.erode(sd, k)) < 0.04 * sd)
    ray = np.load(Path(raycast) / f"{v['name']}.npz")
    full_depth, full_part = ray["depth"], ray["part"]
    md = cv2.resize(full_depth, (w, h), interpolation=cv2.INTER_NEAREST)
    part = cv2.resize(full_part, (w, h), interpolation=cv2.INTER_NEAREST)
    meta = json.loads((Path(raycast) / "parts.json").read_text())
    turns, _ = turning_names(glb, motion, meta["names"])
    turning = np.isin(part, [i + 1 for i, n in enumerate(meta["names"]) if n in turns])
    person = np.zeros((h, w), bool)
    mp = Path(people) / f"{v['frame']:06d}.png"
    if mp.exists():
        person = cv2.dilate((cv2.resize(cv2.imread(str(mp), 0), (w, h)) > 127).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    delta = cv2.medianBlur((md - sd).astype(np.float32), 5)
    judged = sure & corroborated(v, points, sd) & (md > 0) & ~person & ~(turning & (delta <= 0.15))
    lab = np.zeros((h, w), np.uint8)                              # 0 = not judged, 1.. = the bands
    for i, (lo, hi, _, _) in enumerate(BANDS, 1):
        lab[judged & (delta >= lo) & (delta < hi)] = i
    # 5 x 5 majority: a speckle of a few pixels takes its surroundings' answer
    votes = np.stack([cv2.boxFilter((lab == i).astype(np.float32), -1, (5, 5), normalize=False) for i in range(len(BANDS) + 1)])
    lab = votes.argmax(0).astype(np.uint8)
    total = max(int((lab > 0).sum()), 1)
    share = {label: float((lab == i).sum() / total) for i, (_, _, _, label) in enumerate(BANDS, 1)}
    share["judged share of frame"] = float((lab > 0).mean())
    H, W = his.shape[:2]
    big = np.stack([cv2.resize((lab == i).astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
                    for i in range(len(BANDS) + 1)]).argmax(0)
    pic = cv2.cvtColor((cv2.cvtColor(his, cv2.COLOR_BGR2GRAY) * 0.7).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    for i, (_, _, colour, _) in enumerate(BANDS, 1):
        if colour is not None:
            m = big == i
            pic[m] = (0.3 * pic[m] + 0.7 * np.array(colour)).astype(np.uint8)
    yy, xx = np.mgrid[0:H, 0:W]
    pic[(big == 0) & (((xx + yy) % 16) < 2)] = (110, 110, 110)
    md = cv2.resize(full_depth, (W, H), interpolation=cv2.INTER_NEAREST)
    part = cv2.resize(full_part, (W, H), interpolation=cv2.INTER_NEAREST)
    edge = np.zeros((H, W), bool)                                 # our outlines: another part, or a step in its depth
    edge[:, 1:] |= (part[:, 1:] != part[:, :-1]) | (np.abs(md[:, 1:] - md[:, :-1]) > 0.06 * md[:, 1:])
    edge[1:] |= (part[1:] != part[:-1]) | (np.abs(md[1:] - md[:-1]) > 0.06 * md[1:])
    edge = cv2.dilate(edge.astype(np.uint8), np.ones((2, 2), np.uint8)) > 0
    pic[edge] = (0.2 * pic[edge] + 0.8 * 255).astype(np.uint8)
    return pic, share


def caption(img, text, scale=0.9):
    h = int(40 * scale / 0.9)
    cv2.rectangle(img, (0, 0), (img.shape[1], h), (0, 0, 0), -1)
    cv2.putText(img, text, (12, int(h * 0.72)), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2 if scale > 0.8 else 1, cv2.LINE_AA)
    return img


def legend(width):
    strip = np.zeros((46, width, 3), np.uint8)
    x = 14
    entries = [(c if c is not None else (140, 140, 140), t) for _, _, c, t in BANDS]
    entries += [((110, 110, 110), "hatched: not measured (or turning, person)"), ((255, 255, 255), "lines: our model")]
    for colour, label in entries:
        cv2.rectangle(strip, (x, 12), (x + 24, 34), colour, -1)
        cv2.putText(strip, label, (x + 32, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        x += 32 + cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)[0][0] + 26
    return strip


def cmd_compare(a):
    job, out = Path(a.job), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((Path(a.renders) / "renders.json").read_text())
    files = {r["frame"]: r["file"] for r in meta["rows"] if "frame" in r}
    cams = {r["frame"]: r for r in json.loads(Path(a.cameras).read_text())["frames"]}
    d = read_ply(a.points)
    keep = (d["confidence"] >= 0.3) if "confidence" in d else slice(None)
    stereo = np.stack([d["x"], d["y"], d["z"]], 1)[keep].astype(np.float64)
    overview, stats = [], {}
    for v in views(job):
        if not v["name"].startswith("view-"):
            continue
        f = v["frame"]
        key = v["name"][5:].rsplit("-f", 1)[0]
        r = render(job, v["name"])
        splat = cv2.cvtColor(r["rgb"], cv2.COLOR_RGB2BGR)
        his = source(job, f)
        h, w = splat.shape[:2]
        if f not in files:
            raise SystemExit(f"no model render for frame {f}")
        model = cv2.imread(str(Path(a.renders) / files[f]))
        # the model render is a pinhole at its own size and the camera file's focal length: into the splat's pinhole
        mh, mw = model.shape[:2]
        K0 = np.array(cams[f]["K"], float)
        sx, sy = mw / cams[f]["width"], mh / cams[f]["height"]
        Km = np.array([[K0[0, 0] * sx, 0, K0[0, 2] * sx], [0, K0[1, 1] * sy, K0[1, 2] * sy], [0, 0, 1]])
        model = cv2.warpPerspective(model, np.array(v["K"], float) @ np.linalg.inv(Km), (w, h), flags=cv2.INTER_LINEAR)
        diff, share = depth_difference(v, a.median, a.raycast, a.people, a.glb, a.motion, his, stereo)
        stats[v["name"]] = dict(share, frame=f, time_s=cams[f].get("time_s"), psnr_splat_vs_his=round(psnr(splat, his), 1))
        where = f"{VIEW_LABELS.get(key, key)} (t = {cams[f].get('time_s', 0):.1f} s)"
        tiles = [f"the frame: {where}", "Gaussian splat of the video, same camera", f"our model ({a.model_name}), same camera",
                 f"our shapes against the footage: {share['within 5 cm']:.0%} of the measured still surfaces within 5 cm"]
        full = [caption(im.copy(), t, 1.0) for im, t in zip((his, splat, model, diff), tiles)]
        sheet = np.concatenate([np.concatenate(full[:2], 1), np.concatenate(full[2:], 1), legend(2 * w)], 0)
        name = out / f"{v['name']}.png"
        cv2.imwrite(str(name), sheet)
        half = [caption(cv2.resize(im, (w // 2, h // 2), interpolation=cv2.INTER_AREA), t, 0.7)
                for im, t in zip((his, splat, model, diff), tiles)]
        overview.append(np.concatenate(half, 1))
        print(name, json.dumps({k: round(x, 3) if isinstance(x, float) else x for k, x in stats[v["name"]].items()}))
    sheet = np.concatenate(overview + [legend(overview[0].shape[1])], 0)
    cv2.imwrite(str(out / "compare-overview.png"), sheet)
    (out / "compare.json").write_text(json.dumps(stats, indent=1))
    print(out / "compare-overview.png", sheet.shape)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, extra in (("score", ["eval"]), ("trust", ["eval", "raycast", "people"]), ("validate", []), ("slices", []),
                        ("drop", ["drop", "transform"]), ("points", []),
                        ("compare", ["renders", "cameras", "median", "raycast", "people", "glb", "motion", "points"])):
        p = sub.add_parser(name)
        p.add_argument("job")
        for k in extra:
            p.add_argument(f"--{k}", required=True)
        p.add_argument("--out", required=True)
        if name == "compare":
            p.add_argument("--model-name", default="release-12")
        if name == "points":
            p.add_argument("--near-stereo", help="dense stereo points.ply: drop splat points farther than --near from it")
            p.add_argument("--near", type=float, default=0.10)
    a = ap.parse_args()
    {"score": cmd_score, "trust": cmd_trust, "validate": cmd_validate, "slices": cmd_slices, "drop": cmd_drop,
     "points": cmd_points, "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())

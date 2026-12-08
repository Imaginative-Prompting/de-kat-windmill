"""The stage deck -> floor-1 drop of IMG_2052, measured along TRUE vertical from the two dense pieces (A: stage door and
stair, B: drive floor), with the proof images.

  local/venv/bin/python tools/recon/drop.py --a-ws A/ws --a-world A/world-stage.json --a-points A/points-A.ply
      --b-ws B/ws --b-world B/world-drive.json --b-points B/points-B.ply --floor-picks tools/recon/picks/2052-floor1.json
      --up-json gravity-B.json --ties tie-A-to-B --reg tie-A-to-B/tie.json --reg bridge-A-to-B.json
      [--reg B-to-A-static-rigid.json ...] --out drop.json [--images review/recon]

floor-1 (B): seeded by the dense points visible inside plank polygons picked on the frames, then grown to every
near-level point within 10 cm of that seed. It is treated as ONE LEVEL floor at the median height (along up) of its
25 cm cells, and its unevenness goes into the error bar (the tilted best-fit plane is reported beside it: extrapolated
past the planks it sits about 5 cm off the floor actually seen there). Deck (A): RANSAC plane of the level points within
1.5 m of --deck-xy at --deck-z. Up in B: from the vertical lines in the frames (gravity.py). B's own world is NOT level;
A's stage world is.

(1) Registration-free: each tied feature's height above floor-1 (in B) plus its depth below the deck (in A).
(2) Each registration (p_B = s R p_A + t): the deck mapped into B, above the floor level, along up. A registration whose
    mapped deck leans more than 1 degree off B's up is listed but not used.
A and B disagree in scale by what the free-scale fits give. (1) is evaluated both ways (B's metre right / A's metre
right); the headline is the midpoint, and the error bar adds half that difference, half the spread of (2), the floor's
unevenness and the deck's roughness, in quadrature.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from levels import ransac_plane
from measure import inside
from plyio import read_ply
from regs import load as load_reg
from reproject import project, world_cameras
from tie import depth_buffer, rot_between

BLUE, ORANGE, GREEN, PINK, BLACK = (0, 114, 178), (230, 159, 0), (0, 158, 115), (204, 121, 167), (0, 0, 0)  # Okabe-Ito
Z = np.array([0.0, 0.0, 1.0])
MODEL_DROP, OLD_DROP = 1.81, 1.45


def cloud(path):
    d = read_ply(path)
    m = d["confidence"] >= 0.3
    return (np.stack([d["x"], d["y"], d["z"]], 1).astype(float)[m],
            np.stack([d["nx"], d["ny"], d["nz"]], 1).astype(float)[m])


def angle(a, b):
    return float(np.degrees(np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1))))


def weighted_plane(q, cell=0.25):
    """Plane with equal total weight per cell of a horizontal grid, so a densely sampled patch cannot set the tilt."""
    _, inv = np.unique(np.floor(q[:, :2] / cell).astype(int), axis=0, return_inverse=True)
    inv = inv.ravel()
    w = 1 / np.bincount(inv)[inv]
    c = (q * w[:, None]).sum(0) / w.sum()
    _, V = np.linalg.eigh(((q - c) * w[:, None]).T @ (q - c))
    n = V[:, 0] if V[2, 0] > 0 else -V[:, 0]
    rms = float(np.sqrt(np.average(((q - c) @ n) ** 2, weights=w)))
    return n, c, int(inv.max() + 1), rms


def floor_plane(P, N, cams, picks, up):
    seed = []
    for f, poly in picks.items():
        u, v, z, ok = project(cams[int(f)], P)
        idx = np.where(ok)[0]
        idx = idx[inside(poly, u[idx], v[idx])]
        cell = (v[idx] // 8).astype(int) * 10000 + (u[idx] // 8).astype(int)
        order = np.lexsort((z[idx], cell))
        seed.append(idx[order][np.unique(cell[order], return_index=True)[1]])
    seed = np.unique(np.concatenate(seed))
    n, c, inl = ransac_plane(P[seed], tol=0.02)
    n = n if n @ up > 0 else -n
    seed_info = dict(points=int(inl.sum()), normal=n.round(4).tolist(), centre=P[seed][inl].mean(0).round(3).tolist(),
                     rms_m=float(np.sqrt(np.mean(((P[seed][inl] - c) @ n) ** 2))))
    level = np.abs(N @ up) > np.cos(np.radians(12))
    c = P[seed][inl].mean(0)
    for band in (0.10, 0.05, 0.03):
        grown = np.where(level & (np.abs((P - c) @ n) < band))[0]
        n, c, cells, rms = weighted_plane(P[grown])
    q = P[grown]
    height = q @ up
    _, inv = np.unique(np.floor(q[:, :2] / 0.25).astype(int), axis=0, return_inverse=True)
    inv = inv.ravel()
    cell_h = np.array([np.median(height[inv == k]) for k in range(inv.max() + 1) if (inv == k).sum() >= 20])
    level_h = float(np.median(cell_h))
    return n, c, dict(seed=seed_info, grown_points=int(len(grown)), cells_25cm=cells, rms_m=rms,
                      level_height_along_up=level_h,
                      unevenness_m=float((np.percentile(cell_h, 90) - np.percentile(cell_h, 10)) / 2),
                      cell_heights_p10_p90_m=(np.percentile(cell_h, [10, 90]) - level_h).round(3).tolist(),
                      x_range=np.percentile(P[grown, 0], [0.5, 99.5]).round(2).tolist(),
                      y_range=np.percentile(P[grown, 1], [0.5, 99.5]).round(2).tolist()), grown


def deck_plane(P, N, z, xy, radius=1.5):
    sel = np.where((np.abs(N @ Z) > np.cos(np.radians(12))) & (np.abs(P[:, 2] - z) < 0.06)
                   & (np.linalg.norm(P[:, :2] - xy, axis=1) < radius))[0]
    n, c, inl = ransac_plane(P[sel], tol=0.01)
    n = n if n @ Z > 0 else -n
    q = P[sel][inl]
    c = q.mean(0)
    return n, c, dict(points=int(inl.sum()), centre=c.round(3).tolist(), normal=n.round(4).tolist(),
                      tilt_deg=angle(n, Z), rms_m=float(np.sqrt(np.mean(((q - c) @ n) ** 2)))), sel[inl]


def font(size):
    return ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", size)


def draw_on_frame(ws, cam, P, show, colour, poly=None, label="", all_points=None):
    """show: indices of P to draw, kept only where they are the visible surface of all_points in this view."""
    img = Image.open(Path(ws) / "images" / cam["name"]).convert("RGB")
    dr = ImageDraw.Draw(img)
    u, v, z, ok = project(cam, P[show])
    zb = depth_buffer(cam, all_points if all_points is not None else P, 0.25)
    idx = np.where(ok)[0]
    vis = idx[z[idx] < zb[np.minimum((v[idx] * 0.25).astype(int), zb.shape[0] - 1),
                          np.minimum((u[idx] * 0.25).astype(int), zb.shape[1] - 1)] + 0.05]
    cell = (v[vis] // 14).astype(int) * 10000 + (u[vis] // 14).astype(int)
    for i in vis[np.unique(cell, return_index=True)[1]]:
        dr.ellipse([u[i] - 3, v[i] - 3, u[i] + 3, v[i] + 3], fill=colour)
    if poly:
        dr.line([tuple(p) for p in poly] + [tuple(poly[0])], fill=BLUE, width=5)
    dr.rectangle([0, 0, 40 + dr.textlength(label, font=font(34)), 56], fill=(0, 0, 0))
    dr.text((20, 10), label, fill=(255, 255, 255), font=font(34))
    return img


def section(out, PB, PA_in_B, origin, nD, cD_B, up, drop, err, ylim):
    """Vertical section in true-up coordinates (floor-1's level at height 0, `origin` a point of it), looking north."""
    L = rot_between(up, Z)
    lv = lambda X: (X - origin) @ L.T
    B, A = lv(PB), lv(PA_in_B)
    deck_c = lv(cD_B[None])[0]
    x0, x1, h0, h1, px = deck_c[0] - 2.0, 3.0, -0.7, 3.3, 0.005
    W, H = int((x1 - x0) / px), int((h1 - h0) / px)
    img = np.full((H, W, 3), 255, np.uint8)
    for X, colour in ((B, ORANGE), (A, BLUE)):
        m = (X[:, 1] > ylim[0]) & (X[:, 1] < ylim[1]) & (X[:, 0] > x0) & (X[:, 0] < x1) & (X[:, 2] > h0) & (X[:, 2] < h1)
        i = np.minimum(((X[m, 0] - x0) / px).astype(int), W - 1)
        j = H - 1 - np.minimum(((X[m, 2] - h0) / px).astype(int), H - 1)
        img[j, i] = colour
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im)
    xy = lambda x, h: ((x - x0) / px, H - 1 - (h - h0) / px)
    nd = L @ (nD / np.linalg.norm(nD))
    floor_at = lambda x, y: 0.0
    deck_at = lambda x, y: deck_c[2] - (nd[0] * (x - deck_c[0]) + nd[1] * (y - deck_c[1])) / nd[2]
    y = deck_c[1]
    for fn, name in ((floor_at, "floor-1 level"), (deck_at, "stage deck plane (from A)")):
        dr.line([xy(x0, fn(x0, y)), xy(x1, fn(x1, y))], fill=BLACK, width=2)
        dr.text(xy(x1 - 1.35, fn(x1 - 1.35, y) + 0.12), name, fill=BLACK, font=font(22))
    xa = deck_c[0] + 0.55
    lo, hi = floor_at(xa, y), deck_at(xa, y)
    dr.line([xy(xa, lo), xy(xa, hi)], fill=GREEN, width=6)
    for h, d in ((lo, 1), (hi, -1)):
        dr.polygon([xy(xa, h), xy(xa - 0.05, h + d * 0.12), xy(xa + 0.05, h + d * 0.12)], fill=GREEN)
    dr.text(xy(xa + 0.1, (lo + hi) / 2 + 0.12), f"{drop:.2f} m ± {err:.2f}", fill=GREEN, font=font(40))
    for value, colour, name, dash in ((MODEL_DROP, PINK, f"model's floor-1 ({MODEL_DROP} below deck)", 0.16),
                                      (OLD_DROP, BLACK, f"old reading ({OLD_DROP} below deck)", 0.05)):
        for x in np.arange(x0, x1, 2 * dash):
            dr.line([xy(x, deck_at(x, y) - value), xy(x + dash, deck_at(x + dash, y) - value)], fill=colour, width=2)
        dr.text(xy(x0 + 0.1, deck_at(x0 + 0.1, y) - value + (0.13 if value == OLD_DROP else -0.03)), name, fill=colour,
                font=font(22))
    for h in np.arange(-0.5, h1, 0.5):
        dr.line([(0, xy(x0, h)[1]), (10, xy(x0, h)[1])], fill=BLACK)
        dr.text((14, xy(x0, h)[1] - 10), f"{h:+.1f} m", fill=BLACK, font=font(18))
    dr.text((90, 8), f"Section looking north, true vertical, y {ylim[0]:+.1f}..{ylim[1]:+.1f} m. Orange: drive floor (B). "
                     "Blue: stage door and stair (A), tie registration.", fill=BLACK, font=font(22))
    im.save(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for side in ("a", "b"):
        ap.add_argument(f"--{side}-ws", required=True)
        ap.add_argument(f"--{side}-world", required=True)
        ap.add_argument(f"--{side}-points", required=True)
    ap.add_argument("--floor-picks", required=True)
    ap.add_argument("--up-json", required=True)
    ap.add_argument("--deck-z", type=float, default=7.103)
    ap.add_argument("--deck-xy", default="-4.35,-0.44")
    ap.add_argument("--ties", required=True, help="tie.py work dir (correspondences.npz, tie.json)")
    ap.add_argument("--reg", action="append", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--images")
    a = ap.parse_args()
    up = np.array(json.loads(Path(a.up_json).read_text())["up"])
    up /= np.linalg.norm(up)
    PA, NA = cloud(a.a_points)
    PB, NB = cloud(a.b_points)
    cams_a, cams_b = world_cameras(a.a_ws, a.a_world), world_cameras(a.b_ws, a.b_world)
    picks = json.loads(Path(a.floor_picks).read_text())["frames"]
    nF, cF, floor_info, floor_idx = floor_plane(PB, NB, cams_b, picks, up)
    floor_info["normal"], floor_info["centre"] = nF.round(4).tolist(), cF.round(3).tolist()
    floor_info["normal_vs_up_deg"] = angle(nF, up)
    level_h = floor_info["level_height_along_up"]
    nD, cD, deck_info, deck_idx = deck_plane(PA, NA, a.deck_z, np.array([float(x) for x in a.deck_xy.split(",")]))
    above_floor = lambda X: X @ up - level_h
    above_plane = lambda X: ((X - cF) @ nF) / (up @ nF)

    rows = []
    for path in a.reg:
        for name, s, R, t in load_reg(path, a.a_world, a.b_world):
            q = s * R @ cD + t
            lean = angle(R @ nD, up)
            rows.append(dict(name=name, scale_B_per_A=float(s), drop_m=float(above_floor(q)),
                             drop_to_tilted_plane_m=float(above_plane(q)), deck_lean_vs_up_deg=lean, used=bool(lean < 1.0),
                             deck_point_in_B=q.round(3).tolist()))

    work = Path(a.ties)
    z = np.load(work / "correspondences.npz")
    P, Q, inl, frames = z["P"][z["inlier"]], z["Q"][z["inlier"]], z["inlier"], z["meta"][z["inlier"], 0].astype(int)
    hb = above_floor(Q)
    ha = ((cD - P) @ nD) / (Z @ nD)
    tie = json.loads((work / "tie.json").read_text())
    scales = [tie["free_scale"], tie["reprojection"]["similarity"]["s"]]
    scales += [r["scale_B_per_A"] for r in rows if "bridge" in r["name"]]
    s_ab = float(np.median(scales))
    h_b = hb + s_ab * ha      # B's metre is right
    h_a = hb / s_ab + ha      # A's metre is right
    rng = np.random.default_rng(0)
    uf = np.unique(frames)
    boot = [np.median(np.concatenate([(hb + ha)[frames == f] for f in rng.choice(uf, len(uf))])) for _ in range(500)]
    free = dict(features=int(inl.sum()), above_floor_in_B_m=float(np.median(hb)), below_deck_in_A_m=float(np.median(ha)),
                as_measured_m=float(np.median(hb + ha)), bootstrap_std_m=float(np.std(boot)),
                if_B_metre_right_m=float(np.median(h_b)), if_A_metre_right_m=float(np.median(h_a)),
                as_measured_to_tilted_plane_m=float(np.median(above_plane(Q) + ha)))
    used = [r["drop_m"] for r in rows if r["used"]]
    scale_half = abs(free["if_A_metre_right_m"] - free["if_B_metre_right_m"]) / 2
    reg_half = (max(used) - min(used)) / 2
    planes = float(np.hypot(floor_info["unevenness_m"], deck_info["rms_m"]))
    drop = (free["if_A_metre_right_m"] + free["if_B_metre_right_m"]) / 2
    err = float(np.sqrt(scale_half ** 2 + reg_half ** 2 + planes ** 2))
    res = dict(drop_m=drop, error_m=err, model_m=MODEL_DROP, up_B=up.round(5).tolist(), up_B_tilt_from_world_Z_deg=angle(up, Z),
               error_budget_m=dict(scale=scale_half, registrations=reg_half, planes=planes), scale_B_per_A=s_ab,
               scale_estimates=scales, floor1_in_B=floor_info, deck_in_A=deck_info, registration_free=free,
               registrations=rows)
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    print(f"DROP {drop:.3f} m +- {err:.3f}  (scale {scale_half:.3f}, registrations {reg_half:.3f}, planes {planes:.3f})")
    print(f"floor-1: {floor_info['grown_points']} pts over {floor_info['cells_25cm']} cells x {floor_info['x_range']} "
          f"y {floor_info['y_range']}; cells p10/p90 {floor_info['cell_heights_p10_p90_m']} m about the level; best plane rms "
          f"{floor_info['rms_m']*100:.1f} cm, {floor_info['normal_vs_up_deg']:.2f} deg off up; seed rms "
          f"{floor_info['seed']['rms_m']*100:.1f} cm")
    print(f"deck: {deck_info['points']} pts, tilt {deck_info['tilt_deg']:.2f} deg, rms {deck_info['rms_m']*1000:.1f} mm")
    print(f"registration-free ({free['features']} features): {free['as_measured_m']:.3f} (+- {free['bootstrap_std_m']:.3f}); "
          f"B metre {free['if_B_metre_right_m']:.3f}, A metre {free['if_A_metre_right_m']:.3f}; B/A {s_ab:.4f}")
    for r in rows:
        print(f"  {r['name']:28s} drop {r['drop_m']:.3f}  (to tilted plane {r['drop_to_tilted_plane_m']:.3f})  deck leans "
              f"{r['deck_lean_vs_up_deg']:.2f} deg{'' if r['used'] else '  NOT USED'}")

    if a.images:
        out = Path(a.images)
        out.mkdir(parents=True, exist_ok=True)
        panels = []
        for f in [f for f in ("1217", "1255") if f in picks]:
            panels.append(draw_on_frame(a.b_ws, cams_b[int(f)], PB, floor_idx, GREEN, picks[f],
                                        f"IMG_2052 f{f}: picked planks (outline), floor-1 points measured (dots)"))
        canvas = Image.new("RGB", (panels[0].width * 2 + 12, panels[0].height), (255, 255, 255))
        for i, p in enumerate(panels):
            canvas.paste(p, (i * (panels[0].width + 12), 0))
        canvas.save(out / "2052-floor1-patch.jpg", quality=90)
        seen = []
        for f, cam in cams_a.items():
            u, v, _, ok = project(cam, PA[deck_idx][::20])
            seen.append((int(ok.sum()), f))
        f = max(seen)[1]
        draw_on_frame(a.a_ws, cams_a[f], PA, deck_idx, GREEN, None,
                      f"IMG_2052 f{f}: the stage-deck patch used (dots)").save(out / "2052-deck-patch.jpg", quality=90)
        name, s, R, t = next(r for r in load_reg(a.reg[0], a.a_world, a.b_world))
        q = s * R @ cD + t
        origin = cF + (level_h - cF @ up) * up
        y_deck = float(rot_between(up, Z)[1] @ (q - origin))
        section(out / "2052-drop-section.png", PB, s * PA @ R.T + t, origin, R @ nD, q, up, drop, err,
                (y_deck - 0.8, y_deck + 1.2))
        print("images:", out / "2052-floor1-patch.jpg", out / "2052-deck-patch.jpg", out / "2052-drop-section.png")


if __name__ == "__main__":
    main()

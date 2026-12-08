#!/usr/bin/env python
"""Which ground-floor parts of a build still stand in walk 2's (IMG_2053) own coordinates, and where they belong.

Walk 2's release world is turned and short of the building (truemetres.py, taper.py). A part that was placed from it
lies on walk 2's points as they are; once those points are put in their true place it no longer does. For every part
that reaches down to the ground floor this samples the model's surface and asks which of the two clouds is there.

  local/venv/bin/python tools/recon/ground_list.py --glb blender/out/mill-grey.glb \
      --out review/recon/ground                      (up to 4 GB of memory)

The ground-floor inventory (spec/inventory/ground-floor.json) holds positions read off walk 2's release track
(local/track/2053), so in walk 2's own coordinates: each is given its true place too, and the model's spot for it (the
build's node, or the inventory audit's) is judged against both.

Writes ground-list.md (the list), ground-list.json and ground-plan.png.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import ConvexHull, cKDTree

import glb
import truemetres as TM
from plyio import read_ply

NEAR = 0.06                       # a sample counts as "there" within this, m
BAND = (0.58, 3.2)                # the heights walk 2 covers; the floor itself would match anything
SAMPLES = 40000                   # at most about this many surface samples per part (huge sheets are sampled coarser)
SEEN = 0.15                       # share of a part's surface that must be there to say walk 2 saw it
WINS = 1.8                        # how much better one placement must be than the other
LARGE = 3.2                       # a part wider than this is building shell: a turn barely moves a ring or a plane
AGREE = 0.30                      # an inventory spot and a model spot this close are the same place
ORANGE, SKY, GREY = (0, 159, 230), (233, 180, 86), (150, 150, 150)       # Okabe-Ito, BGR


def voxel(X, size):
    _, i = np.unique(np.floor(X / size).astype(np.int64), axis=0, return_index=True)
    return X[i]


def hull(xy):
    return xy[ConvexHull(xy).vertices] if len(xy) > 3 else xy


def inventory(path, nodes):
    """Every ground-floor inventory item with a footage position, put in its true place and held against the model."""
    d = json.loads(Path(path).read_text())
    rows = []
    for it in d["items"]:
        f = it.get("footage_xy_m")
        if not f:
            continue
        floor = TM.W2_FLOOR[0] + TM.W2_FLOOR[1] * f[0] + TM.W2_FLOOR[2] * f[1]
        true = TM.walk2_place(np.array([f[0], f[1], floor]))[:2]
        node = (it.get("model") or {}).get("node")
        spot, from_ = None, "-"
        if node and node.startswith("obj:") and node in nodes:
            V = nodes[node].reshape(-1, 3)
            spot, from_ = ((V.min(0) + V.max(0)) / 2)[:2], "this build"
        elif it.get("model_xy_m"):
            spot, from_ = np.array(it["model_xy_m"], float), "inventory audit"
        r = dict(id=it["id"], kind=it.get("kind"), status=(it.get("model") or {}).get("status"), node=node,
                 walk2=[round(float(v), 2) for v in f], true=[round(float(v), 2) for v in true], model_from=from_)
        if spot is None:
            r["verdict"] = "not built: build it at the true spot"
        else:
            dt, dr = float(np.linalg.norm(spot - true)), float(np.linalg.norm(spot - np.array(f)))
            r.update(model=[round(float(v), 2) for v in spot], off_true_cm=int(round(dt * 100)), off_walk2_cm=int(round(dr * 100)))
            r["verdict"] = ("stands in its true place" if dt <= AGREE and dt <= dr else
                            "built on the walk-2 spot: move" if dr <= AGREE and dr < dt else "off both: look")
        rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--glb", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cloud", default="local/recon/2053-ground/points-2053.ply", help="walk 2's points, its own coordinates")
    ap.add_argument("--inventory", default="spec/inventory/ground-floor.json")
    ap.add_argument("--build-floor", type=float, default=0.50,
                    help="the ground floor the --glb was built with: walk 2's cloud is compared at that height, so a floor move "
                         "changes where a part belongs but not which frame it was placed in (release-12: 0.50)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    d = read_ply(a.cloud)
    X = np.stack([d["x"], d["y"], d["z"]], 1).astype(float)
    X = X[d["confidence"] >= 0.3]
    col = np.stack([d["blue"], d["green"], d["red"]], 1)[d["confidence"] >= 0.3]
    raw, true = voxel(X, 0.015), voxel(TM.walk2_place(X) - [0.0, 0.0, TM.W2_FLOOR_Z - a.build_floor], 0.015)
    trees = cKDTree(raw), cKDTree(true)
    rng = np.random.default_rng(0)

    rows, hulls = [], {}
    nodes = glb.load(a.glb)
    inv = inventory(a.inventory, nodes)
    for name, tri in sorted(nodes.items()):
        if not name.startswith(("part:", "obj:")):
            continue
        V = tri.reshape(-1, 3)
        lo, hi = V.min(0), V.max(0)
        c = (lo + hi) / 2
        if not (lo[2] < 2.2 and hi[2] > 0.55 and np.hypot(c[0], c[1]) < 9.0):
            continue
        reach = tri[(tri[:, :, 2].max(1) > BAND[0]) & (tri[:, :, 2].min(1) < BAND[1])]
        if not len(reach):
            continue
        area = float(np.linalg.norm(np.cross(reach[:, 1] - reach[:, 0], reach[:, 2] - reach[:, 0]), axis=1).sum()) / 2
        S = glb.sample(reach, spacing=max(0.025, float(np.sqrt(area / SAMPLES))), rng=rng)[0]
        S = S[(S[:, 2] > BAND[0]) & (S[:, 2] < BAND[1])]
        if len(S) < 40:
            continue
        if len(S) > 5000:
            S = S[rng.choice(len(S), 5000, replace=False)]
        share = [float((t.query(S, distance_upper_bound=NEAR)[0] < NEAR).mean()) for t in trees]
        large = bool(max(hi[0] - lo[0], hi[1] - lo[1]) > LARGE)
        if large:
            verdict = "shell or large: check by hand"
        elif max(share) < SEEN:
            verdict = "not matched (unseen by walk 2, or neither place is right)"
        elif share[0] > WINS * share[1]:
            verdict = "IN WALK-2 COORDINATES: move"
        elif share[1] > WINS * share[0]:
            verdict = "already in its true place"
        else:
            verdict = "either fits: look"
        base = np.array([c[0], c[1], lo[2]])
        moved = TM.walk2_place(base)
        rows.append(dict(part=name, centre=[round(float(v), 2) for v in c], size=[round(float(v), 2) for v in hi - lo],
                         there_as_built=round(share[0], 2), there_if_moved=round(share[1], 2), verdict=verdict,
                         belongs=[round(float(moved[0]), 2), round(float(moved[1]), 2), round(float(moved[2]), 2)],
                         move_cm=int(round(float(np.linalg.norm(moved - base)) * 100))))
        hulls[name] = (hull(V[:, :2]), hull(TM.walk2_place(V)[:, :2]))

    order = ["IN WALK-2 COORDINATES: move", "either fits: look", "shell or large: check by hand",
             "not matched (unseen by walk 2, or neither place is right)", "already in its true place"]
    rows.sort(key=lambda r: (order.index(r["verdict"]), -r["move_cm"]))
    counts = {k: sum(r["verdict"] == k for r in rows) for k in order}
    inv_order = ["built on the walk-2 spot: move", "off both: look", "not built: build it at the true spot", "stands in its true place"]
    inv.sort(key=lambda r: (inv_order.index(r["verdict"]), r["id"]))
    inv_counts = {k: sum(r["verdict"] == k for r in inv) for k in inv_order}
    (out / "ground-list.json").write_text(json.dumps(dict(glb=a.glb, near_m=NEAR, counts=counts, rows=rows,
                                                          inventory_counts=inv_counts, inventory=inv), indent=1) + "\n")
    md = ["# Ground-floor parts and walk 2's coordinates", "",
          f"Build: `{a.glb}`. Walk 2 -> model (`truemetres.walk2_place`): turn {TM.W2_TURN} deg counter-clockwise about its ({TM.W2_AXIS[0]}, {TM.W2_AXIS[1]}), which lands on the upright (0, 0), "
          f"x {TM.W2_K} (`truemetres.py walk2 X Y Z`). \"There\" = share of the part's own surface with a walk-2 point within "
          f"{int(NEAR * 100)} cm. \"Belongs\" = the part's base moved by that rule: a start to place from, not a measurement of that part. "
          f"Heights in \"belongs\" are true metres with floor 0 at {TM.W2_FLOOR_Z}; the build compared has its floor at {a.build_floor}.", "",
          "| verdict | parts |", "|---|---|"] + [f"| {k} | {v} |" for k, v in counts.items()] + [""]
    for k in order:
        sel = [r for r in rows if r["verdict"] == k]
        if not sel:
            continue
        md += [f"## {k} ({len(sel)})", "", "| # | part | centre now (x, y) | there as built | there if moved | belongs (x, y, base z) | move |", "|---|---|---|---|---|---|---|"]
        md += [f"| {rows.index(r) + 1} | `{r['part']}` | {r['centre'][0]}, {r['centre'][1]} | {int(r['there_as_built'] * 100)} % | {int(r['there_if_moved'] * 100)} % | "
               f"{r['belongs'][0]}, {r['belongs'][1]}, {r['belongs'][2]} | {r['move_cm']} cm |" for r in sel]
        md.append("")
    md += ["## The inventory's footage positions, in their true places", "",
           f"`{a.inventory}` positions are walk 2's own; \"true\" = `truemetres.walk2_place`. Heights above the ground floor read "
           f"on walk 2 are x {TM.W2_K}. A model spot is judged only to {int(AGREE * 100)} cm (these positions are rough).", "",
           "| verdict | items |", "|---|---|"] + [f"| {k} | {v} |" for k, v in inv_counts.items()] + [""]
    for k in inv_order:
        sel = [r for r in inv if r["verdict"] == k]
        if not sel:
            continue
        md += [f"### {k} ({len(sel)})", "", "| item | status then | walk-2 x, y | TRUE x, y | model x, y | off true | off walk-2 | model spot from |",
               "|---|---|---|---|---|---|---|---|"]
        md += [f"| `{r['id']}` | {r['status']} | {r['walk2'][0]}, {r['walk2'][1]} | {r['true'][0]}, {r['true'][1]} | "
               + (f"{r['model'][0]}, {r['model'][1]} | {r['off_true_cm']} cm | {r['off_walk2_cm']} cm | {r['model_from']} |" if "model" in r else "- | - | - | - |")
               for r in sel]
        md.append("")
    (out / "ground-list.md").write_text("\n".join(md))

    S_PX, H = 105, 800                                      # plan: walk 2's points in true metres, north up
    img = np.full((2 * H, 2 * H, 3), 255, np.uint8)
    T = TM.walk2_place(X)
    band = (T[:, 2] > TM.W2_FLOOR_Z + 0.2) & (T[:, 2] < TM.W2_FLOOR_Z + 2.1)
    px = lambda p: np.stack([H + p[:, 0] * S_PX, H - p[:, 1] * S_PX], 1).astype(np.int32)
    q = px(T[band])
    ok = (q >= 0).all(1) & (q < 2 * H).all(1)
    img[q[ok, 1], q[ok, 0]] = (255 - 0.55 * (255 - col[band][ok].astype(float))).astype(np.uint8)
    for i, r in enumerate(rows):
        if r["verdict"] != order[0]:
            continue
        now, then = hulls[r["part"]]
        cv2.polylines(img, [px(now)], True, ORANGE, 2)
        cv2.polylines(img, [px(then)], True, SKY, 2)
        cv2.arrowedLine(img, tuple(int(v) for v in px(now).mean(0)), tuple(int(v) for v in px(then).mean(0)), GREY, 1, tipLength=0.2)
        cv2.putText(img, str(i + 1), tuple(int(v) for v in px(then).mean(0)), 0, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(img, "walk 2 in model coordinates (true metres), north up. Orange: where the part is in the build; blue: where it belongs; numbers: ground-list.md", (12, 28), 0, 0.65, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.imwrite(str(out / "ground-plan.png"), img)
    print(counts)
    print("inventory:", inv_counts)
    for r in rows[:60]:
        print(f"{r['verdict'][:14]:14s} {r['part']:38s} as built {r['there_as_built']:.2f}  moved {r['there_if_moved']:.2f}  move {r['move_cm']} cm")


if __name__ == "__main__":
    main()

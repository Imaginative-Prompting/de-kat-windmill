"""(the ground-floor work: rows may be in world "gf" = the clip's own solved world, used as is; adds owner and area columns.)
The stage-door inventory: reads review/entry-r13/inventory.json (rows measured in IMG_2052's segment worlds), adds each row's
centre in the model's (stage) world and the distance to our matching objects (from a model region dump), and writes
inventory.md plus one contact sheet per row: the frame crop | the same crop with the measured box (magenta) and our object's
wireframe (cyan) drawn from the solved camera.

Worlds: 'stair' = the stair-segment alignment of local/track/2052/cameras.json; stage = M . stair with M a yaw of
inventory.json's world.stair_to_stage_yaw_deg about the upright (review/entry-r13/stair-to-stage.json); 'drive' = the
drive-floor segment, taken as the model's world until the tracking work promotes a correction.
usage: inventory.py <inventory.json> <model-region.npz> [--sheets] [--only id,id]"""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import cv2
sys.path.insert(0, str(Path(__file__).parent))
import cams as C

ap = argparse.ArgumentParser()
ap.add_argument("inv"); ap.add_argument("model"); ap.add_argument("--sheets", action="store_true"); ap.add_argument("--only", default="")
a = ap.parse_args()
inv_path = Path(a.inv)
inv = json.load(open(inv_path))
yaw = np.radians(inv["world"]["stair_to_stage_yaw_deg"])
Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
model = np.load(a.model)
rows_cam = C.load()


def to_stage(X, world):
    X = np.asarray(X, float)
    return X @ Rz.T if world == "stair" else X


def to_world(Xs, world):  # model (stage) world -> the row's segment world
    Xs = np.asarray(Xs, float)
    return Xs @ Rz if world == "stair" else Xs


def box_corners(g):
    """g: {c, az, el, size [L, W, H]} -> 8 corners. az clockwise from north, el up; L along the axis."""
    az, el = np.radians(g.get("az", 0.0)), np.radians(g.get("el", 0.0))
    u = np.array([np.sin(az) * np.cos(el), np.cos(az) * np.cos(el), np.sin(el)])
    w = np.array([np.cos(az), -np.sin(az), 0.0])
    v = np.cross(u, w)
    if abs(g.get("el", 0.0)) > 89:  # vertical member: W east-west, H north-south
        u, w, v = np.array([0, 0, 1.0]), np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
    L, W, H = g["size"]
    c = np.array(g["c"], float)
    return np.array([c + su * L / 2 * u + sw * W / 2 * w + sv * H / 2 * v
                     for su in (-1, 1) for sw in (-1, 1) for sv in (-1, 1)])


EDGES = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)]


def ours_near(row):
    out = []
    cs = to_stage(row["geom"]["c"], row["world"])
    for oid in row.get("ours", []):
        if oid not in model.files:
            out.append(dict(id=oid, in_dump=False))
            continue
        T = model[oid].reshape(-1, 3)
        d = np.linalg.norm(T - cs, axis=1)
        lo, hi = T.min(0), T.max(0)
        out.append(dict(id=oid, in_dump=True, nearest_cm=round(float(d.min()) * 100, 1),
                        bbox_min=np.round(lo, 3).tolist(), bbox_max=np.round(hi, 3).tolist()))
    return out


def sheet(row, out_dir):
    g = row["geom"]
    tiles = []
    for f in row["frames_sheet"]:
        p = C.FR / f"f{f:06d}.jpg"
        if not p.exists() or f not in rows_cam:
            continue
        cam = C.Cam(rows_cam[f]); img = cv2.imread(str(p)); ov = img.copy()
        K = box_corners(g); uv, d = cam.project(K)
        if (d <= 0.05).any():
            continue
        for oid in row.get("ours", []):
            if oid in model.files:
                T = to_world(model[oid].reshape(-1, 3), row["world"])
                tu, td = cam.project(T)
                tu = tu.reshape(-1, 3, 2); td = td.reshape(-1, 3)
                for t, dd in zip(tu, td):
                    if (dd > 0.05).all() and np.abs(t).max() < 2e4:
                        cv2.polylines(ov, [t.astype(np.int32)], True, (255, 255, 0), 2)
        for i, j in EDGES:
            cv2.line(ov, tuple(uv[i].astype(int)), tuple(uv[j].astype(int)), (255, 0, 255), 6)
        x0, y0 = np.clip(uv.min(0) - 350, 0, [3839, 2159]).astype(int)
        x1, y1 = np.clip(uv.max(0) + 350, 0, [3839, 2159]).astype(int)
        if x1 - x0 < 200 or y1 - y0 < 200:
            continue
        L = img[y0:y1, x0:x1]; R = ov[y0:y1, x0:x1]
        s = 520 / max(L.shape[0], 1)
        L = cv2.resize(L, None, fx=s, fy=s); R = cv2.resize(R, None, fx=s, fy=s)
        t = np.hstack([L, np.full((L.shape[0], 6, 3), 30, np.uint8), R])
        cv2.putText(t, f"the f{f}", (8, 28), 0, 0.8, (0, 255, 255), 2)
        cv2.putText(t, "measured (magenta) / ours (cyan)", (L.shape[1] + 14, 28), 0, 0.7, (0, 255, 255), 2)
        tiles.append(t)
    if not tiles:
        return None
    w = max(t.shape[1] for t in tiles)
    tiles = [np.hstack([t, np.zeros((t.shape[0], w - t.shape[1], 3), np.uint8)]) for t in tiles]
    head = np.zeros((44, w, 3), np.uint8)
    cv2.putText(head, f"{row['id']}  {row['name']}  [{row['verdict']}]", (8, 30), 0, 0.85, (255, 255, 255), 2)
    out = out_dir / f"{row['id']}.jpg"
    cv2.imwrite(str(out), np.vstack([head] + tiles), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return out


only = set(s for s in a.only.split(",") if s)
sheet_dir = inv_path.parent / "sheets"
sheet_dir.mkdir(exist_ok=True)
for row in inv["rows"]:
    cs = to_stage(row["geom"]["c"], row["world"])
    row["computed"] = dict(centre_stage_cm=np.round(cs * 100, 1).tolist(), ours=ours_near(row))
    if a.sheets and (not only or row["id"] in only):
        s = sheet(row, sheet_dir)
        row["computed"]["sheet"] = str(s.relative_to(inv_path.parent)) if s else None
json.dump(inv, open(inv_path, "w"), indent=1)


def cm(v):
    return ", ".join(f"{x:.0f}" for x in v)


md = [f"# {inv['title']}", "", inv["intro"], "",
      "| id | area | object | the frames | measured centre (cm, model world) | size L×W×H (cm) | axis az/el | method | ours | verdict | owner |",
      "|---|---|---|---|---|---|---|---|---|---|---|"]
for row in inv["rows"]:
    g = row["geom"]
    ours = "; ".join(f"`{o['id']}`" + (f" ({o['nearest_cm']:.0f} cm)" if o.get("in_dump") else "") for o in row["computed"]["ours"]) or "none"
    md.append(f"| {row['id']} | {row.get('area', '')} | {row['name']} | {row['frames']} | {cm(row['computed']['centre_stage_cm'])} ({row['world']}) | "
              f"{' × '.join(f'{x * 100:.0f}' for x in g['size'])} | {g.get('az', 0):.0f}/{g.get('el', 0):.0f} | {row['method']} | {ours} | "
              f"**{row['verdict']}** {row.get('note', '')} | {row.get('owner', '')} |")
md += ["", "## Open", ""] + [f"- {s}" for s in inv.get("open", [])]
(inv_path.parent / "inventory.md").write_text("\n".join(md) + "\n")
print("rows", len(inv["rows"]), "->", inv_path.parent / "inventory.md")

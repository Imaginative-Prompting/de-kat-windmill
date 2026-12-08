"""The re-placement list: which parts, placed off the old drive/stair cameras, the next placement pass should re-place, and where to start.

  local/venv/bin/python tools/recon/replace_list.py --config tools/recon/picks/2052-gate.json --gate <gate out dir> \
      --glb <the GLB that gate ran on> --owners tools/recon/picks/2052-replace-owners.json --out review/recon/replace

Reads the true-metre gate (fit.json: the list, its advice, each part's verdict), the camera-frame moves (replace.json),
the model, the 281 cameras and the dense cloud. For every part it computes a STARTING GUESS: the camera-frame
similarity applied to the part's centre (its size is kept), then settled on what is measured (floor-1 5.22, the drive-floor
board face 4.16 with the octagon turned 1.5 deg), and draws it on the best frames (the ones where nothing nearer in the
dense cloud hides it): blue = as built, orange = the guess.
A guess is not a measurement: the pictures are how a placement pass sees where the thing really is.
Writes replace-list.md, replace-list.json and sheet-*.png. Stops if a listed part has no owner or two.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

import cv2
import numpy as np

import glb as glbio
from fit import cams_world
from plyio import read_ply
from truemetres import SHELL, board_face

ROOT = Path(__file__).resolve().parents[2]
FLOOR1 = 5.22                      # review, 7 Dec: measured drive floor, true metres
BOARD_FLAT = float(board_face(6.2))             # wall boards' inside face at drive-floor eye height (truemetres.SHELL)
FLAT0_BEARING = SHELL["flat0_az"]
KEG_TIER = 0.555                   # top-tier kegs sit this far above the floor (build)
BLUE, ORANGE, WHITE = (233, 180, 86), (0, 159, 230), (255, 255, 255)     # BGR, Okabe-Ito sky blue and orange


def flat_normals():
    a = np.radians(FLAT0_BEARING + 45 * np.arange(8))
    return np.stack([np.sin(a), np.cos(a), np.zeros(8)], 1)


def crease_edges(tri, angle_deg=25.0):
    """Edges worth drawing: open edges and edges where the surface turns by more than angle_deg."""
    pts, inv = np.unique(tri.reshape(-1, 3).round(4), axis=0, return_inverse=True)
    f = inv.reshape(-1, 3)
    n = np.cross(pts[f[:, 1]] - pts[f[:, 0]], pts[f[:, 2]] - pts[f[:, 0]])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    face = np.tile(np.arange(len(f)), 3)
    order = np.lexsort((e[:, 1], e[:, 0]))
    e, face = e[order], face[order]
    first = np.ones(len(e), bool)
    first[1:] = np.any(e[1:] != e[:-1], axis=1)
    start = np.flatnonzero(first)
    count = np.diff(np.append(start, len(e)))
    keep = count != 2
    two = np.flatnonzero(count == 2)
    cos = np.einsum("ij,ij->i", n[face[start[two]]], n[face[start[two] + 1]])
    keep[two] = cos < np.cos(np.radians(angle_deg))
    return pts, e[start[keep]]


def project(cam, P):
    X = (P - cam["C"]) @ cam["R"].T
    fx, fy, cx, cy = cam["K"]
    z = X[:, 2]
    safe = np.where(z > 0.15, z, np.nan)
    return np.stack([fx * X[:, 0] / safe + cx, fy * X[:, 1] / safe + cy], 1)


def draw(img, cam, pts, edges, colour, width):
    uv = project(cam, pts)
    for a, b in edges:
        p, q = uv[a], uv[b]
        if np.isfinite(p).all() and np.isfinite(q).all() and max(np.abs(p).max(), np.abs(q).max()) < 8000:
            cv2.line(img, (int(p[0]), int(p[1])), (int(q[0]), int(q[1])), colour, width, cv2.LINE_AA)


def text(img, s, org, scale=0.62, colour=WHITE):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, 1, cv2.LINE_AA)


CELL = 10                          # depth-buffer cell, pixels


def depth_buffers(xyz, by_frame):
    """Nearest dense point per cell for every camera: what stands in front of what."""
    out = {}
    for frame, cam in by_frame.items():
        X = (xyz - cam["C"].astype(np.float32)) @ cam["R"].T.astype(np.float32)
        X = X[X[:, 2] > 0.15]
        fx, fy, cx, cy = cam["K"]
        u = ((fx * X[:, 0] / X[:, 2] + cx) // CELL).astype(np.int32)
        v = ((fy * X[:, 1] / X[:, 2] + cy) // CELL).astype(np.int32)
        W, H = int(cam["w"]) // CELL + 1, int(cam["h"]) // CELL + 1
        ok = (u >= 0) & (u < W) & (v >= 0) & (v < H)
        buf = np.full(W * H, np.inf, np.float32)
        np.minimum.at(buf, v[ok] * W + u[ok], X[ok, 2])
        out[frame] = buf.reshape(H, W)
    return out


def best_frames(guess_pts, buffers, by_frame, want=3, apart=45):
    """Frames where the part is large, inside the image and not hidden behind something nearer (the dense points)."""
    sample = guess_pts if len(guess_pts) <= 600 else guess_pts[np.random.default_rng(0).choice(len(guess_pts), 600, replace=False)]
    centre = (guess_pts.min(0) + guess_pts.max(0)) / 2
    depth_of_part = float(np.linalg.norm(guess_pts.max(0) - guess_pts.min(0)))
    slack = min(0.45, 0.12 + 0.5 * depth_of_part)     # the part's own near side may stand this far in front of a vertex
    # everything on this list is indoors: a camera outside the boards (or above the floor-2 boards) cannot see it
    indoors = {f for f, c in by_frame.items() if float((flat_normals() @ c["C"]).max()) < BOARD_FLAT - 0.15 and c["C"][2] < 8.7}
    scored = []
    for frame, cam in by_frame.items():
        if frame not in indoors:
            continue
        X = (sample - cam["C"]) @ cam["R"].T
        z = X[:, 2]
        front = z > 0.15
        fx, fy, cx, cy = cam["K"]
        u = np.where(front, fx * X[:, 0] / np.where(front, z, 1) + cx, -1)
        v = np.where(front, fy * X[:, 1] / np.where(front, z, 1) + cy, -1)
        ok = front & (u >= 0) & (u < cam["w"]) & (v >= 0) & (v < cam["h"])
        share = float(ok.mean())
        if share < 0.35:
            continue
        near = buffers[frame][(v[ok] // CELL).astype(int), (u[ok] // CELL).astype(int)]
        visible = float((z[ok] <= near + slack).mean())
        mid = project(cam, centre[None])[0]
        if not np.isfinite(mid).all():
            continue
        central = 1.0 - 0.6 * min(1.0, np.hypot((mid[0] - cam["w"] / 2) / cam["w"], (mid[1] - cam["h"] / 2) / cam["h"]) * 1.6)
        dist = float(np.linalg.norm(cam["C"] - centre))
        scored.append((share * central * visible ** 3 / max(dist, 0.8), frame, visible, dist))
    picked = []
    for _, frame, visible, dist in sorted(scored, reverse=True):
        if all(abs(frame - g[0]) >= apart for g in picked):
            picked.append((frame, visible, dist))
        if len(picked) == want:
            break
    return picked


def tile(img, cam, shapes, size=(640, 480)):
    both = np.concatenate([project(cam, s) for s in shapes])
    both = both[np.isfinite(both).all(axis=1)]
    if not len(both):
        return cv2.resize(img, size)
    lo = np.clip(np.percentile(both, 1, axis=0), 0, [cam["w"], cam["h"]])
    hi = np.clip(np.percentile(both, 99, axis=0), 0, [cam["w"], cam["h"]])
    c = (lo + hi) / 2
    half = np.maximum((hi - lo) / 2 * 1.35, [300, 225])
    if half[0] / half[1] > size[0] / size[1]:
        half[1] = half[0] * size[1] / size[0]
    else:
        half[0] = half[1] * size[0] / size[1]
    scale = min(1.0, cam["w"] / (2 * half[0]), cam["h"] / (2 * half[1]))
    half *= scale
    c = np.clip(c, half, [cam["w"] - half[0], cam["h"] - half[1]])
    x0, y0 = (c - half).astype(int)
    x1, y1 = (c + half).astype(int)
    return cv2.resize(img[max(y0, 0):y1, max(x0, 0):x1], size, interpolation=cv2.INTER_AREA)


def build_line(build_dirs, name):
    base = name.split(":", 1)[1]
    stem = re.sub(r"-\d+$", "-{", base)
    for pat in (f"'{base}'", f'"{base}"', stem):
        for d in build_dirs:
            for f in ("blender/build_mill.py", "blender/props/props.py", "blender/props/displays.py"):
                p = d / f
                if not p.exists():
                    continue
                for n, line in enumerate(p.read_text().split("\n"), 1):
                    if pat in line and ("obj(" in line or "_finalize_obj" in line or "append((" in line or "name" in line):
                        return f"{f}:{n}"
    return ""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("config", "gate", "glb", "owners", "out"):
        ap.add_argument(f"--{k}", required=True, type=Path)
    a = ap.parse_args()
    cfg = json.loads(a.config.read_text())
    gate = json.loads((a.gate / "fit.json").read_text())
    sha = hashlib.sha256(a.glb.read_bytes()).hexdigest()[:16]
    if sha != gate["glb_sha256"]:
        raise SystemExit(f"{a.glb} ({sha}) is not the build the gate ran on ({gate['glb_sha256']})")
    owners = json.loads(a.owners.read_text())
    listed = {r["part"]: r for r in gate["replacement_list"]}
    where = {}
    for group in ("new_seat", "wall", "excluded"):
        for name in owners[group]:
            if name in where:
                raise SystemExit(f"{name} is in both {where[name]} and {group}")
            where[name] = group
    unowned = sorted(set(listed) - set(where))
    if unowned:
        raise SystemExit("on the gate's list with no owner: " + ", ".join(unowned))
    gone = sorted(set(where) - set(listed))
    moves = json.loads((ROOT / cfg["moves"]).read_text())["transforms"]
    parts = glbio.load(a.glb)
    rows = {r["part"]: r for r in gate["parts"]}
    by_frame, images = {}, {}
    for ws, world in cfg["workspaces"]:
        for c in cams_world(ROOT / ws, ROOT / world):
            frame = int(re.search(r"(\d+)", c["name"]).group(1))
            by_frame[frame] = c
            images[frame] = ROOT / ws / "images" / c["name"]
    cloud = read_ply(ROOT / cfg["points"])
    xyz = np.stack([cloud["x"], cloud["y"], cloud["z"]], 1).astype(np.float32)
    buffers = depth_buffers(xyz[::3], by_frame)
    build_dirs = [a.glb.resolve().parents[2]]
    normals = flat_normals()
    a.out.mkdir(parents=True, exist_ok=True)
    result, tiles = {}, {"new_seat": [], "wall": []}
    for group in ("new_seat", "wall"):
        for name, info in owners[group].items():
            if name not in listed:
                continue
            tri = parts[name]
            pts, edges = crease_edges(tri)
            T = moves[listed[name]["camera_frame"]]
            centre = pts.mean(0)
            moved = T["scale"] * np.array(T["R"]) @ centre + np.array(T["t"])
            snap = info["snap"]
            guess = pts + (0 if snap == "asbuilt" else moved - centre)
            flat = gate["flat"].get(name) if info.get("fix_has_position") else None
            if flat:          # the gate triangulated or outlined it on the frames: that is a measurement, not a guess
                ref = np.array(flat["model_centre"], float)
                if flat["what"] == "top edge":
                    ref[2] += flat["model_size_cm"][1] / 200.0
                guess = pts + np.array(flat["measured"]) - ref
            elif snap in ("floor", "stack"):
                guess[:, 2] += FLOOR1 + (KEG_TIER if snap == "stack" else 0.0) - guess[:, 2].min()
            elif snap == "wall":
                support = guess @ normals.T
                k = int(np.unravel_index(np.argmax(support), support.shape)[1])
                face = float(board_face(guess[:, 2].mean()))          # the wall leans in: its face at the thing's height
                guess = guess + (face - 0.006 - support[:, k].max()) * normals[k]
            elif info.get("fix_has_position"):
                raise SystemExit(f"{name} is marked as measured but the gate holds no flat-board result for it")
            picks = best_frames(pts if snap == "none" else guess, buffers, by_frame)
            shots = []
            for frame, _, _ in picks[:2]:
                img = cv2.imread(str(images[frame]))
                cam = by_frame[frame]
                draw(img, cam, pts, edges, BLUE, 2)
                shapes = [pts]
                if snap not in ("none", "asbuilt"):
                    draw(img, cam, guess, edges, ORANGE, 2)
                    shapes.append(guess)
                t = tile(img, cam, shapes)
                text(t, f"{name.split(':', 1)[1]}  f{frame}", (8, 22))
                shots.append(t)
            while len(shots) < 2:
                shots.append(np.zeros((480, 640, 3), np.uint8))
            tiles[group].append(np.concatenate(shots, axis=1))
            row = rows.get(name)
            g = (guess.min(0) + guess.max(0)) / 2
            b = (pts.min(0) + pts.max(0)) / 2
            result[name] = dict(
                group=group, what=info["what"], build=build_line(build_dirs, name), cameras=listed[name]["camera_frame"],
                advice=listed[name]["advice"], gate=(row["result"] if row else "not seen"),
                measured=(row["measured"] if row else ""), as_built_centre=[round(float(v), 3) for v in b],
                size=[round(float(v), 3) for v in pts.max(0) - pts.min(0)],
                start_centre=None if snap == "none" else [round(float(v), 3) for v in g],
                start_bottom_z=None if snap == "none" else round(float(guess[:, 2].min()), 3), snap=snap,
                move_cm=None if snap == "none" else round(100 * float(np.linalg.norm(g - b)), 1),
                frames=[f for f, _, _ in picks], measured_by_gate=bool(flat))

    for group, rowsheet in tiles.items():
        for page in range((len(rowsheet) + 4) // 5):
            sheet = np.concatenate(rowsheet[page * 5:page * 5 + 5], axis=0)
            head = np.zeros((34, sheet.shape[1], 3), np.uint8)
            text(head, "blue: as built (release)   orange: start (gate-measured boards, else a camera-frame guess)", (8, 23))
            cv2.imwrite(str(a.out / f"sheet-{group}-{page + 1}.png"), np.concatenate([head, sheet], axis=0))

    notes = owners.get("checked", {})
    for name, r in result.items():
        r["checked"] = notes.get(name, "")
    excluded = {n: owners["excluded"][n] for n in owners["excluded"] if n in listed}
    (a.out / "replace-list.json").write_text(json.dumps(dict(
        gate=str(a.gate), glb_sha256=sha, floor1=FLOOR1, board_flat=BOARD_FLAT, flat0_bearing=FLAT0_BEARING,
        camera_moves=moves, parts=result, excluded=excluded, no_longer_listed=gone), indent=1))

    def table(group):
        out = ["| part | what | build | gate | start: centre x, y, z (bottom z) | size m | moves cm | the frames | checked on the sheet |",
               "|---|---|---|---|---|---|---|---|---|"]
        for name, r in result.items():
            if r["group"] != group:
                continue
            start = "no single position" if r["start_centre"] is None else \
                ("MEASURED " if r["measured_by_gate"] else "") + \
                f"{r['start_centre'][0]:.2f}, {r['start_centre'][1]:.2f}, {r['start_centre'][2]:.2f} ({r['start_bottom_z']:.2f})"
            verdict = r["gate"] + (f": {r['measured']}" if r["measured"] else "")
            out.append(f"| `{name}` | {r['what']} | {r['build']} | {verdict} | {start} | "
                       f"{r['size'][0]:.2f} x {r['size'][1]:.2f} x {r['size'][2]:.2f} | "
                       f"{'-' if r['move_cm'] is None else int(round(r['move_cm']))} | "
                       f"{', '.join('f' + str(f) for f in r['frames'])} | {r['checked']} |")
        return out

    n_new = sum(r["group"] == "new_seat" for r in result.values())
    n_wall = sum(r["group"] == "wall" for r in result.values())
    L = [f"# Re-placement list from the true-metre gate (release build {sha})", "",
         f"{len(listed)} parts were placed off the release drive/stair cameras. **The next placement pass takes {n_new + n_wall}**: its "
         f"own {n_new}, then the {n_wall} hung on the wall, plus the missing things listed below. {len(excluded)} have other "
         "owners.", "",
         "## How to use it (review, 7 Dec 10:4x)", "",
         "- Read and measure from about 15:00, into a measured spec file. Edit prop files only after merging fix's shell "
         "(one leaning octagon, floor 5.22): fix is editing build_mill.py and props.py now.",
         "- Take nothing out of the model without the review's OK. For anything 'not identified' or 'confirm it "
         "exists': look on every frame that faces the spot and send that evidence first.",
         f"- Everything here is the MODEL's coordinates in true metres (the upright at x = y = 0). Floor-1 {FLOOR1}; the wall "
         f"boards' inside face {SHELL['inner_r']} - {SHELL['lean']} x (z - {SHELL['z_ref']}) square-on, flat normals {FLAT0_BEARING:.1f} + 45k. "
         "The cameras to use give these coordinates directly: the two workspaces and `world-A/B.json` in "
         "`local/recon/2052-door-drive/v4-true/` (tools/recon/picks/2052-gate.json). A number taken in raw v4 goes into "
         "the model by `truemetres.model_from_v4`.",
         "- A 'start' marked MEASURED was triangulated or outlined on the frames by the gate (outlined boards: their corner "
         f"points are in `{a.gate}/fit.json`, flat -> part -> outline -> real). Any other start is a guess: "
         "the camera-frame move of the part's centre (similarity, drive "
         f"scale {moves['drive']['scale']:.3f}, stair {moves['stair']['scale']:.3f}; sizes picked off the old photos grow by "
         "the same factor, sizes from records do not), then put on the floor or the board face. Look at its sheet, then "
         "measure on the frames.",
         "- Frame numbers are IMG_2052's. Flat boards: `flat_check.py`; edges and posts: `posts.py`; prove it with the "
         "geometry gate (README).", "",
         f"## The next placement pass's own parts ({n_new})", "", "Sheets: `sheet-new_seat-*.png`.", ""] + table("new_seat") + [
         "", f"## Hung on the wall ({n_wall}): the next placement pass places them ALONG the wall once fix's shell has landed",
         "", "Fix's shell moves them straight out with the board face (and puts the MEASURED ones where the gate measured "
         "them). Their places along the wall are still from the old cameras. Sheets: `sheet-wall-*.png`.", ""] + table("wall") + [
         "", "## Missing in ours, also the next pass's (none of ours within 20 cm)", "",
         "| what | centre x, y, z | size m | frames |", "|---|---|---|---|"] + [
         f"| {m['what']} | {m['centre'][0]:.2f}, {m['centre'][1]:.2f}, {m['centre'][2]:.2f} | {m['size']} | {m['frames']} |"
         for m in owners.get("missing", [])] + [
         "", f"## Not on the next pass's list ({len(excluded)})", "", "| part | group | who / why |", "|---|---|---|"] + [
         f"| `{n}` | {v[0]} | {v[1]} |" for n, v in excluded.items()]
    (a.out / "replace-list.md").write_text("\n".join(L) + "\n")
    print(f"{n_new} next pass, {n_wall} wall, {len(excluded)} excluded, of {len(listed)}"
          + (f"; in the owners file but no longer listed: {', '.join(gone)}" if gone else ""))
    print(f"wrote {a.out / 'replace-list.md'}")


if __name__ == "__main__":
    main()

"""The geometry gate (review, 7 Dec: the block gate is necessary, not sufficient; to ship, every part the footage sees must
also sit within tolerance of what the footage measures). One build in, one report out: <out>/fit.md, fit.json,
flat-boards.png and patches.png.

  local/venv/bin/python tools/recon/geometry_gate.py --config tools/recon/picks/2052-gate.json
      --glb blender/out/mill-grey.glb --out <dir> [--reuse-fits]

Three measurements, all from the video:
  1. fit.py on the dense stereo points, and again on the splat's surfaces (a second estimator): every part;
  2. flat_check.py on picked frame pixels: where flat boards sit in their own plane and how big they are (depth cannot see a
     board slid along its wall);
  3. patches: pieces of real surface found by hand (the config says how to cut each from the data), scored as the distance
     from each real point to the nearest surface of this build that can be SEEN from where a phone was (Blender ray casts,
     visible_blender.py), so a face hidden behind another never counts and a fix shows as soon as it is built.
Parts: PASS where the estimators that see it put it within tolerance AND at least two thirds of its seen surface is within
it (the hand-found surfaces' bar), FAIL where they say it is off or that nothing is there, UNPROVEN where they disagree,
less than two thirds is within tolerance, find no surface to compare, the part was turning while it was filmed, or it is a flat
board nobody has picked. The gate FAILS on any FAIL; unproven items are listed for another check. Tolerance and frame are
the config's. --reuse-fits keeps fit-points.json / fit-splat.json made from the same model file. Run through the GPU queue
(cpu, about 12 min, 8 GB).
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

import glb as glbio
from fit import depth_map, frames_of, load_views, matches_of, near_box, placed_by
from flat_check import OURS, REAL, workspace_cameras
from plyio import read_ply
from splat_check import turning_names

ROOT = Path(__file__).resolve().parents[2]                       # the repo root
HERE = Path(__file__).resolve().parent
BLENDER = os.environ.get("BLENDER") or next((p for p in ("/Applications/Blender.app/Contents/MacOS/Blender",
                                                 shutil.which("blender")) if p and Path(p).exists()), "blender")


# ---------------------------------------------------------------- the real-surface patches
def project(cam, P):
    X = (P - cam["C"]) @ cam["R"].T
    z = X[:, 2]
    fx, fy, cx, cy = cam["K"]
    front = z > 0.15
    u = np.where(front, fx * X[:, 0] / np.where(front, z, 1) + cx, -1.0)
    v = np.where(front, fy * X[:, 1] / np.where(front, z, 1) + cy, -1.0)
    return u, v, z, front & (u >= 0) & (u < cam["w"] - 1) & (v >= 0) & (v < cam["h"] - 1)


def select(sel, P, N, cams):
    """Real points of one patch, as (points, their indices in P or None). P, N: the confident dense stereo points and
    their normals; a rule that takes its points from the splat's depth has no indices."""
    stereo = lambda m: (P[m], np.flatnonzero(m))
    kind = sel["kind"]
    if kind == "view_box":                  # points seen inside a rectangle of one of the frames, nearer than max_depth
        u, v, z, ok = project(cams[sel["frame"]], P)
        u0, v0, u1, v1 = sel["box"]
        return stereo(ok & (u >= u0) & (u < u1) & (v >= v0) & (v < v1) & (z < sel["max_depth"]))
    if kind == "plane":                     # a vertical face: through `centre`, normal toward compass azimuth `normal_az`
        a = np.radians(sel["normal_az"])
        n = np.array([np.sin(a), np.cos(a)])
        t = np.array([n[1], -n[0]])
        d = P[:, :2] - np.array(sel["centre"])
        m = (np.abs(d @ n) < sel.get("half", 0.02)) & (np.abs(d @ t) < sel["halfspan"]) & (P[:, 2] > sel["z"][0])
        return stereo(m & (P[:, 2] < sel["z"][1]) & (np.abs(N[:, :2] @ n) > 0.85))
    if kind == "cylinder":                  # surfaces around a vertical axis, facing out
        d = P[:, :2] - np.array(sel["axis"])
        r = np.linalg.norm(d, axis=1)
        radial = np.abs((d * N[:, :2]).sum(1)) / np.maximum(r * np.linalg.norm(N[:, :2], axis=1), 1e-9)
        m = (r > sel["r"][0]) & (r < sel["r"][1]) & (P[:, 2] > sel["z"][0]) & (P[:, 2] < sel["z"][1]) & (radial > 0.8)
        return stereo(m & (np.abs(N[:, 2]) < 0.6))
    if kind == "wall_flat":                 # a face at radius r from the axis behind one flat of the octagon
        a = np.radians(sel["outward_az"])
        n = np.array([np.sin(a), np.cos(a)])
        t = np.array([n[1], -n[0]])                                  # along the face, clockwise seen from above
        lean = sel.get("lean", 0.0)                                  # metres it comes in per metre up (r given at z_ref)
        radius = sel["r"] - lean * (P[:, 2] - sel.get("z_ref", 0.0)) if lean else sel["r"]
        side = P[:, :2] @ t
        m = (np.abs(P[:, :2] @ n - radius) < sel.get("half", 0.03)) & (np.abs(side) < sel["halfspan"])
        m &= (P[:, 2] > sel["z"][0]) & (P[:, 2] < sel["z"][1])
        if "gap" in sel:                                             # an opening along the face that is not this surface
            m &= (side < sel["gap"][0]) | (side > sel["gap"][1])
        if not lean and "face" not in sel:
            return stereo(m & (np.abs(N[:, 2]) < 0.35) & (np.abs(N[:, :2] @ n) > 0.9))
        out = np.array([n[0], n[1], lean]) / np.hypot(1.0, lean)     # the face's own outward normal
        sign = {"outer": 1.0, "inner": -1.0}[sel["face"]]
        return stereo(m & (sign * (N @ out) > sel.get("align", 0.8)))
    if kind == "floor":                     # flat surfaces facing up, in a ring about the upright (`r`) or an x, y `box`
        m = (P[:, 2] > sel["z"][0]) & (P[:, 2] < sel["z"][1]) & (N[:, 2] > sel.get("align", 0.9))
        if "r" in sel:
            r = np.hypot(P[:, 0], P[:, 1])
            m &= (r > sel["r"][0]) & (r < sel["r"][1])
        if "box" in sel:
            (x0, x1), (y0, y1) = sel["box"]
            m &= (P[:, 0] > x0) & (P[:, 0] < x1) & (P[:, 1] > y0) & (P[:, 1] < y1)
        return stereo(m)
    if kind == "red_edge":                  # a painted edge in one frame, put in 3-D by the splat's median depth there
        c = cams[sel["frame"]]
        img = cv2.imread(str(c["image"]))
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        red = (((hsv[..., 0] < 8) | (hsv[..., 0] > 170)) & (hsv[..., 1] > 150) & (hsv[..., 2] > 60)).astype(np.uint8)
        red[:, :sel["x0"]] = 0
        red[:, sel["x1"]:] = 0
        red[sel["y1"]:] = 0
        _, lab, stats, _ = cv2.connectedComponentsWithStats(red)
        y, x = np.nonzero(lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])))
        depth = np.load(ROOT / sel["median_depth"])["depth"]
        z = depth[(y * depth.shape[0]) // img.shape[0], (x * depth.shape[1]) // img.shape[1]]
        fx, fy, cx, cy = c["K"]
        ray = np.stack([(x + 0.5 - cx) / fx, (y + 0.5 - cy) / fy, np.ones(len(x))], 1)
        return (c["C"] + (ray * z[:, None]) @ c["R"])[z > 0.2], None
    raise SystemExit(f"unknown patch kind {kind}")


def patch_frames(real, cams, dense, keep=3):
    """The frames that see most of a patch with nothing in front of it, and which of its points the first one sees."""
    Q = real[::max(1, len(real) // 3000)]
    counts = sorted(((int(project(c, Q)[3].sum()), f) for f, c in cams.items()), reverse=True)[:30]
    scored = []
    for n, f in counts:
        if n < 30:
            continue
        c = cams[f]
        u, v, z, ok = project(c, Q)
        zb = depth_map(c, dense)
        i = np.flatnonzero(ok)
        i = i[z[i] <= zb[np.minimum((v[i] // 8).astype(int), zb.shape[0] - 1), np.minimum((u[i] // 8).astype(int), zb.shape[1] - 1)] + 0.05]
        scored.append((len(i), f, i))
    scored.sort(key=lambda t: -t[0])
    return [f for n, f, _ in scored[:keep] if n >= 30], (Q[scored[0][2]] if scored else Q[:0])


def matched_frames(real, ids, views, keep=3):
    """The frames a stereo patch was matched in most, and the points the first of them holds."""
    step = max(1, len(ids) // 20000)
    Q, ids = real[::step], ids[::step]
    frames, _ = frames_of(views, ids, keep=keep, sample=len(ids))
    which, f = matches_of(views, ids)
    return frames, Q[np.unique(which[f == frames[0]])]


def candidates(patch, real, tris, reach=1.0):
    """Points of our surfaces within `reach` of the patch (only the parts matching patch['parts_re'], if given), 1 cm apart."""
    lo, hi = real.min(0) - reach, real.max(0) + reach
    rx = re.compile(patch.get("parts_re", "."))
    near_real = cKDTree(real[::max(1, len(real) // 20000)])
    clouds, labels, names = [], [], []
    for name, T in tris.items():
        if not rx.search(name):
            continue
        near = near_box(T, lo, hi)          # a part reaching far away is sampled only where it matters
        if not len(near):
            continue
        S = glbio.sample(near, 0.01)[0]
        S = S[np.all((S >= lo) & (S <= hi), axis=1)]
        S = S[np.isfinite(near_real.query(S, distance_upper_bound=reach, workers=1)[0])] if len(S) else S
        if len(S):
            labels.append(np.full(len(S), len(names), np.int32))
            clouds.append(S.astype(np.float32))
            names.append(name)
    if not clouds:
        return np.zeros((0, 3), np.float32), np.zeros(0, np.int32), []
    return np.concatenate(clouds), np.concatenate(labels), names


def visible(tris, jobs, out):
    """For each (samples, eyes): which samples of ours can be seen from the eyes (Blender's ray casts)."""
    data = dict(tris=np.concatenate(list(tris.values())).astype(np.float32))
    for k, (samples, eyes) in enumerate(jobs):
        data[f"samples_{k}"], data[f"eyes_{k}"] = samples, eyes
    job, res = out / "visible-job.npz", out / "visible.npz"
    res.unlink(missing_ok=True)
    np.savez(job, **data)
    run = subprocess.run([BLENDER, "-b", "--factory-startup", "--python-exit-code", "1", "--python", str(HERE / "visible_blender.py"),
                          "--", str(job), str(res)], capture_output=True, text=True)
    if run.returncode or not res.exists():
        raise SystemExit(f"visible_blender.py failed:\n{run.stdout[-3000:]}\n{run.stderr[-3000:]}")
    z = np.load(res)
    return [z[f"visible_{k}"] for k in range(len(jobs))]


def score_patch(real, samples, labels, names, tol):
    """Distance from each real point to the nearest of our visible surfaces; also a few (real, nearest of ours) pairs."""
    Q = real[::max(1, len(real) // 20000)]
    if not len(samples):
        return dict(points=int(len(real)), median_cm=None, p90_cm=None, within=0.0, nearest=None), None
    d, i = cKDTree(samples).query(Q, workers=1)
    nearest = names[int(np.bincount(labels[i]).argmax())]
    step = max(1, len(Q) // 60)
    return (dict(points=int(len(real)), median_cm=round(100 * float(np.median(d)), 1),
                 p90_cm=round(100 * float(np.percentile(d, 90)), 1), within=round(float(np.mean(d <= tol / 100)), 3),
                 nearest=nearest), (Q[::step], samples[i[::step]].astype(float)))


def patch_tile(patch, s, frame, seen, pairs, cams):
    """One frame with the real patch (blue) and, from a sample of its points, lines to the nearest surface of ours (orange)."""
    c = cams[frame]
    img = cv2.imread(str(c["image"]))
    u, v, _, ok = project(c, seen)
    if pairs is not None:
        ur, vr, _, okr = project(c, pairs[0])
        um, vm, _, okm = project(c, pairs[1])
        for k in np.flatnonzero(okr & okm):
            cv2.line(img, (int(ur[k]), int(vr[k])), (int(um[k]), int(vm[k])), OURS, 1, cv2.LINE_AA)
            cv2.circle(img, (int(um[k]), int(vm[k])), 4, OURS, -1)
    for k in np.flatnonzero(ok)[::max(1, int(ok.sum()) // 700)]:
        cv2.circle(img, (int(u[k]), int(v[k])), 2, REAL, -1)
    tile = cv2.resize(img, (960, 540), interpolation=cv2.INTER_AREA)
    dist = "nothing of ours near" if s["median_cm"] is None else f"{s['median_cm']:.0f} cm median, {s['within']:.0%} within tolerance"
    cv2.rectangle(tile, (0, 0), (960, 34), (0, 0, 0), -1)
    cv2.putText(tile, f"{patch['id']} f{frame}: {dist}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 1, cv2.LINE_AA)
    return tile


# ---------------------------------------------------------------- the part rows
def kind_of(row):
    if row is None:
        return None
    v = row["verdict"]
    if v == "not seen":
        return None
    if v.startswith("match"):
        return "within"
    if v.startswith("off"):
        return "off"
    if v.startswith("extra"):
        return "extra"
    return "nosurface"


def measured_text(row):
    v = row["verdict"]
    if v.startswith("match"):
        return f"{row['abs_cm_median']:.1f} cm"
    if v.startswith("off"):
        return f"off {row['off_by_cm']:.0f} cm"
    if v.startswith("extra"):
        m = re.search(r"sits (\d+) cm", v)
        return "nothing there" + (f" (a fit {m.group(1)} cm away)" if m else "")
    return v


def part_rows(fit, splat, tol):
    P = {r["part"]: r for r in fit["parts"]}
    S = {r["part"]: r for r in splat["parts"]}
    side = lambda k: {"within": "PASS", "off": "FAIL", "extra": "FAIL"}.get(k)
    rows = []
    for name in sorted(set(P) | set(S)):
        p, s = P.get(name), S.get(name)
        kp, ks = kind_of(p), kind_of(s)
        if kp is None and ks is None:
            continue
        lead = p if kp is not None else s
        cp, cs = side(kp), side(ks)
        used = [t for t, c in (("stereo", cp), ("splat", cs)) if c]
        evidence = " + ".join(used) or " + ".join(t for t, k in (("stereo", kp), ("splat", ks)) if k)
        if cp and cs and cp != cs:
            result, why = "UNPROVEN", "stereo and splat disagree"
        elif cp or cs:
            result, why = cp or cs, ""
        else:
            result, why = "UNPROVEN", "no surface to compare"
        share = lead.get("share_of_seen_within_3cm")
        if result == "PASS" and share is not None and share < 2 / 3:        # the hand-found surfaces' bar
            result, why = "UNPROVEN", f"median fits but only {share:.0%} of the seen surface is within {tol:.0f} cm"
        value = lead.get("off_by_cm", lead.get("abs_cm_median"))
        if lead["verdict"].startswith("extra"):
            m = re.search(r"sits (\d+) cm", lead["verdict"])
            value = float(m.group(1)) if m else 99.0
        measured = " / ".join(f"{tag} {measured_text(r)}" for tag, r, k in (("stereo", p, kp), ("splat", s, ks)) if k)
        if share is not None:
            measured += f"; {share:.0%} within {tol:.0f} cm ({'stereo' if lead is p else 'splat'})"
        rows.append(dict(part=name, result=result, why=why, value_cm=None if value is None else round(float(value), 1),
                         measured=measured, evidence=evidence, share_within=None if share is None else round(share, 3),
                         frames=lead.get("best_frames", []), n_frames=lead.get("frames_that_see_it", 0),
                         seen=round(lead["seen_frac"], 2), placed_by=lead.get("placed_by", ""), note=lead.get("note", "")))
    return rows


def board_row(name, m, row, tol):
    """A flat board measured on the frames: its offset (and size) overrides what depth alone says."""
    off = m["off_as_built_norm_cm"]
    size = m.get("size_cm")
    wrong_size = bool(size) and any(a is not None and abs(a - b) > tol for a, b in zip(size, m["model_size_cm"]))
    text = f"{m['what']} off {off:.0f} cm ({' '.join(f'{v:+.0f}' for v in m['off_as_built_cm'])})"
    if size:
        text += f"; real {size[0]} x {size[1] or '?'} cm, ours {m['model_size_cm'][0]} x {m['model_size_cm'][1]}"
    if row:
        text += f"; surface alone: {row['measured']}"
    if "plane_from" in m:
        evidence = f"frames: {'top edge' if m['what'] == 'top edge' else 'outline'} on a plane from the {m['plane_from']}"
        if "anchor_off_plane_cm" in m:
            evidence += ", placed by a corner seen from both sides"
    else:
        evidence = "frames: triangulated centre"
    return dict(part=name, result="PASS" if off <= tol and not wrong_size else "FAIL", why="", value_cm=off, measured=text,
                evidence=evidence, share_within=None, frames=m["frames"], n_frames=len(m["frames"]),
                seen=row["seen"] if row else None, placed_by=row["placed_by"] if row else "", note=m.get("note", ""))


def replacement_list(cfg, centres, fit):
    rep = json.loads((ROOT / cfg["moves"]).read_text())
    T = rep["transforms"]
    share = {r["part"]: r for r in rep["parts"]}
    stair = set(cfg.get("stair_parts", []))
    evidence = json.loads((ROOT / cfg["evidence"]).read_text())
    fit_rows = {r["part"]: r for r in fit["parts"]}
    out = []
    for name, centre in centres.items():
        label = placed_by(evidence, name)[0]
        if "drive cams" not in label:
            continue
        how = "stair" if name in stair else "drive"
        moved = T[how]["scale"] * np.array(T[how]["R"]) @ centre + np.array(T[how]["t"])
        sh = share.get(name, {})
        built = (sh.get("as built") or {}).get("on3")
        after = (sh.get(how) or {}).get("on3")
        if after is None or built is None:
            advice = "not checkable here: move with the frame"
        elif after >= max(0.3, built + 0.15):
            advice = "move with the frame"
        else:
            advice = "measure afresh"
        r = fit_rows.get(name)
        fit_off = ""
        if r and r.get("rigid_believed") and r.get("rigid"):
            fit_off = f"{r['rigid']['shift_norm_cm']:.0f} ({' '.join(f'{v:+.0f}' for v in r['rigid']['shift_cm'])})"
        out.append(dict(part=name, placed=label, camera_frame=how, frame_move_cm=round(100 * float(np.linalg.norm(moved - centre)), 1),
                        within3_as_built=built, within3_moved=after, own_fit_cm=fit_off, advice=advice))
    return sorted(out, key=lambda r: -r["frame_move_cm"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--glb", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reuse-fits", action="store_true")
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    glb = Path(a.glb).resolve()
    sha = hashlib.sha256(glb.read_bytes()).hexdigest()[:16]
    tol = float(cfg["tolerance_cm"])
    spaces = [(ROOT / ws, ROOT / world) for ws, world in cfg["workspaces"]]
    fits = {}
    for tag, points in (("points", cfg["points"]), ("splat", cfg["splat_points"])):
        target = out / f"fit-{tag}.json"
        if not (a.reuse_fits and target.exists() and json.loads(target.read_text()).get("glb_sha256") == sha):
            cmd = [sys.executable, str(HERE / "fit.py"), "--points", str(ROOT / points), "--glb", str(glb), f"--box={cfg['box']}",
                   "--notes", str(ROOT / cfg["notes"]), "--evidence", str(ROOT / cfg["evidence"]), "--out", str(out / f"fit-{tag}")]
            for ws, world in spaces:
                cmd += ["--workspace", str(ws), "--world", str(world)]
            if tag == "points":
                cmd += ["--views", str(ROOT / cfg["point_views"])]
            subprocess.run(cmd, check=True)
        fits[tag] = json.loads(target.read_text())
    cmd = [sys.executable, str(HERE / "flat_check.py"), "solve", "--points", str(ROOT / cfg["points"]), "--glb", str(glb),
           "--picks", str(ROOT / cfg["flat_picks"]), "--moves", str(ROOT / cfg["moves"]), "--out", str(out / "flat.json"),
           "--sheet", str(out / "flat-boards.png")]
    for ws, world in spaces:
        cmd += ["--workspace", str(ws), "--world", str(world)]
    subprocess.run(cmd, check=True)
    flat = json.loads((out / "flat.json").read_text())

    tris = glbio.load(str(glb))
    rows = part_rows(fits["points"], fits["splat"], tol)
    by_part = {r["part"]: r for r in rows}
    for name, m in flat.items():
        new = board_row(name, m, by_part.get(name), tol)
        if name in by_part:
            rows[rows.index(by_part[name])] = new
        else:
            rows.append(new)
    turning, shafts = turning_names(str(glb), ROOT / cfg["motion"], {r["part"] for r in rows})
    boards = re.compile(cfg["flat_boards_re"])
    for r in rows:
        if r["part"] in turning and r["result"] != "PASS":
            r["result"], r["why"] = "UNPROVEN", "was turning while it was filmed"
        elif r["result"] == "PASS" and boards.search(r["part"]) and r["part"] not in flat:
            r["result"], r["why"] = "UNPROVEN", "a flat board whose place in its own plane is not picked yet"

    d = read_ply(ROOT / cfg["points"])
    keep = d["confidence"] >= 0.3
    P = np.stack([d["x"], d["y"], d["z"]], 1).astype(float)[keep]
    N = np.stack([d["nx"], d["ny"], d["nz"]], 1).astype(float)[keep]
    keep_ids = np.flatnonzero(keep)
    views = load_views(ROOT / cfg["point_views"])
    cams = workspace_cameras(spaces)
    dense = P[::4]
    found, jobs = [], []
    for patch in cfg["patches"]:
        picked = [select(sel, P, N, cams) for sel in patch["select"]]
        real = np.concatenate([p for p, _ in picked])
        if len(real) < 50:
            raise SystemExit(f"patch {patch['id']}: only {len(real)} real points; its rule no longer finds the surface")
        if all(i is not None for _, i in picked):
            ids = keep_ids[np.concatenate([i for _, i in picked])]
            frames, seen = matched_frames(real, ids, views)
            eyes = frames_of(views, ids, keep=12)[0]
            source = f"{len(real):,} stereo points"
        else:
            frames, seen = patch_frames(real, cams, dense)
            eyes = patch_frames(real, cams, dense, keep=12)[0]
            source = f"{len(real):,} pixels of the splat's median depth"
        samples, labels, names = candidates(patch, real, tris)
        found.append((patch, real, frames, seen, source, samples, labels, names))
        jobs.append((samples, np.array([cams[f]["C"] for f in eyes], np.float32)))
    patches, tiles = [], []
    for (patch, real, frames, seen, source, samples, labels, names), vis in zip(found, visible(tris, jobs, out)):
        s, pairs = score_patch(real, samples[vis], labels[vis], names, tol)
        s.update(id=patch["id"], title=patch["title"], real=patch["real"], note=patch.get("note", ""), frames=frames, source=source)
        s["result"] = "PASS" if s["median_cm"] is not None and s["median_cm"] <= tol and s["within"] >= 2 / 3 else "FAIL"
        if patch.get("unproven"):                       # nothing independent confirms the real surface itself
            s["result"] = "UNPROVEN"
            s["note"] = " ".join(x for x in (patch["unproven"], s["note"]) if x)
        patches.append(s)
        if frames:
            tiles.append(patch_tile(patch, s, frames[0], seen, pairs, cams))
    if len(tiles) % 2:
        tiles.append(np.zeros((540, 960, 3), np.uint8))
    head = np.zeros((40, 1920, 3), np.uint8)
    cv2.putText(head, "blue: the real surface cut from the footage    orange: the nearest surface of our model to it", (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(out / "patches.png"),
                np.concatenate([head] + [np.concatenate(tiles[i:i + 2], 1) for i in range(0, len(tiles), 2)], 0))

    order = {"FAIL": 0, "UNPROVEN": 1, "PASS": 2}
    rows.sort(key=lambda r: (order[r["result"]], -(r["value_cm"] if r["value_cm"] is not None else 0)))
    patches.sort(key=lambda s: (order[s["result"]], -(s["median_cm"] if s["median_cm"] is not None else 999)))
    count = {k: sum(r["result"] == k for r in rows) for k in order}
    pfail = sum(s["result"] == "FAIL" for s in patches)
    verdict = "FAILS" if count["FAIL"] or pfail else "PASSES"
    summary = (f"GEOMETRY GATE {verdict}: of {len(rows)} parts the footage sees here, {count['FAIL']} FAIL, "
               f"{count['UNPROVEN']} unproven, {count['PASS']} pass; {pfail} of {len(patches)} hand-found surfaces fail.")

    release = sha == cfg.get("replacement_glb_sha")
    replacement = []
    if release:
        centres = {n: (T.reshape(-1, 3).min(0) + T.reshape(-1, 3).max(0)) / 2 for n, T in tris.items()}
        replacement = replacement_list(cfg, centres, fits["points"])
    res = dict(space=cfg["space"], glb=str(a.glb), glb_sha256=sha, tolerance_cm=tol, verdict=verdict, summary=summary,
               counts=count, hand_found_failing=pfail, turning_shafts=shafts, parts=rows, patches=patches, flat=flat,
               missing_in_ours=fits["points"]["missing_in_ours"], replacement_list=replacement)
    (out / "fit.json").write_text(json.dumps(res, indent=1) + "\n")

    esc = lambda s: str(s).replace("|", "\\|")
    shots = lambda fr, n=0: ", ".join(f"f{f}" for f in fr[:4]) + (f" (+{n - 4})" if n > 4 else "")
    L = [f"# Geometry gate: {cfg['space']}", "", f"**{summary}**", "", f"Model `{a.glb}` (sha256 {sha}). Tolerance {tol:.0f} cm.",
         "A part is judged only where the cameras saw it. **UNPROVEN is not a pass: it never counts as passing, for landing "
         "or for shipping, and a part has to PASS to be called 1:1.**",
         "Known limits: a fence turned 3° about its own middle read UNPROVEN, not FAIL, on two of its three parts, with or "
         "without the thin-face rule (control of 7 Dec). A face of ours under 3.5 cm wide is matched by place only, so one "
         "drawn against some other surface is accepted there.", ""]
    L += [f"- {x}" for x in cfg["header"]] + [""]
    L += ["## Hand-found surfaces and edges (cut from the footage, scored against this build; pictures: patches.png)", "",
          "| item | result | measured: the surface to our nearest visible one, median / p90 cm, share within | evidence | frames "
          "| what the footage shows |", "|---|---|---|---|---|---|"]
    for s in patches:
        m = "nothing of ours near" if s["median_cm"] is None else \
            f"{s['median_cm']:.1f} / {s['p90_cm']:.0f}, {s['within']:.0%}; nearest `{s['nearest']}`"
        L.append(f"| {esc(s['title'])} | **{s['result']}** | {m} | {s['source']} | {shots(s['frames'])} "
                 f"| {esc(s['real'])} {esc(s['note'])} |")
    L += ["", "## Every part the footage sees, worst first (boards: flat-boards.png)", "",
          "| part | result | measured | evidence | frames that see it | why / note |", "|---|---|---|---|---|---|"]
    for r in rows:
        old = "placed through the old drive cameras" if release and "drive cams" in r["placed_by"] else ""
        why = "; ".join(x for x in (r["why"], r["note"], old) if x)
        L.append(f"| `{r['part']}` | **{r['result']}** | {esc(r['measured'])} | {r['evidence']} "
                 f"| {shots(r['frames'], r['n_frames'])} | {esc(why)} |")
    L += ["", "## Missing in ours: 50 cm cells with the most real surface more than 10 cm from anything we have", "",
          "| stereo points | share of the cell | where (x east, y north, z up, m) | nearest of ours |", "|---|---|---|---|"]
    for m in res["missing_in_ours"][:40]:
        L.append(f"| {m['points']:,} | {m['share_of_cell']:.0%} | {m['centre']} | `{m['nearest_part']}` ({m['nearest_part_m']} m) |")
    L += ["", "## Re-placement list: every part placed off the release drive and stair cameras", ""]
    if not release:
        L.append("Measured on the release model only (see the release's fit.md).")
    else:
        counts = {k: sum(r["advice"] == k for r in replacement) for k in sorted({r["advice"] for r in replacement})}
        L += [f"{len(replacement)} parts: " + ", ".join(f"{v} {k}" for k, v in counts.items()) + ".",
              "Frame move = how far the recon world's cameras move the part's centre. 'Within 3 cm' = share of the part on stereo "
              "surface as built, and moved with the frame (nothing fitted per part). 'Own fit' = the believed rigid fit.", "",
              "| part | placed (frame) | frame move cm | within 3 cm: built -> moved | own fit cm (x y z) | advice |",
              "|---|---|---|---|---|---|"]
        pct = lambda v: "-" if v is None else f"{v:.0%}"
        for r in replacement:
            L.append(f"| `{r['part']}` | {r['placed']} ({r['camera_frame']}) | {r['frame_move_cm']:.0f} | "
                     f"{pct(r['within3_as_built'])} -> {pct(r['within3_moved'])} | {r['own_fit_cm']} | {r['advice']} |")
    (out / "fit.md").write_text("\n".join(L) + "\n")
    print(summary)
    for s in patches:
        print(f"  {s['result']} {s['id']}: median {s['median_cm']} cm, p90 {s['p90_cm']}, within {s['within']:.0%}, "
              f"{s['points']:,} points, nearest {s['nearest']}, frames {s['frames']}")


if __name__ == "__main__":
    main()

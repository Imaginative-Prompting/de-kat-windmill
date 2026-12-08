"""Fit report: every model part / obj node in a space against the dense reconstruction (world metres).

  local/venv/bin/python tools/recon/fit.py --points <space>/points.ply --glb <source glb> --workspace <ws> --world <world.json>
      [--workspace <ws2> --world <world2.json> ...] --box xmin,xmax,ymin,ymax,zmin,zmax --out <space>/fit
      [--notes notes.json] [--line "a line for the top of fit.md" ...]

The model is sampled every 2 cm. A camera can judge a sample only where it could actually see that face: in the picture,
the face turned towards it (< 72 deg off), and not behind the model itself (> 8 cm behind the nearest model surface there).
  supported    - such a camera has reconstructed surface within --tol-free of the sample's depth (the real thing is there);
  contradicted - three or more see THROUGH it (their depth lies more than --tol-free behind) and none supports it;
  not judged   - no view, no depth there, or hidden behind nearer real surfaces.
Distance, for supported samples: the nearest confident dense point whose surface faces the same way (< 53 deg, normals
fitted to the point positions) and lies within 30 cm, at most 10 cm to the side of our face, picks the surface; the
distance is the median, along OUR face's normal, to the patch of that surface around the foot of the perpendicular
(+ = ours stands proud of the real surface, - = ours is sunk behind it). Where --points has a "piece" column (0 = the
first --workspace, 1 = the second), each walk's points are also scored on the samples its own cameras saw (A cm, B cm),
and "A-B cm" is their difference on the samples both measured: the registration check, surface by surface.
Thin faces: the dense points' normals come from about 4 cm around, so a face of ours narrower than 3.5 cm (a board's
edge, a thin rail or rope: glb.widths) has no surface facing its way even when the real thing is exactly there. Its
samples are measured to the nearest confident dense point, whatever that faces (signed by which side of our face it is).
Rigid offset: trimmed point-to-plane ICP of the supported samples (same matching), reported with its residual; "planar"
means the matched surfaces only fix the offset along their normal.
A rigid offset is only believed when it turns the part at most 15 deg, moves it at most 60 cm and puts more than half of
it on a surface; a fit that needs more has latched onto something else, and no offset is claimed from it.
Verdict, in this order: 'not seen' | 'extra in ours' (mostly seen empty; if a surface that fits the part exists nearby,
its distance is given) | 'no surface to compare' | 'off by N cm' from the rigid offset when it is believed, not planar,
exceeds 3 cm and puts at least 15 % more of the part on a surface | 'match <=3 cm' (median absolute distance) |
'off by N cm' (that median; matching reaches 30 cm, so a part farther off than that reads low).
'missing in ours': 50 cm cells of confident dense points farther than 10 cm from every model surface.
With --evidence (what placed each part: picks/*-part-evidence.json) each row says whether it was placed through the drive
cameras. With --replace (replace_test.py's replace.json for the same model) it also gives the share of the part within
3 cm of surface as built and moved with the camera frame (drive, stair: nothing fitted per part).
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pycolmap
from scipy.ndimage import minimum_filter
from scipy.spatial import cKDTree

import glb as glbio
from plyio import read_ply

TOL_MATCH = 0.03
CELL_M = 0.5              # the 'missing in ours' cells
CELL = 0.125              # z-buffers at 1/8 of the picture
MARGIN = 1.5              # metres around the box still counted as possible occluders (cameras stand just outside it)
FRONT = 0.3               # cos of the largest angle between a face and the view of it
OWN_SLACK = 0.08          # how far behind the model's own nearest surface a sample may be and still count as visible
NEAR, LATERAL, FACING = 0.30, 0.10, 0.6
NARROW = 0.035            # faces of ours narrower than this are measured by place only (see "Thin faces" above)
# parts that move or turn with the cap: their misses are a pose/phase question first (the gate's MOVING PART cause)
# what moves but does not hang under a shaft in the model's rig (the rig's own list: glb.turning)
MOVING_RE = re.compile(r"^(part:(tail|winding-wheel|cap|brake|sail|stock|wind-shaft|crown|chisel|lift|fan)|sail-|cloth:|"
                       r"obj:stage-tail)")


def near_box(T, lo, hi, edge=0.4, attr=None):
    """The triangles, split until no edge exceeds `edge`, that touch the box: a part reaching far outside it (the ground,
    the water) is then sampled only where it matters. With attr (one value per triangle) each piece keeps its
    triangle's value and (triangles, values) is returned."""
    given = attr is not None
    attr = np.asarray(attr) if given else np.zeros(len(T))
    keep, kept = [np.zeros((0, 3, 3))], [attr[:0]]
    while len(T):
        inside = np.all((T.max(1) >= lo) & (T.min(1) <= hi), axis=1)
        T, attr = T[inside], attr[inside]
        big = np.linalg.norm(T - np.roll(T, 1, axis=1), axis=2).max(1) > edge
        keep.append(T[~big])
        kept.append(attr[~big])
        a, b, c = T[big, 0], T[big, 1], T[big, 2]
        ab, bc, ca = (a + b) / 2, (b + c) / 2, (c + a) / 2
        T = np.concatenate([np.stack(t, 1) for t in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))])
        attr = np.tile(attr[big], 4)
    return (np.concatenate(keep), np.concatenate(kept)) if given else np.concatenate(keep)


def believed(off):
    """A rigid offset to stand behind: a small turn, a short move, most of the part on a surface."""
    return bool(off and off["rot_deg"] <= 15 and off["shift_norm_cm"] <= 60 and off["matched_share"] > 0.5)


def placed_by(evidence, name):
    """(short label, evidence text) for a part from a picks/*-part-evidence.json. Its "reread" entries (sources read after
    the gate split had run) come first."""
    if not evidence:
        return "", ""
    listed = [(r["group"], r["evidence"]) for n, r in evidence.get("reread", {}).items() if n == name]
    listed += [(group, entries[name]) for group, entries in evidence["groups"].items() if name in entries]
    if listed:
        group, text = listed[0]
        if group == "walk1":
            return "drive cams", text
        if group == "mixed":
            return ("partly drive cams" if re.search(r"walk 1|drive", text) else "other"), text
        return "other", text
    for rule in evidence["rules"]:
        if re.search(rule["match"], name):
            return {"walk1": "drive cams", "mixed": "source unread"}.get(rule["group"], "other"), rule["evidence"]
    return "source unread", ""


def load_views(path):
    """point_views.py's npz as (offsets, frames), read once."""
    z = np.load(path)
    return z["offsets"], z["frames"]


def matches_of(views, ids):
    """(which of ids, which frame) for every frame each point was matched in (ids index the cloud the lists belong to)."""
    offsets, frames = views
    ids = np.asarray(ids)
    start, length = offsets[ids], offsets[ids + 1] - offsets[ids]
    take = np.repeat(start - np.concatenate([[0], np.cumsum(length)[:-1]]), length) + np.arange(int(length.sum()))
    return np.repeat(np.arange(len(ids)), length), frames[take]


def frames_of(views, ids, keep=6, sample=4000):
    """The frames in which the reconstruction matched these points: the ones that hold most of them first, and how many
    frames hold at least 2 % of them."""
    ids = np.asarray(ids)[::max(1, len(ids) // sample)]
    _, f = matches_of(views, ids)
    f, count = np.unique(f, return_counts=True)
    order = np.argsort(-count, kind="stable")
    return [int(x) for x in f[order][:keep]], int((count >= max(3, 0.02 * len(ids))).sum())


def cams_world(ws, world):
    W = json.loads(Path(world).read_text())
    s, R, t = W["scale"], np.array(W["R"]), np.array(W["t"])
    rec = pycolmap.Reconstruction(str(Path(ws) / "sparse"))
    out = []
    for im in sorted(rec.images.values(), key=lambda im: im.name):
        cam = rec.cameras[im.camera_id]
        fx, fy, cx, cy = cam.params[:4] if len(cam.params) >= 4 else (cam.params[0], cam.params[0], cam.params[1], cam.params[2])
        Rs = im.cam_from_world().rotation.matrix()
        C = s * R @ np.asarray(im.projection_center()) + t
        out.append(dict(name=im.name, R=Rs @ R.T, C=C, K=(fx, fy, cx, cy), w=cam.width, h=cam.height))
    return out


def project(cam, P, scale=CELL):
    X = (P - cam["C"]) @ cam["R"].T
    z = X[:, 2]
    fx, fy, cx, cy = cam["K"]
    W, H = int(cam["w"] * scale), int(cam["h"] * scale)
    front = z > 0.1
    with np.errstate(divide="ignore", invalid="ignore"):
        u = np.where(front, (fx * X[:, 0] / np.where(front, z, 1) + cx) * scale, -1)
        v = np.where(front, (fy * X[:, 1] / np.where(front, z, 1) + cy) * scale, -1)
    ok = front & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    return np.where(ok, u, 0).astype(np.int32), np.where(ok, v, 0).astype(np.int32), z, ok, W, H


def depth_map(cam, P):
    u, v, z, ok, W, H = project(cam, P)
    zb = np.full((H, W), np.inf, np.float32)
    np.minimum.at(zb, (v[ok], u[ok]), z[ok].astype(np.float32))
    return minimum_filter(zb, size=3)  # close 1-cell gaps between points


def visibility(cams, S, NS, dense, model, tol, part_of, nparts):
    """Per sample: supported (one row per workspace the cameras come from), number of cameras that see through it. And per
    camera and part, how many of the part's samples that camera could judge."""
    sup = np.zeros((max(c["walk"] for c in cams) + 1, len(S)), bool)
    through = np.zeros(len(S), np.int32)
    per_cam = np.zeros((len(cams), nparts), np.int32)
    for k, c in enumerate(cams):
        u, v, z, ok, _, _ = project(c, S)
        view = c["C"] - S
        ok &= np.einsum("ij,ij->i", view, NS) > FRONT * np.linalg.norm(view, axis=1)
        i = np.flatnonzero(ok)
        if not len(i):
            continue
        own = depth_map(c, model)
        i = i[z[i] <= own[v[i], u[i]] + OWN_SLACK]
        zr = depth_map(c, dense)[v[i], u[i]]
        has = np.isfinite(zr)
        i, zr = i[has], zr[has]
        sup[c["walk"], i] |= np.abs(zr - z[i]) <= tol
        through[i] += zr > z[i] + tol
        judged = (np.abs(zr - z[i]) <= tol) | (zr > z[i] + tol)
        per_cam[k] = np.bincount(part_of[i[judged]], minlength=nparts)
    return sup, through, per_cam


def position_normals(P, voxel=0.01, k=48):
    """Surface normals from the point positions: a plane through the ~4 cm neighbourhood in a 1 cm voxel average.
    (The normals the MVS stores are too noisy: 40 deg apart between two walks at the same spot; these are 19.)"""
    if len(P) < 4:
        return np.zeros((len(P), 3))
    _, inv = np.unique(np.floor(P / voxel).astype(np.int64), axis=0, return_inverse=True)
    inv = inv.ravel()
    count = np.bincount(inv)
    V = np.stack([np.bincount(inv, P[:, i]) / count for i in range(3)], 1)
    tree = cKDTree(V)
    N = np.empty_like(V)
    for a in range(0, len(V), 200000):
        _, j = tree.query(V[a:a + 200000], k=min(k, len(V)), workers=1)
        X = V[j] - V[j].mean(1, keepdims=True)
        N[a:a + 200000] = np.linalg.eigh(np.einsum("nki,nkj->nij", X, X))[1][:, :, 0]
    return N[inv]


class Surface:
    """Confident dense points with their position normals, and the matching of model samples to them."""

    def __init__(self, P, N):
        self.P, self.N = P, N
        self.tree = cKDTree(P) if len(P) else None

    def match(self, S, NS, k=16, near=NEAR, lateral=LATERAL):
        """For each sample: index of the nearest compatible dense point or -1, and the signed distance to the surface
        there along OUR face's normal."""
        j = np.full(len(S), -1)
        sd = np.full(len(S), np.nan)
        if self.tree is None or not len(S):
            return j, sd
        d, idx = self.tree.query(S, k=k, distance_upper_bound=near, workers=1)
        hit = np.isfinite(d)
        safe = np.where(hit, idx, 0)
        vec = S[:, None, :] - self.P[safe]
        along = np.einsum("nkc,nc->nk", vec, NS)
        side = np.sqrt(np.maximum((vec ** 2).sum(-1) - along ** 2, 0))
        good = hit & (np.abs(np.einsum("nkc,nc->nk", self.N[safe], NS)) >= FACING) & (side <= lateral)
        first = np.argmax(good, axis=1)
        rows = np.flatnonzero(good.any(1))
        j[rows] = safe[rows, first[rows]]
        sd[rows] = along[rows, first[rows]]
        # The nearest point of a noisy surface is the one whose noise leans our way, so it reads short. Measure to the
        # surface patch instead: the points around the foot of the perpendicular, chosen by place, not by closeness to us.
        foot = S[rows] - sd[rows, None] * NS[rows]
        d2, i2 = self.tree.query(foot, k=24, distance_upper_bound=0.04, workers=1)
        hit2 = np.isfinite(d2)
        safe2 = np.where(hit2, i2, 0)
        patch = hit2 & (np.abs(np.einsum("nkc,nc->nk", self.N[safe2], NS[rows])) >= FACING)
        h = np.einsum("nkc,nc->nk", S[rows, None, :] - self.P[safe2], NS[rows])
        enough = patch.sum(1) >= 4
        if enough.any():
            sd[rows[enough]] = np.nanmedian(np.where(patch[enough], h[enough], np.nan), axis=1)
        return j, sd


def _rodrigues(k, th):
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def on_surface(j, sd):
    """Share of the samples that lie on a reconstructed surface (matched within 2 cm)."""
    return float(np.mean((j >= 0) & (np.abs(np.nan_to_num(sd, nan=1.0)) <= 0.02)))


def icp_offset(S, NS, surf, iters=15, near=NEAR, lateral=LATERAL):
    R, t = np.eye(3), np.zeros(3)
    c0 = S.mean(0)
    before = on_surface(*surf.match(S, NS))
    for _ in range(iters):
        X = (S - c0) @ R.T + c0 + t
        j, sd = surf.match(X, NS @ R.T, near=near, lateral=lateral)
        m = j >= 0
        if m.sum() < 30:
            return None
        X, n, d = X[m], (NS @ R.T)[m], sd[m]
        k = np.abs(d) <= np.percentile(np.abs(d), 80)
        X, n, d = X[k], n[k], d[k]
        # linearised point-to-plane about the part's centre, along OUR face normals (a flat part then has no sideways
        # drift): each sample wants to move by -d along its normal
        Y = X - c0 - t
        A = np.hstack([np.cross(Y, n), n])
        b = -d
        x, *_ = np.linalg.lstsq(A, b, rcond=1e-3)
        w, dt = x[:3], x[3:]
        th = np.linalg.norm(w)
        dR = np.eye(3) if th < 1e-12 else _rodrigues(w / th, th)
        R, t = dR @ R, t + dt
    moved, turned = (S - c0) @ R.T + c0 + t, NS @ R.T
    j, sd = surf.match(moved, turned, near=near, lateral=lateral)
    m = j >= 0
    if m.sum() < 30:
        return None
    n = turned[m]                      # our exact face normals: which directions of the offset the match can fix
    ev = np.linalg.eigvalsh(n.T @ n / len(n))
    ang = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
    return dict(shift_cm=(t * 100).round(1).tolist(), shift_norm_cm=float(np.linalg.norm(t) * 100), rot_deg=float(ang),
                residual_cm_median=float(np.median(np.abs(sd[m])) * 100), matched_share=float(m.mean()),
                planar=bool(ev[0] < 0.05 * ev[2]), on_surface_before=before, on_surface_after=on_surface(*surf.match(moved, turned)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--points", required=True)
    ap.add_argument("--glb", required=True)
    ap.add_argument("--workspace", action="append", required=True)
    ap.add_argument("--world", action="append", required=True)
    ap.add_argument("--box", required=True)
    ap.add_argument("--min-conf", type=float, default=0.3)
    ap.add_argument("--tol-free", type=float, default=0.15)
    ap.add_argument("--spacing", type=float, default=0.02)
    ap.add_argument("--notes", help="JSON {regex on part name: note}")
    ap.add_argument("--evidence", help="part-evidence JSON: what placed each part")
    ap.add_argument("--replace", help="replace.json from replace_test.py on the same model")
    ap.add_argument("--views", help="point_views.py's npz for --points: each part's frames then come from the reconstruction")
    ap.add_argument("--line", action="append", default=[])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    box = np.array([float(x) for x in a.box.split(",")]).reshape(3, 2)
    inb = lambda P, pad=0.0: np.all((P >= box[:, 0] - pad) & (P <= box[:, 1] + pad), axis=1)
    notes = json.loads(Path(a.notes).read_text()) if a.notes else {}
    evidence = json.loads(Path(a.evidence).read_text()) if a.evidence else None
    moved = {}
    if a.replace:
        for r in json.loads(Path(a.replace).read_text())["parts"]:
            moved[r["part"]] = {k: r[k]["on3"] for k in ("as built", "drive", "stair")}
    d = read_ply(a.points)
    P = np.stack([d["x"], d["y"], d["z"]], 1).astype(float)
    conf = d["confidence"] if "confidence" in d else np.ones(len(P))
    piece = d["piece"] if "piece" in d else np.zeros(len(P), "u1")
    wide = (conf >= a.min_conf) & inb(P, MARGIN)   # everything that can occlude
    good = (conf >= a.min_conf) & inb(P, 0.3)      # what a part can be matched to
    PG, which = P[good], piece[good]
    good_ids = np.flatnonzero(good)
    views = load_views(a.views) if a.views else None
    NG = np.zeros_like(PG)
    for k in np.unique(which):                      # each walk's normals from its own points: no mixing of two layers
        NG[which == k] = position_normals(PG[which == k])
    surf = Surface(PG, NG)
    per_piece = {n: Surface(PG[which == k], NG[which == k]) for k, n in ((0, "A"), (1, "B"))} if "piece" in d else {}
    cams = [dict(c, walk=k) for k, (ws, w) in enumerate(zip(a.workspace, a.world)) for c in cams_world(ws, w)]

    tris = glbio.load(a.glb)
    shafts = glbio.turning(a.glb)
    names, samples, normals, thins, around = [], [], [], [], []
    for name, T in sorted(tris.items()):
        near, width = near_box(T, box[:, 0] - MARGIN, box[:, 1] + MARGIN, attr=glbio.widths(T))
        if not len(near):
            continue
        S, NS, _, width = glbio.sample(near, a.spacing, attr=width)
        around.append(S[inb(S, MARGIN)].astype(np.float32))
        m = inb(S)
        if m.any():
            names.append(name)
            samples.append(S[m])
            normals.append(NS[m])
            thins.append(width[m] < NARROW)
    model = np.concatenate(around)
    S, NS, THIN = np.concatenate(samples), np.concatenate(normals), np.concatenate(thins)
    ends = np.cumsum([len(x) for x in samples])
    print(f"{len(names)} parts, {len(S):,} samples; {good.sum():,} dense points; {len(cams)} cameras", flush=True)
    part_of = np.repeat(np.arange(len(names)), [len(x) for x in samples])
    by_walk, through, per_cam = visibility(cams, S, NS, P[wide], model, a.tol_free, part_of, len(names))
    sup = by_walk.any(0)
    frame_of = [int(re.search(r"(\d+)", c["name"]).group(1)) for c in cams]

    parts = []
    for k, name in enumerate(names):
        r = slice(ends[k] - len(samples[k]), ends[k])
        s, n, su = S[r], NS[r], sup[r]
        con = ~su & (through[r] >= 3)
        nseen = int(su.sum() + con.sum())
        j, sd = surf.match(s[su], n[su])
        thin = THIN[r][su]
        if thin.any() and surf.tree is not None:                  # a thin face of ours: by place only
            d1, i1 = surf.tree.query(s[su][thin], distance_upper_bound=NEAR, workers=1)
            hit = np.isfinite(d1)
            side = np.einsum("ij,ij->i", s[su][thin] - surf.P[np.where(hit, i1, 0)], n[su][thin])
            j[thin] = np.where(hit, i1, -1)
            sd[thin] = np.where(hit, np.where(side < 0, -d1, d1), np.nan)
        m = j >= 0
        row = dict(part=name, samples=len(s), seen=nseen, seen_frac=nseen / len(s), supported=int(su.sum()),
                   contradicted=int(con.sum()), matched=int(m.sum()), thin=int(thin.sum()),
                   moving=name in shafts or bool(MOVING_RE.search(name)),
                   note="; ".join(v for rx, v in notes.items() if re.search(rx, name)))
        if m.any():
            row.update(signed_cm_median=float(np.median(sd[m]) * 100), abs_cm_median=float(np.median(np.abs(sd[m])) * 100),
                       abs_cm_p90=float(np.percentile(np.abs(sd[m]), 90) * 100))
        if nseen:  # of everything the cameras judged on this part, how much lies on real surface
            row["share_of_seen_within_3cm"] = float((np.abs(sd[m]) <= TOL_MATCH).sum() / nseen)
        walks = {}
        for w, (tag, ps) in enumerate(per_piece.items()):    # each walk's points, on the samples ITS cameras saw
            if w >= len(by_walk):
                break
            own = by_walk[w][r]
            jj, sdd = ps.match(s[own], n[own])
            full = np.full(len(s), np.nan)
            full[np.flatnonzero(own)[jj >= 0]] = sdd[jj >= 0]
            walks[tag] = full
            if (jj >= 0).sum() >= 30:
                row[f"signed_cm_median_{tag}"] = float(np.median(sdd[jj >= 0]) * 100)
                row[f"matched_{tag}"] = int((jj >= 0).sum())
        if len(walks) == 2:                                   # the same samples, measured by both walks
            diff = walks["A"] - walks["B"]
            diff = diff[np.isfinite(diff)]
            if len(diff) >= 100:
                row["walks_apart_cm_median"] = float(np.median(diff) * 100)
                row["walks_common_samples"] = int(len(diff))
        empty = nseen >= max(30, 0.05 * len(s)) and con.sum() > 0.5 * nseen
        if empty:  # seen through: look further for a surface the whole seen part would fit
            sel = su | con
            off = icp_offset(s[sel], n[sel], surf, iters=30, near=0.6, lateral=0.3)
        else:
            off = icp_offset(s[su], n[su], surf) if su.sum() >= 30 else None
        row["rigid"] = off
        if nseen < max(30, 0.05 * len(s)):
            verdict = "not seen"
        elif empty:
            fits = believed(off) and off["residual_cm_median"] <= TOL_MATCH * 100
            verdict = "extra in ours" + (f" (empty there; a surface that fits sits {off['shift_norm_cm']:.0f} cm away)" if fits
                                         else "")
        elif m.sum() < max(30, 0.2 * nseen):
            verdict = "no surface to compare"
        elif (believed(off) and not off["planar"] and off["shift_norm_cm"] > TOL_MATCH * 100
              and off["on_surface_after"] - off["on_surface_before"] >= 0.15):
            # a part moved sideways keeps the faces that slide along themselves at 0 cm: the rigid fit tells
            verdict = f"off by {off['shift_norm_cm']:.0f} cm"
            row["off_by_cm"] = off["shift_norm_cm"]
        elif row["abs_cm_median"] <= TOL_MATCH * 100:
            verdict = "match <=3 cm"
        else:
            verdict = f"off by {row['abs_cm_median']:.0f} cm"
            row["off_by_cm"] = row["abs_cm_median"]
        row["verdict"] = verdict
        sees = per_cam[:, k]
        best = [i for i in np.argsort(-sees, kind="stable") if sees[i] >= 30]
        row["frames_that_see_it"] = len(best)
        row["best_frames"] = [frame_of[i] for i in best[:6]]
        if views and not verdict.startswith("extra") and m.sum() >= 30:
            row["best_frames"], row["frames_that_see_it"] = frames_of(views, good_ids[j[m]])
        row["rigid_believed"] = believed(off)
        row["placed_by"], row["evidence"] = placed_by(evidence, name)
        mv = moved.get(name)
        if mv and all(v is not None for v in mv.values()):
            row["within_3cm"] = mv
        parts.append(row)

    # missing in ours: confident dense points more than 10 cm from every model surface, counted in 50 cm cells (connected
    # clusters merged the whole floor into one blob, which says nothing about where to look)
    sure = (conf >= 0.5) & inb(P)
    F = P[sure]
    dm, _ = cKDTree(model).query(F, distance_upper_bound=0.10, workers=1)
    far = ~np.isfinite(dm)
    cell = np.floor((F - box[:, 0]) / CELL_M).astype(np.int64)
    key = (cell[:, 0] * 10_000 + cell[:, 1]) * 10_000 + cell[:, 2]
    allk, total = np.unique(key, return_counts=True)
    missing = []
    if far.any():
        F, key = F[far], key[far]
        order = np.argsort(key, kind="stable")
        uk, start, count_far = np.unique(key[order], return_index=True, return_counts=True)
        trees = [(nm, cKDTree(x)) for nm, x in zip(names, samples)]
        for k, s, c in zip(uk, start, count_far):
            if c < 1000:
                continue
            q = F[order[s:s + c]]
            mid = np.median(q, 0)
            dist, nearest = min((float(tr.query(mid)[0]), nm) for nm, tr in trees)
            missing.append(dict(points=int(c), share_of_cell=float(c / total[np.searchsorted(allk, k)]),
                                centre=mid.round(2).tolist(), nearest_part=nearest, nearest_part_m=round(dist, 2)))
        missing.sort(key=lambda m: -m["points"])

    def badness(p):
        v = p["verdict"]
        if v.startswith("extra"):
            return (3, p["contradicted"])
        if v.startswith("off"):
            return (2, p["off_by_cm"])
        if v.startswith("match"):
            return (1, p["abs_cm_median"])
        return (0, p["seen"])

    parts.sort(key=badness, reverse=True)
    count = {v: sum(p["verdict"].startswith(v) for p in parts) for v in ("match", "off", "extra", "no surface", "not seen")}
    out = Path(a.out)
    sha = hashlib.sha256(Path(a.glb).read_bytes()).hexdigest()[:16]
    res = dict(points=a.points, glb=a.glb, glb_sha256=sha, box=box.tolist(), dense_points_matched=int(good.sum()),
               cameras=len(cams), workspaces=list(zip(a.workspace, a.world)),
               rules=dict(match_cm=3, free_space_m=a.tol_free, min_confidence=a.min_conf, face_angle_cos=FRONT,
                          own_slack_m=OWN_SLACK, near_m=NEAR, lateral_m=LATERAL, normal_cos=FACING),
               lines=a.line, counts=count, parts=parts, missing_in_ours=missing)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(res, indent=1) + "\n")

    f1 = lambda v: "" if v is None else f"{v:+.1f}"
    lines = ["# Fit: model vs dense reconstruction", "",
             f"Model `{a.glb}` (sha256 {sha}). {len(cams)} keyframe cameras, {good.sum():,} dense points "
             f"(confidence >= {a.min_conf}), box {box.tolist()}.", ""]
    lines += [f"- {x}" for x in a.line] + ([""] if a.line else [])
    lines += [f"{count['match']} match, {count['off']} off, {count['extra']} extra, {count['no surface']} with no surface to "
              f"compare, {count['not seen']} not seen. Distances: + = ours stands proud of the real surface. A rigid shift is "
              "shown only when believed (turn <= 15 deg, move <= 60 cm, over half the part on a surface).", ""]
    seen_parts = [p for p in parts if p["verdict"] != "not seen"]
    if a.evidence:
        drive = [p for p in seen_parts if "drive cams" in p["placed_by"]]
        best = lambda p: max(("drive", "stair"), key=lambda k: p["within_3cm"][k])
        follows = [p for p in drive if "within_3cm" in p and p["within_3cm"][best(p)] >= max(0.3, p["within_3cm"]["as built"] + 0.15)]
        lines += ["## Placed through the drive cameras (to re-place in the recon world)", "",
                  f"{len(drive)} seen parts were placed wholly or partly through the release drive/stair cameras. "
                  f"{len(follows)} of them sit on real surface once moved with the camera frame (nothing fitted per part):", ""]
        lines += [f"- {p['part']}: {p['within_3cm']['as built']:.0%} within 3 cm as built, {p['within_3cm'][best(p)]:.0%} moved "
                  f"with the {best(p)} cameras" for p in sorted(follows, key=lambda p: -p["within_3cm"][best(p)])]
        rest = [p["part"] for p in drive if p not in follows]
        lines += ["", "The others need their own measurement there: " + (", ".join(sorted(rest)) or "none") + ".", ""]
    lines += ["## Every part, worst first", "",
              "| part | verdict | placed from | seen | signed cm | median abs cm | p90 cm | A cm | B cm | A-B cm (n) "
              "| rigid shift cm (x y z) | rot deg | within 3 cm: built / drive / stair | note |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for p in parts:
        r = p["rigid"]
        shift, turn = "", ""
        if r and p["rigid_believed"]:
            shift = f"{r['shift_norm_cm']:.1f} ({' '.join(f'{v:+.0f}' for v in r['shift_cm'])}), res {r['residual_cm_median']:.1f}" \
                    + (", planar" if r["planar"] else "")
            turn = f"{r['rot_deg']:.1f}"
        elif r:
            shift = "none believed"
        mv = p.get("within_3cm")
        three = "" if not mv else f"{mv['as built']:.0%} / {mv['drive']:.0%} / {mv['stair']:.0%}"
        note = p["note"] + (" moving part" if p["moving"] else "")
        lines.append(f"| {p['part']} | {p['verdict']} | {p['placed_by']} | {p['seen_frac']:.0%} | "
                     f"{f1(p.get('signed_cm_median'))} | "
                     f"{'' if 'abs_cm_median' not in p else round(p['abs_cm_median'], 1)} | "
                     f"{'' if 'abs_cm_p90' not in p else round(p['abs_cm_p90'])} | {f1(p.get('signed_cm_median_A'))} | "
                     f"{f1(p.get('signed_cm_median_B'))} | "
                     f"{'' if 'walks_apart_cm_median' not in p else f1(p['walks_apart_cm_median']) + ' (' + str(p['walks_common_samples']) + ')'} | "
                     f"{shift} | {turn} | {three} | {note.strip()} |")
    lines += ["", f"## Missing in ours: {CELL_M * 100:.0f} cm cells with the most surface > 10 cm from every model surface", "",
              "| points | share of the cell's points | where (m) | nearest part (m) |", "|---|---|---|---|"]
    for m in missing[:60]:
        lines.append(f"| {m['points']} | {m['share_of_cell']:.0%} | {m['centre']} | {m['nearest_part']} ({m['nearest_part_m']}) |")
    out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print(f"{len(parts)} parts: {count}; {len(missing)} cells with missing surface")


if __name__ == "__main__":
    main()

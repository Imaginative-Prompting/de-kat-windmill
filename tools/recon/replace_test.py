"""Does the model fit the reconstruction better where it is, or moved as the candidate moved the release cameras?

  replace_test.py --points v4/points.ply --glb <model.glb> --workspace A --workspace B --world A.json --world B.json
      --release-cameras release.json --candidate-cameras v4.json --evidence picks/2052-part-evidence.json --box=... --out dir

A part built by looking through the release cameras sits in their frame, so in the candidate frame it belongs at
T(part), T being the similarity that takes the release camera positions to the candidate's (one for the drive stretch,
one for the stair stretch; nothing is fitted per part). Each part is scored three ways (as built, T drive, T stair):
the share of its seen surface samples that lie within 3 cm of reconstructed surface facing the same way. A part placed
from other evidence should be best as built: that is the control.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np

import glb as glbio
from fit import (FRONT, OWN_SLACK, Surface, cams_world, depth_map, near_box, position_normals, project)
from plyio import read_ply

ON = 0.03


def similarity(X, Y):
    """s, R, t with Y = s R X + t (Umeyama)."""
    mx, my = X.mean(0), Y.mean(0)
    A, B = X - mx, Y - my
    U, D, Vt = np.linalg.svd(B.T @ A / len(X))
    S = np.eye(3)
    if np.linalg.det(U @ Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    s = np.trace(np.diag(D) @ S) / (A ** 2).sum() * len(X)
    return s, R, my - s * R @ mx


def camera_transforms(release, candidate, spans):
    load = lambda p: {r["frame"]: r for r in json.loads(Path(p).read_text())["frames"] if r.get("reliable")}
    R_, C_ = load(release), load(candidate)
    out = {}
    for name, (lo, hi) in spans.items():
        fr = [f for f in C_ if lo <= f <= hi and f in R_]
        X, Y = np.array([R_[f]["pos"] for f in fr]), np.array([C_[f]["pos"] for f in fr])
        s, R, t = similarity(X, Y)
        res = float(np.median(np.linalg.norm(s * X @ R.T + t - Y, axis=1)))
        out[name] = dict(s=s, R=R, t=t, residual_cm=100 * res, frames=len(fr))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("points", "glb", "release-cameras", "candidate-cameras", "evidence", "box", "out"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--workspace", action="append", required=True)
    ap.add_argument("--world", action="append", required=True)
    ap.add_argument("--spacing", type=float, default=0.02)
    ap.add_argument("--tol-free", type=float, default=0.15)
    ap.add_argument("--walk", type=int, help="only this walk's points and cameras (0 = first --workspace). With 1 (the drive "
                    "piece, which moved as a whole) 'as built' is the candidate and 'drive' is the release reconstruction")
    a = ap.parse_args()
    box = np.array([float(x) for x in a.box.split(",")]).reshape(3, 2)
    T = camera_transforms(a.release_cameras, a.candidate_cameras, dict(drive=(998, 2041), stair=(610, 929)))
    placements = ["as built", "drive", "stair"]
    move = {"as built": lambda P: P, "drive": lambda P: T["drive"]["s"] * P @ T["drive"]["R"].T + T["drive"]["t"],
            "stair": lambda P: T["stair"]["s"] * P @ T["stair"]["R"].T + T["stair"]["t"]}
    turn = {"as built": lambda N: N, "drive": lambda N: N @ T["drive"]["R"].T, "stair": lambda N: N @ T["stair"]["R"].T}

    d = read_ply(a.points)
    P = np.stack([d["x"], d["y"], d["z"]], 1).astype(float)
    conf, piece = d["confidence"], d["piece"]
    if a.walk is not None:
        keep = piece == a.walk
        P, conf, piece = P[keep], conf[keep], piece[keep]
    inb = lambda Q, pad: np.all((Q >= box[:, 0] - pad) & (Q <= box[:, 1] + pad), axis=1)
    wide, good = (conf >= 0.3) & inb(P, 1.5), (conf >= 0.3) & inb(P, 1.0)
    PG, which = P[good], piece[good]
    NG = np.zeros_like(PG)
    for k in np.unique(which):
        NG[which == k] = position_normals(PG[which == k])
    surf = Surface(PG, NG)
    cams = [dict(c, walk=k) for k, (ws, w) in enumerate(zip(a.workspace, a.world)) for c in cams_world(ws, w)
            if a.walk is None or k == a.walk]

    tris = glbio.load(a.glb)
    names, S, N, around = [], [], [], []
    for name, tri in sorted(tris.items()):
        near = near_box(tri, box[:, 0] - 1.5, box[:, 1] + 1.5)
        if not len(near):
            continue
        s, n, _ = glbio.sample(near, a.spacing)
        around.append(s[inb(s, 1.5)])
        m = inb(s, 0.0)
        if m.sum() >= 50:
            names.append(name)
            S.append(s[m])
            N.append(n[m])
    ends = np.cumsum([len(x) for x in S])
    S, N, around = np.concatenate(S), np.concatenate(N), np.concatenate(around)
    print(f"{len(names)} parts, {len(S):,} samples, {len(cams)} cameras; transforms: " + ", ".join(
        f"{k} x{v['s']:.4f} residual {v['residual_cm']:.1f} cm over {v['frames']} frames" for k, v in T.items()), flush=True)

    placed = {p: (move[p](S), turn[p](N), move[p](around).astype(np.float32)) for p in placements}
    sup = {p: np.zeros(len(S), bool) for p in placements}
    through = {p: np.zeros(len(S), np.int32) for p in placements}
    dense = P[wide]
    for c in cams:
        zr_full = depth_map(c, dense)
        for p in placements:
            Sp, Np, model = placed[p]
            u, v, z, ok, _, _ = project(c, Sp)
            view = c["C"] - Sp
            ok &= np.einsum("ij,ij->i", view, Np) > FRONT * np.linalg.norm(view, axis=1)
            i = np.flatnonzero(ok)
            if not len(i):
                continue
            own = depth_map(c, model)
            i = i[z[i] <= own[v[i], u[i]] + OWN_SLACK]
            zr = zr_full[v[i], u[i]]
            has = np.isfinite(zr)
            i, zr = i[has], zr[has]
            sup[p][i] |= np.abs(zr - z[i]) <= a.tol_free
            through[p][i] += zr > z[i] + a.tol_free

    rows = []
    scored = {}
    for p in placements:
        Sp, Np, _ = placed[p]
        idx = np.flatnonzero(sup[p])
        on = np.zeros(len(S), bool)
        j, sd = surf.match(Sp[idx], Np[idx])
        on[idx] = (j >= 0) & (np.abs(sd) <= ON)
        judged = sup[p] | (through[p] >= 3)
        scored[p] = (judged, on)
    evidence = json.loads(Path(a.evidence).read_text())
    for k, name in enumerate(names):
        r = slice(ends[k - 1] if k else 0, ends[k])
        group = next((g for g, parts in evidence["groups"].items() if name in parts), None)
        if group is None:
            group = next(rule["group"] for rule in evidence["rules"] if re.search(rule["match"], name))
        row = dict(part=name, group=group)
        for p in placements:
            judged, on = scored[p]
            nj = int(judged[r].sum())
            row[p] = dict(judged=nj, on3=round(float(on[r].sum() / nj), 3) if nj >= 100 else None)
        rows.append(row)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for g in ("independent", "walk1", "mixed"):
        part_rows = [r for r in rows if r["group"] == g and all(r[p]["on3"] is not None for p in placements)]
        tot = {p: sum(r[p]["on3"] * r[p]["judged"] for r in part_rows) / max(sum(r[p]["judged"] for r in part_rows), 1)
               for p in placements}
        best = {p: sum(1 for r in part_rows if max(placements, key=lambda q: r[q]["on3"]) == p) for p in placements}
        summary[g] = dict(parts=len(part_rows), on3_share={p: round(100 * v, 1) for p, v in tot.items()}, best_for_parts=best)
    (out / "replace.json").write_text(json.dumps(dict(
        transforms={k: dict(scale=v["s"], R=v["R"].tolist(), t=v["t"].tolist(), residual_cm=v["residual_cm"],
                            frames=v["frames"]) for k, v in T.items()}, summary=summary, parts=rows), indent=1) + "\n")
    md = ["# Model parts as built against moved with the camera frame", "",
          "Share of each part's seen surface within 3 cm of reconstructed surface (v4 frame). drive/stair = the part moved by "
          "the similarity that takes the release cameras of that stretch to v4's (nothing fitted per part).", "",
          "| group | parts | as built % | moved (drive) % | moved (stair) % | parts best as built / drive / stair |",
          "|---|---|---|---|---|---|"]
    for g, v in summary.items():
        b = v["best_for_parts"]
        md.append(f"| {g} | {v['parts']} | {v['on3_share']['as built']} | {v['on3_share']['drive']} | {v['on3_share']['stair']} | "
                  f"{b['as built']} / {b['drive']} / {b['stair']} |")
    md += ["", "| part | group | seen samples | as built | drive | stair |", "|---|---|---|---|---|---|"]
    fmt = lambda v: "-" if v is None else f"{100 * v:.0f}%"
    for r in sorted(rows, key=lambda r: -max(r[p]["judged"] for p in placements)):
        if max(r[p]["judged"] for p in placements) >= 100:
            md.append(f"| {r['part']} | {r['group']} | {r['as built']['judged']} | {fmt(r['as built']['on3'])} | "
                      f"{fmt(r['drive']['on3'])} | {fmt(r['stair']['on3'])} |")
    (out / "replace.md").write_text("\n".join(md) + "\n")
    print("\n".join(md[:12]))


if __name__ == "__main__":
    main()

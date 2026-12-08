#!/usr/bin/env python3
"""Release model coverage report generator across all four converged floor inventories.

Reads:
  - spec/inventory/{ground-floor,drive-floor,stage,exterior}.json (active items only)
  - tools/audit/model-coverage-map.json (canonical inventory-id -> model node & placement-key mapping)
  - app/public/models/mill-grey.glb (actual GLB named nodes, world Y-up bounding boxes, sha256)
  - blender/props/{displays,props,outside}.py (staged-in-source prop nodes not yet baked into GLB)
  - review/placement/report.json (camera-measured placement offsets & tolerances)
  - spec/placement/known-<release>-gd.json & known-<release>-se.json (baseline classification:
      model-error -> misplaced; re-solve / state -> not a model placement error)
  - review/audit/ground-floor-plan.json (track-measured offsets for dedicated ground-floor nodes)
  - Optional previous release coverage JSON & GLB (auto-discovered for rN -> r{N-1}) to track
    per-item status/offset deltas, GLB node displacement (glTF Y-up -> world plan x/-z, height y),
    and flag "moved, number worse: candidate" items for same-camera / same-label verification.
  - Same-measure previous-pack report from engine's `app/tools/placement/check.ts --pack <prev_glb>`
    (auto-discovered at review/placement/r{N-1}-same-measure/report.json or generated via --run-pack-check)
    plus tools/audit/same-measure-verdicts.json for audited verdicts (improved / label-fix / kept-trade / regressed).

Writes:
  - review/audit/coverage-<release>.md
  - review/audit/coverage-<release>.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import struct
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GLB_PATH = ROOT / "app/public/models/mill-grey.glb"
PLACEMENT_REPORT = ROOT / "review/placement/report.json"
GF_PLAN = ROOT / "review/audit/ground-floor-plan.json"
MAP_PATH = ROOT / "tools/audit/model-coverage-map.json"
VERDICTS_PATH = ROOT / "tools/audit/same-measure-verdicts.json"

FLOORS = [
    ("ground-floor", "Ground floor"),
    ("drive-floor", "Drive floor"),
    ("stage", "Stage"),
    ("exterior", "Exterior"),
]

DEDICATED_PLAN_TOL_CM = 15.0
NODE_MOVED_TOL_CM = 1.0
OFFSET_CHANGE_TOL_CM = 2.0
PACK_REGRESSION_MIN_DELTA_CM = 5.0


def _mat_mul(A: list[float], B: list[float]) -> list[float]:
    out = [0.0] * 16
    for c in range(4):
        for r in range(4):
            out[c * 4 + r] = (
                A[0 * 4 + r] * B[c * 4 + 0]
                + A[1 * 4 + r] * B[c * 4 + 1]
                + A[2 * 4 + r] * B[c * 4 + 2]
                + A[3 * 4 + r] * B[c * 4 + 3]
            )
    return out


def _mat_trs(t: list[float], q: list[float], s: list[float]) -> list[float]:
    x, y, z, w = q
    sx, sy, sz = s
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return [
        (1.0 - 2.0 * (yy + zz)) * sx, (2.0 * (xy + wz)) * sx, (2.0 * (xz - wy)) * sx, 0.0,
        (2.0 * (xy - wz)) * sy, (1.0 - 2.0 * (xx + zz)) * sy, (2.0 * (yz + wx)) * sy, 0.0,
        (2.0 * (xz + wy)) * sz, (2.0 * (yz - wx)) * sz, (1.0 - 2.0 * (xx + yy)) * sz, 0.0,
        t[0], t[1], t[2], 1.0,
    ]


def _xform_pt(M: list[float], p: tuple[float, float, float]) -> tuple[float, float, float]:
    x, y, z = p
    return (
        M[0] * x + M[4] * y + M[8] * z + M[12],
        M[1] * x + M[5] * y + M[9] * z + M[13],
        M[2] * x + M[6] * y + M[10] * z + M[14],
    )


def _compass_dir(d_east: float, d_north: float) -> tuple[str, int]:
    """Clockwise compass bearing from world North (+N = -gltf.z, +E = +gltf.x)."""
    deg = math.degrees(math.atan2(d_east, d_north)) % 360.0
    names = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")
    return names[int((deg + 22.5) // 45.0) % 8], int(round(deg)) % 360


def load_glb_info(path: Path) -> tuple[set[str], dict[str, tuple[list[float], list[float]]], str, str]:
    """Load GLB named nodes and glTF Y-up world-space bounding boxes ([min_xyz, max_xyz])."""
    raw = path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    mtime = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    clen, _ = struct.unpack("<I4s", raw[12:20])
    gltf = json.loads(raw[20 : 20 + clen])
    nodes = gltf.get("nodes", [])
    meshes = gltf.get("meshes", [])
    accessors = gltf.get("accessors", [])

    n = len(nodes)
    parents = [-1] * n
    for i, nd in enumerate(nodes):
        for ch in nd.get("children", []):
            parents[ch] = i

    def local_mat(nd: dict) -> list[float]:
        if "matrix" in nd:
            return nd["matrix"]
        return _mat_trs(
            nd.get("translation", [0.0, 0.0, 0.0]),
            nd.get("rotation", [0.0, 0.0, 0.0, 1.0]),
            nd.get("scale", [1.0, 1.0, 1.0]),
        )

    world: list[list[float] | None] = [None] * n

    def get_world(i: int) -> list[float]:
        if world[i] is not None:
            return world[i]  # type: ignore[return-value]
        M = local_mat(nodes[i])
        if parents[i] != -1:
            M = _mat_mul(get_world(parents[i]), M)
        world[i] = M
        return M

    def mesh_local_bbox(mi: int) -> tuple[list[float], list[float]] | None:
        bmin = [1e30, 1e30, 1e30]
        bmax = [-1e30, -1e30, -1e30]
        for prim in meshes[mi].get("primitives", []):
            pi = prim.get("attributes", {}).get("POSITION")
            if pi is None:
                continue
            acc = accessors[pi]
            if "min" in acc and "max" in acc:
                for k in range(3):
                    bmin[k] = min(bmin[k], acc["min"][k])
                    bmax[k] = max(bmax[k], acc["max"][k])
        return (bmin, bmax) if bmin[0] < 1e29 else None

    subtree_bb: list[tuple[list[float], list[float]] | None] = [None] * n
    visited = [False] * n

    def get_bb(i: int) -> tuple[list[float], list[float]] | None:
        if visited[i]:
            return subtree_bb[i]
        visited[i] = True
        bmin = [1e30, 1e30, 1e30]
        bmax = [-1e30, -1e30, -1e30]
        nd = nodes[i]
        if "mesh" in nd:
            lbb = mesh_local_bbox(nd["mesh"])
            if lbb:
                M = get_world(i)
                for cx in (lbb[0][0], lbb[1][0]):
                    for cy in (lbb[0][1], lbb[1][1]):
                        for cz in (lbb[0][2], lbb[1][2]):
                            wx, wy, wz = _xform_pt(M, (cx, cy, cz))
                            bmin[0] = min(bmin[0], wx)
                            bmax[0] = max(bmax[0], wx)
                            bmin[1] = min(bmin[1], wy)
                            bmax[1] = max(bmax[1], wy)
                            bmin[2] = min(bmin[2], wz)
                            bmax[2] = max(bmax[2], wz)
        for ch in nd.get("children", []):
            cbb = get_bb(ch)
            if cbb:
                for k in range(3):
                    bmin[k] = min(bmin[k], cbb[0][k])
                    bmax[k] = max(bmax[k], cbb[1][k])
        res = (bmin, bmax) if bmin[0] < 1e29 else None
        subtree_bb[i] = res
        return res

    names: set[str] = set()
    bboxes: dict[str, tuple[list[float], list[float]]] = {}
    for i, nd in enumerate(nodes):
        name = nd.get("name")
        if name:
            names.add(name)
            bb = get_bb(i)
            if bb:
                bboxes[name] = bb
    return names, bboxes, sha, mtime


def bbox_shift_world(
    bb_prev: tuple[list[float], list[float]] | None,
    bb_curr: tuple[list[float], list[float]] | None,
) -> dict | None:
    """Compute world-space shift (cm) from glTF Y-up bboxes: plan = (x, -z), height = y."""
    if not bb_prev or not bb_curr:
        return None
    c1 = [(bb_prev[0][k] + bb_prev[1][k]) * 0.5 for k in range(3)]
    c2 = [(bb_curr[0][k] + bb_curr[1][k]) * 0.5 for k in range(3)]
    # glTF Y-up -> world Z-up: East = +x, North = -z, Height = +y
    d_east = (c2[0] - c1[0]) * 100.0
    d_north = -(c2[2] - c1[2]) * 100.0
    d_height = (c2[1] - c1[1]) * 100.0
    d_plan = math.hypot(d_east, d_north)
    d_3d = math.sqrt(d_east * d_east + d_north * d_north + d_height * d_height)
    d_max = max(max(abs(bb_curr[0][k] - bb_prev[0][k]), abs(bb_curr[1][k] - bb_prev[1][k])) for k in range(3)) * 100.0
    card, deg = _compass_dir(d_east, d_north) if d_plan >= 0.5 else ("", 0)
    return {
        "d_3d_cm": round(d_3d, 1),
        "d_plan_cm": round(d_plan, 1),
        "d_east_cm": round(d_east, 1),
        "d_north_cm": round(d_north, 1),
        "d_height_cm": round(d_height, 1),
        "plan_dir": card,
        "plan_deg": deg if card else None,
        "d_max_cm": round(d_max, 1),
    }


def format_shift(shift: dict | None) -> str:
    if not shift or shift["d_3d_cm"] < NODE_MOVED_TOL_CM:
        return "unmoved"
    parts: list[str] = []
    if shift["d_plan_cm"] >= 1.0:
        parts.append(f"{shift['d_plan_cm']} cm {shift['plan_dir']}".strip())
    if abs(shift["d_height_cm"]) >= 1.0:
        parts.append(f"{shift['d_height_cm']:+.1f} cm Z")
    if not parts:
        return f"moved {shift['d_3d_cm']} cm"
    return "moved " + ", ".join(parts)


def _node_shift_for_item(
    in_glb: list[str],
    meas: dict | None,
    prev_bboxes: dict[str, tuple[list[float], list[float]]] | None,
    curr_bboxes: dict[str, tuple[list[float], list[float]]],
) -> tuple[dict | None, str | None]:
    if not prev_bboxes:
        return None, None
    if meas and meas.get("measured_key"):
        mk = meas["measured_key"]
        candidates = [mk]
        if not mk.startswith(("obj:", "part:")):
            candidates.extend([f"obj:{mk}", f"part:{mk}"])
        if mk.startswith("extra:"):
            candidates.append(mk[len("extra:") :])
        for c in candidates:
            if c in prev_bboxes and c in curr_bboxes:
                return bbox_shift_world(prev_bboxes[c], curr_bboxes[c]), c
    best_shift: dict | None = None
    best_node: str | None = None
    for n in in_glb:
        if n in prev_bboxes and n in curr_bboxes:
            sh = bbox_shift_world(prev_bboxes[n], curr_bboxes[n])
            if sh and (best_shift is None or sh["d_3d_cm"] > best_shift["d_3d_cm"]):
                best_shift = sh
                best_node = n
    return best_shift, best_node


def load_staged_prop_nodes(glb_nodes: set[str]) -> set[str]:
    staged: set[str] = set()
    for rel in ("blender/props/displays.py", "blender/props/props.py", "blender/props/outside.py"):
        p = ROOT / rel
        if not p.exists():
            continue
        txt = p.read_text()
        for m in re.finditer(r'_finalize_obj\(\s*["\']([a-zA-Z0-9_-]+)["\']', txt):
            name = "obj:" + m.group(1)
            if name not in glb_nodes:
                staged.add(name)
        for m in re.finditer(r'_create_group_parent\(\s*["\']([a-zA-Z0-9_-]+)["\']', txt):
            name = "part:" + m.group(1)
            if name not in glb_nodes:
                staged.add(name)
    return staged


def load_known_baselines(
    release: str,
) -> tuple[dict[tuple[str, str], dict], dict[str, dict], dict[str, int], list[str]]:
    paths = [
        ROOT / f"spec/placement/known-{release}-gd.json",
        ROOT / f"spec/placement/known-{release}-se.json",
    ]
    by_pair: dict[tuple[str, str], dict] = {}
    by_cam_controls: dict[str, dict] = {}
    class_counts: dict[str, int] = {}
    loaded_names: list[str] = []
    for p in paths:
        if not p.exists():
            continue
        loaded_names.append(p.name)
        data = json.loads(p.read_text())
        for rec in data.get("known", []):
            cam = rec.get("camera")
            obj = rec.get("object")
            if not cam or not obj:
                continue
            cls = rec.get("class") or "model-error"
            kind = rec.get("kind") or "offset"
            class_counts[cls] = class_counts.get(cls, 0) + 1
            entry = {
                "baseline": p.name,
                "class": cls,
                "kind": kind,
                "value": rec.get("value"),
                "owner": rec.get("owner"),
                "release": rec.get("release"),
                "note": rec.get("note", ""),
            }
            if obj == "(controls)":
                by_cam_controls[cam] = entry
                continue
            by_pair[(cam, obj)] = entry
            base_obj = re.sub(r"\s+piece\s+\d+$", "", obj)
            if base_obj != obj:
                prev = by_pair.get((cam, base_obj))
                if not prev or (entry["value"] or 0) >= (prev["value"] or 0):
                    by_pair[(cam, base_obj)] = entry
            if kind == "extra":
                by_pair[(cam, f"extra:{obj}")] = entry
    return by_pair, by_cam_controls, class_counts, loaded_names


def load_placement_by_key(
    path: Path,
    known_by_pair: dict[tuple[str, str], dict],
    known_by_cam_controls: dict[str, dict],
) -> tuple[dict[str, list[dict]], dict]:
    if not path.exists():
        return {}, {}
    rp = json.loads(path.read_text())
    by_key: dict[str, list[dict]] = {}
    for cam in rp.get("cameras", []):
        cname = cam.get("camera")
        tol = cam.get("toleranceCm")
        for o in cam.get("objects", []):
            oid = o.get("id")
            if not oid:
                continue
            kb = known_by_pair.get((cname, oid))
            if not kb and o.get("verdict") == "camera flagged":
                kb = known_by_cam_controls.get(cname)
            by_key.setdefault(oid, []).append(
                {
                    "camera": cname,
                    "verdict": o.get("verdict"),
                    "offset_cm": o.get("offsetCm"),
                    "toward": o.get("toward"),
                    "tolerance_cm": tol,
                    "known_class": kb["class"] if kb else None,
                    "known_baseline": kb["baseline"] if kb else None,
                    "known_kind": kb["kind"] if kb else None,
                    "known_note": kb["note"] if kb else "",
                }
            )
    return by_key, rp


def load_same_measure_report(path: Path | None) -> tuple[dict[tuple[str, str], dict], dict]:
    """Load engine's placement check --pack report scoring the previous GLB with current cameras & labels."""
    if not path or not path.exists():
        return {}, {}
    rp = json.loads(path.read_text())
    out: dict[tuple[str, str], dict] = {}
    for cam in rp.get("cameras", []):
        cname = cam.get("camera")
        for o in cam.get("objects", []):
            oid = o.get("id")
            if cname and oid and o.get("offsetCm") is not None:
                out[(cname, oid)] = {
                    "offset_cm": float(o["offsetCm"]),
                    "verdict": o.get("verdict"),
                    "moved": o.get("moved") or {},
                }
    return out, rp


def run_engine_pack_check(prev_glb: Path, out_dir: Path) -> Path:
    """Invoke engine's placement check --pack <prev_glb> to score previous pack on current cameras & labels."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "nice",
        "-n",
        "10",
        "node",
        "app/tools/placement/check.ts",
        "app/public/models/mill-grey.glb",
        "--labels",
        "spec/placement",
        "--sheets",
        "review/placement",
        "--out",
        str(out_dir),
        "--pack",
        str(prev_glb),
    ]
    subprocess.run(cmd, cwd=ROOT, check=False)
    report_path = out_dir / "report.json"
    if not report_path.exists():
        raise RuntimeError(f"Engine --pack check did not produce {report_path}")
    return report_path


def load_same_measure_verdicts(release: str) -> dict[str, dict]:
    if not VERDICTS_PATH.exists():
        return {}
    data = json.loads(VERDICTS_PATH.read_text())
    return data.get(release, {})


def load_gf_plan_by_id(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    plan = json.loads(path.read_text())
    return {it["id"]: it for it in plan.get("items", []) if it.get("id")}


def git_head_short() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def discover_prev_files(
    release: str,
    prev_json_arg: str | None,
    prev_glb_arg: str | None,
    same_measure_arg: str | None,
) -> tuple[Path | None, Path | None, Path | None, str | None]:
    prev_json: Path | None = Path(prev_json_arg).resolve() if prev_json_arg else None
    prev_glb: Path | None = Path(prev_glb_arg).resolve() if prev_glb_arg else None
    same_meas: Path | None = Path(same_measure_arg).resolve() if same_measure_arg else None
    prev_rel: str | None = None

    if release.startswith("r") and release[1:].isdigit():
        n = int(release[1:])
        if n > 1:
            prev_rel = f"r{n - 1}"
            if prev_json is None:
                for base in (ROOT, ROOT.parent.parent):
                    cand = base / f"review/audit/coverage-{prev_rel}.json"
                    if cand.exists():
                        prev_json = cand
                        break
            if same_meas is None:
                cand_sm = ROOT / f"review/placement/{prev_rel}-same-measure/report.json"
                if cand_sm.exists():
                    same_meas = cand_sm

    if prev_json is not None and prev_glb is None:
        pj = json.loads(prev_json.read_text())
        want_sha = pj.get("glb_sha256")
        search_roots = [prev_json.parents[2], ROOT.parent.parent, ROOT]
        if prev_rel:
            search_roots.append(ROOT.parent / f"{prev_rel}-int")
            search_roots.append(ROOT.parent.parent / "lanes" / f"{prev_rel}-int")
        for base in search_roots:
            cand = base / "app/public/models/mill-grey.glb"
            if cand.exists():
                sha = hashlib.sha256(cand.read_bytes()).hexdigest()
                if not want_sha or sha == want_sha:
                    prev_glb = cand
                    break
    return prev_json, prev_glb, same_meas, prev_rel


def pick_measurement(
    item_id: str,
    in_glb: list[str],
    placement_keys: list[str],
    placement_by_key: dict[str, list[dict]],
    gf_plan_by_id: dict[str, dict],
    dedicated_plan_node: bool,
) -> dict | None:
    obs: list[dict] = []
    for k in placement_keys:
        for rec in placement_by_key.get(k, []):
            if rec.get("verdict") in ("ok", "FAIL", "extra", "state differs", "camera flagged"):
                obs.append({**rec, "key": k, "source": "placement/report.json"})
    if obs:
        model_fails = [
            o
            for o in obs
            if o["verdict"] in ("FAIL", "extra") and o.get("known_class") not in ("re-solve", "state")
        ]
        non_model_fails = [
            o
            for o in obs
            if (o["verdict"] in ("FAIL", "extra") and o.get("known_class") in ("re-solve", "state"))
            or o["verdict"] in ("state differs", "camera flagged")
        ]
        ok_obs = [o for o in obs if o["verdict"] == "ok"]

        if model_fails:
            offset_fails = [o for o in model_fails if o["verdict"] == "FAIL"]
            if offset_fails:
                worst = max(offset_fails, key=lambda x: x["offset_cm"] if x["offset_cm"] is not None else -1)
                ktag = f", {worst['known_baseline']} model-error" if worst.get("known_baseline") else ""
                return {
                    "status": "misplaced",
                    "offset_cm": worst["offset_cm"],
                    "direction": worst["toward"] or "",
                    "tolerance_cm": worst["tolerance_cm"],
                    "camera": worst["camera"],
                    "measured_key": worst["key"],
                    "source": f"placement ({worst['camera']}, {worst['key']}{ktag})",
                    "baseline_class": worst.get("known_class") or "unclassified-fail",
                    "all_count": len(obs),
                    "fail_count": len(model_fails),
                    "all_obs": [
                        {"camera": o["camera"], "key": o["key"], "offset_cm": o["offset_cm"], "verdict": o["verdict"]}
                        for o in obs
                    ],
                    "extra_note": "",
                }
            ex = model_fails[0]
            ktag = f", {ex['known_baseline']} model-error" if ex.get("known_baseline") else ""
            return {
                "status": "misplaced",
                "offset_cm": None,
                "direction": "extra (model leak)",
                "tolerance_cm": None,
                "camera": ex["camera"],
                "measured_key": ex["key"],
                "source": f"placement ({ex['camera']}, {ex['key']}{ktag})",
                "baseline_class": ex.get("known_class") or "extra-model-error",
                "all_count": len(obs),
                "fail_count": len(model_fails),
                "all_obs": [
                    {"camera": o["camera"], "key": o["key"], "offset_cm": o["offset_cm"], "verdict": o["verdict"]}
                    for o in obs
                ],
                "extra_note": "extra model leak in camera view",
            }
        if ok_obs:
            worst_ok = max(ok_obs, key=lambda x: x["offset_cm"] if x["offset_cm"] is not None else -1)
            ex_note = ""
            if non_model_fails:
                cls_list = sorted(
                    {f"{x.get('known_class') or x['verdict']} in {x['camera']}" for x in non_model_fails}
                )
                ex_note = f"passes head-on; non-model-error: {', '.join(cls_list)}"
            return {
                "status": "present",
                "offset_cm": worst_ok["offset_cm"],
                "direction": worst_ok["toward"] or "",
                "tolerance_cm": worst_ok["tolerance_cm"],
                "camera": worst_ok["camera"],
                "measured_key": worst_ok["key"],
                "source": f"placement ({worst_ok['camera']}, {worst_ok['key']})",
                "baseline_class": "ok",
                "all_count": len(obs),
                "fail_count": 0,
                "all_obs": [
                    {"camera": o["camera"], "key": o["key"], "offset_cm": o["offset_cm"], "verdict": o["verdict"]}
                    for o in obs
                ],
                "extra_note": ex_note,
            }
        worst_nm = max(non_model_fails, key=lambda x: x["offset_cm"] if x["offset_cm"] is not None else -1)
        cls_name = worst_nm.get("known_class") or worst_nm["verdict"]
        btag = f", {worst_nm['known_baseline']} {cls_name}" if worst_nm.get("known_baseline") else f", {cls_name}"
        return {
            "status": "present",
            "offset_cm": worst_nm["offset_cm"],
            "direction": worst_nm["toward"] or "",
            "tolerance_cm": worst_nm["tolerance_cm"],
            "camera": worst_nm["camera"],
            "measured_key": worst_nm["key"],
            "source": f"placement ({worst_nm['camera']}, {worst_nm['key']}{btag})",
            "baseline_class": cls_name,
            "all_count": len(obs),
            "fail_count": 0,
            "all_obs": [
                {"camera": o["camera"], "key": o["key"], "offset_cm": o["offset_cm"], "verdict": o["verdict"]}
                for o in obs
            ],
            "extra_note": f"{cls_name} (not a model placement error)",
        }

    if dedicated_plan_node and item_id in gf_plan_by_id:
        p = gf_plan_by_id[item_id]
        off = p.get("offset_cm")
        if off is not None and p.get("model_node") in in_glb:
            st = "present" if off <= DEDICATED_PLAN_TOL_CM else "misplaced"
            return {
                "status": st,
                "offset_cm": round(float(off), 1),
                "direction": p.get("direction") or "",
                "tolerance_cm": DEDICATED_PLAN_TOL_CM,
                "camera": "ground-floor-plan",
                "measured_key": p.get("model_node"),
                "source": f"ground-floor-plan ({p.get('status', 'measured')})",
                "baseline_class": "plan-offset" if st == "misplaced" else "plan-ok",
                "all_count": 1,
                "fail_count": 0 if st == "present" else 1,
                "all_obs": [],
                "extra_note": "",
            }
    return None


def compare_with_prev(
    row: dict,
    prev_row: dict | None,
    prev_bboxes: dict[str, tuple[list[float], list[float]]] | None,
    curr_bboxes: dict[str, tuple[list[float], list[float]]],
    same_measure_prev_by_cam_obj: dict[tuple[str, str], dict] | None = None,
    recorded_verdict: dict | None = None,
    floor_datum_dz_cm: float = 0.0,
) -> dict | None:
    if prev_row is None:
        return None
    p_st = prev_row["status_glb"]
    c_st = row["status_glb"]
    p_meas = prev_row.get("measurement")
    c_meas = row.get("measurement")
    p_off = p_meas.get("offset_cm") if p_meas else None
    c_off = c_meas.get("offset_cm") if c_meas else None
    p_measured_ok = bool(prev_row.get("measured")) if "measured" in prev_row else (
        p_meas is not None and p_meas.get("baseline_class") in ("ok", "plan-ok")
    )

    shift, shift_node = _node_shift_for_item(row["nodes_in_glb"], c_meas, prev_bboxes, curr_bboxes)
    # Check whether the node moved independently of the floor's vertical re-stack shift
    # (an object fixed to either world/shell Z=0 or its floor datum Z=floor_datum_dz_cm did not move independently)
    restacked_only = False
    if shift is not None:
        d_plan = shift["d_plan_cm"]
        d_z = shift["d_height_cm"]
        unmoved_world = shift["d_3d_cm"] < NODE_MOVED_TOL_CM
        unmoved_on_floor = (
            abs(floor_datum_dz_cm) >= NODE_MOVED_TOL_CM
            and d_plan < NODE_MOVED_TOL_CM
            and abs(d_z - floor_datum_dz_cm) < NODE_MOVED_TOL_CM
        )
        restacked_only = unmoved_on_floor and not unmoved_world
        moved = not (unmoved_world or unmoved_on_floor)
    else:
        moved = False

    # Scan ALL per-camera same-measure observations from engine's --pack report
    pack_pairs: list[dict] = []
    if same_measure_prev_by_cam_obj and c_meas:
        obs_list = c_meas.get("all_obs") or (
            [
                {
                    "camera": c_meas.get("camera"),
                    "key": c_meas.get("measured_key"),
                    "offset_cm": c_off,
                    "verdict": "FAIL" if c_st == "misplaced" else "ok",
                }
            ]
            if c_meas.get("camera") and c_meas.get("measured_key")
            else []
        )
        for o in obs_list:
            if o.get("offset_cm") is None:
                continue
            sm_rec = same_measure_prev_by_cam_obj.get((o["camera"], o["key"]))
            if sm_rec is not None:
                delta = round(float(o["offset_cm"]) - float(sm_rec["offset_cm"]), 1)
                pack_pairs.append(
                    {
                        "camera": o["camera"],
                        "key": o["key"],
                        "prev_same_measure_cm": sm_rec["offset_cm"],
                        "curr_cm": float(o["offset_cm"]),
                        "delta_cm": delta,
                        "moved_info": sm_rec.get("moved") or {},
                    }
                )

    worst_pack_reg = max(pack_pairs, key=lambda x: x["delta_cm"]) if pack_pairs else None
    best_pack_imp = min(pack_pairs, key=lambda x: x["delta_cm"]) if pack_pairs else None

    category = "unchanged"
    candidate = False
    same_measure_status: str | None = None
    same_measure_by: str | None = None
    same_measure_note: str = ""

    if p_st == "misplaced" and c_st == "present":
        category = "win"
    elif p_st == "missing" and c_st in ("present", "misplaced"):
        category = "added"
    elif p_st in ("present", "misplaced") and c_st == "missing":
        category = "removed"
    elif p_st == "present" and c_st == "misplaced":
        if p_meas is None or not p_measured_ok:
            category = "newly_measured"
        elif not moved:
            # Previously reported "present (measured ok)" and did NOT move relative to its floor/shell:
            # exposed as a false previous-release pass by pick-sheet / stricter measurement!
            category = "false_prev_pass"
        elif p_off is not None and c_off is not None and c_off <= p_off:
            category = "moved_better"
        else:
            category = "moved_worse_candidate"
            candidate = True
    elif p_st == "misplaced" and c_st == "misplaced":
        if moved and p_off is not None and c_off is not None:
            if c_off > p_off + OFFSET_CHANGE_TOL_CM:
                category = "still_misplaced_moved_worse_candidate"
                candidate = True
            elif c_off < p_off - OFFSET_CHANGE_TOL_CM:
                category = "still_misplaced_moved_better"
            else:
                category = "still_misplaced_same"
        else:
            category = "still_misplaced_same"

    # Evaluate same-measure verdicts (recorded audit verdicts + automatic --pack per-camera checks)
    if recorded_verdict:
        same_measure_status = recorded_verdict.get("verdict")
        same_measure_by = recorded_verdict.get("by")
        same_measure_note = recorded_verdict.get("note", "")
    elif worst_pack_reg and worst_pack_reg["delta_cm"] >= PACK_REGRESSION_MIN_DELTA_CM:
        mv_info = worst_pack_reg.get("moved_info") or {}
        if mv_info.get("rigid") is True and (mv_info.get("cm") or 0) >= NODE_MOVED_TOL_CM:
            same_measure_status = "regressed"
            same_measure_by = "--pack"
            same_measure_note = (
                f"{worst_pack_reg['camera']}: {worst_pack_reg['prev_same_measure_cm']} -> "
                f"{worst_pack_reg['curr_cm']} cm (+{worst_pack_reg['delta_cm']} cm, rigid move {mv_info.get('cm')} cm)"
            )
    elif candidate and worst_pack_reg and worst_pack_reg["delta_cm"] <= OFFSET_CHANGE_TOL_CM:
        same_measure_status = "improved"
        same_measure_by = "--pack"
        same_measure_note = (
            f"{worst_pack_reg['camera']}: {worst_pack_reg['prev_same_measure_cm']} -> "
            f"{worst_pack_reg['curr_cm']} cm ({worst_pack_reg['delta_cm']:+.1f} cm)"
        )

    if p_off is not None:
        p_txt = f"{p_st} ({p_off} cm)"
    elif p_st == "present":
        p_txt = "present (unmeasured)"
    else:
        p_txt = p_st

    if restacked_only and shift is not None:
        move_txt = f"re-stacked {shift['d_height_cm']:+.1f} cm Z (unmoved on floor)"
    elif shift is not None:
        move_txt = format_shift(shift)
    else:
        move_txt = ""

    if same_measure_status == "regressed":
        tag_txt = f"**CONFIRMED REGRESSION ({same_measure_by})**"
    elif same_measure_status == "kept-trade":
        tag_txt = f"kept trade ({same_measure_by})"
    elif same_measure_status == "label-fix":
        tag_txt = f"label fix ({same_measure_by})"
    elif candidate and same_measure_status == "improved":
        tag_txt = f"moved, number worse: candidate → **CLEARED (same-measure IMPROVED, {same_measure_by})**"
    elif candidate and same_measure_status == "pending":
        tag_txt = f"**moved, number worse: candidate** (scoring: {same_measure_by})"
    elif candidate:
        tag_txt = "**moved, number worse: candidate**"
    else:
        label_map = {
            "win": "**WIN**",
            "newly_measured": "newly measured",
            "false_prev_pass": "**false prev pass (pick-sheet)**",
            "stricter_measure": "stricter measure",
            "moved_better": "moved & better",
            "still_misplaced_moved_better": "moved & better",
            "added": "added",
            "removed": "**REMOVED**",
        }
        tag_txt = label_map.get(category, "")

    parts = [p_txt]
    if move_txt and (category != "unchanged" or moved or restacked_only or same_measure_status):
        parts.append(move_txt)
    if tag_txt:
        parts.append(tag_txt)
    cell_text = " · ".join(parts)

    return {
        "prev_status": p_st,
        "prev_offset_cm": p_off,
        "curr_status": c_st,
        "curr_offset_cm": c_off,
        "shift": shift,
        "node_shift_cm": shift["d_3d_cm"] if shift else None,
        "shift_node": shift_node,
        "moved": moved,
        "restacked_only": restacked_only,
        "category": category,
        "candidate": candidate,
        "pack_same_measure_pairs": pack_pairs,
        "worst_pack_delta": worst_pack_reg,
        "best_pack_delta": best_pack_imp,
        "same_measure_verdict": same_measure_status,
        "same_measure_by": same_measure_by,
        "same_measure_note": same_measure_note,
        "cell": cell_text,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate model coverage report across all 4 converged floors.")
    parser.add_argument("--release", default="r10", help="Release tag (e.g. r9, r10). Default: r10.")
    parser.add_argument("--prev-json", default=None, help="Previous release coverage JSON for delta comparison.")
    parser.add_argument("--prev-glb", default=None, help="Previous release mill-grey.glb for GLB node-shift comparison.")
    parser.add_argument(
        "--prev-same-measure-report",
        default=None,
        help="Placement report scoring the previous GLB with the current release's cameras and labels (from check.ts --pack).",
    )
    parser.add_argument(
        "--run-pack-check",
        action="store_true",
        help="Invoke engine's app/tools/placement/check.ts --pack <prev_glb> automatically before generating coverage.",
    )
    args = parser.parse_args()
    release = args.release.lower()
    rel_title = f"Release {release[1:]}" if release.startswith("r") and release[1:].isdigit() else release

    out_md = ROOT / f"review/audit/coverage-{release}.md"
    out_json = ROOT / f"review/audit/coverage-{release}.json"

    glb_nodes, curr_bboxes, glb_sha, glb_mtime = load_glb_info(GLB_PATH)
    staged_nodes = load_staged_prop_nodes(glb_nodes)
    known_by_pair, known_by_cam_controls, known_class_counts, baseline_files = load_known_baselines(release)
    placement_by_key, placement_meta = load_placement_by_key(
        PLACEMENT_REPORT, known_by_pair, known_by_cam_controls
    )
    gf_plan_by_id = load_gf_plan_by_id(GF_PLAN)
    cmap = json.loads(MAP_PATH.read_text()).get("overrides", {})
    head_sha = git_head_short()

    prev_json_path, prev_glb_path, same_measure_path, prev_rel_tag = discover_prev_files(
        release, args.prev_json, args.prev_glb, args.prev_same_measure_report
    )
    if args.run_pack_check and prev_glb_path and prev_glb_path.exists():
        sm_dir = ROOT / f"review/placement/{prev_rel_tag or 'prev'}-same-measure"
        same_measure_path = run_engine_pack_check(prev_glb_path, sm_dir)

    same_measure_prev, same_measure_meta = load_same_measure_report(same_measure_path)
    recorded_verdicts = load_same_measure_verdicts(release)

    prev_payload: dict | None = None
    prev_rows_by_id: dict[str, dict] = {}
    prev_bboxes: dict[str, tuple[list[float], list[float]]] | None = None
    prev_glb_sha: str | None = None
    prev_label = "previous release"
    if prev_json_path and prev_json_path.exists():
        prev_payload = json.loads(prev_json_path.read_text())
        for pf in prev_payload.get("floors", []):
            for pr in pf.get("rows", []):
                prev_rows_by_id[pr["id"]] = pr
        pr_tag = prev_payload.get("release") or prev_json_path.stem.replace("coverage-", "")
        prev_label = f"Release {pr_tag[1:]}" if pr_tag.startswith("r") and pr_tag[1:].isdigit() else pr_tag
    floor_datum_dz: dict[str, float] = {"ground-floor": 0.0, "drive-floor": 0.0, "stage": 0.0, "exterior": 0.0}
    if prev_glb_path and prev_glb_path.exists():
        _, prev_bboxes, prev_glb_sha, _ = load_glb_info(prev_glb_path)
        for fk, fnode in (("ground-floor", "part:floor-0"), ("drive-floor", "part:floor-1")):
            sh_f = bbox_shift_world(prev_bboxes.get(fnode), curr_bboxes.get(fnode))
            if sh_f and sh_f["d_plan_cm"] < NODE_MOVED_TOL_CM:
                floor_datum_dz[fk] = sh_f["d_height_cm"]

    report_floors: list[dict] = []
    totals_glb = {
        "active": 0,
        "present": 0,
        "present_measured": 0,
        "present_unmeasured": 0,
        "misplaced": 0,
        "missing": 0,
    }
    totals_proj = {"active": 0, "present": 0, "misplaced": 0, "missing": 0}
    delta_buckets: dict[str, list[dict]] = {
        "win": [],
        "false_prev_pass": [],
        "newly_measured": [],
        "stricter_measure": [],
        "moved_better": [],
        "moved_worse_candidate": [],
        "still_misplaced_moved_worse_candidate": [],
        "still_misplaced_moved_better": [],
        "confirmed_regression": [],
        "kept_trade": [],
        "label_fix": [],
        "added": [],
        "removed": [],
    }

    for floor_key, floor_label in FLOORS:
        inv_path = ROOT / "spec/inventory" / f"{floor_key}.json"
        inv = json.loads(inv_path.read_text())
        active_items = [it for it in inv.get("items", []) if it.get("status") != "removed"]

        rows = []
        counts_glb = {
            "active": len(active_items),
            "present": 0,
            "present_measured": 0,
            "present_unmeasured": 0,
            "misplaced": 0,
            "missing": 0,
        }
        counts_proj = {"active": len(active_items), "present": 0, "misplaced": 0, "missing": 0}

        for it in active_items:
            iid = it["id"]
            ov = cmap.get(iid, {})
            inv_node = (it.get("model") or {}).get("node")

            if "nodes" in ov:
                cand_nodes = list(ov["nodes"])
            elif inv_node:
                cand_nodes = [inv_node]
            else:
                cand_nodes = []

            in_glb = [n for n in cand_nodes if n in glb_nodes]
            in_staged = [n for n in cand_nodes if n in staged_nodes]

            pkeys = list(ov.get("placement_keys", []))
            if not pkeys and in_glb:
                pkeys = [n for n in in_glb if n in placement_by_key]

            dedicated = bool(ov.get("dedicated_plan_node", False))
            meas = pick_measurement(iid, in_glb, pkeys, placement_by_key, gf_plan_by_id, dedicated) if in_glb else None

            force_status = ov.get("force_status")
            extra_in_model = bool(ov.get("extra_in_model", False))
            removed_in_54d0cc4 = bool(ov.get("removed_in_54d0cc4", False))
            note_parts: list[str] = []
            if ov.get("note"):
                note_parts.append(ov["note"])

            if extra_in_model:
                if in_glb:
                    node_display = ", ".join(in_glb)
                    status_glb = "misplaced"
                    status_proj = "present" if (removed_in_54d0cc4 and staged_nodes) else "misplaced"
                else:
                    node_display = "— (extra removed)"
                    status_glb = "present"
                    status_proj = "present"
                    note_parts = ["Resolved: extra model-only node removed from GLB"]
            elif in_glb:
                node_display = ov.get("primary_in_glb") if ov.get("primary_in_glb") in in_glb else in_glb[0]
                if len(in_glb) > 1 and not ov.get("primary_in_glb"):
                    node_display = ", ".join(in_glb[:2]) + (f" (+{len(in_glb)-2})" if len(in_glb) > 2 else "")
                if force_status:
                    status_glb = force_status
                elif meas:
                    status_glb = meas["status"]
                    if meas.get("extra_note"):
                        note_parts.append(meas["extra_note"])
                else:
                    status_glb = "present"
                    note_parts.append("in GLB (unmeasured)")
                status_proj = status_glb
            elif in_staged:
                node_display = ", ".join(in_staged) + " (staged, pending build)"
                status_glb = "missing"
                status_proj = "present"
                note_parts.append("staged in blender/props/; not yet in mill-grey.glb")
            else:
                node_display = "—"
                status_glb = "missing"
                status_proj = "missing"

            counts_glb[status_glb] += 1
            measured_ok = meas is not None and meas.get("baseline_class") in ("ok", "plan-ok")
            if status_glb == "present":
                if measured_ok:
                    counts_glb["present_measured"] += 1
                else:
                    counts_glb["present_unmeasured"] += 1
            counts_proj[status_proj] += 1

            offset_str = "—"
            source_str = "—"
            if meas:
                off_val = meas["offset_cm"]
                dir_val = meas["direction"]
                tol_val = meas["tolerance_cm"]
                if off_val is not None:
                    offset_str = f"{off_val} cm {dir_val}".strip() + (
                        f" (tol {tol_val} cm)" if tol_val is not None else ""
                    )
                elif dir_val:
                    offset_str = dir_val
                source_str = meas["source"]

            row = {
                "id": iid,
                "kind": it.get("kind", ""),
                "node": node_display,
                "nodes_in_glb": in_glb,
                "nodes_staged": in_staged,
                "status_glb": status_glb,
                "status_projected": status_proj,
                "measured": measured_ok if status_glb == "present" else (meas is not None),
                "offset": offset_str,
                "measurement": meas,
                "source": source_str,
                "note": "; ".join(note_parts),
            }
            cmp_rec = compare_with_prev(
                row,
                prev_rows_by_id.get(iid),
                prev_bboxes,
                curr_bboxes,
                same_measure_prev_by_cam_obj=same_measure_prev,
                recorded_verdict=recorded_verdicts.get(iid),
                floor_datum_dz_cm=floor_datum_dz.get(floor_key, 0.0),
            )
            row["prev_comparison"] = cmp_rec
            if cmp_rec:
                rec_entry = {"floor": floor_key, "id": iid, "node": node_display, **cmp_rec}
                if cmp_rec["category"] in delta_buckets:
                    delta_buckets[cmp_rec["category"]].append(rec_entry)
                if cmp_rec.get("same_measure_verdict") == "regressed":
                    delta_buckets["confirmed_regression"].append(rec_entry)
                elif cmp_rec.get("same_measure_verdict") == "kept-trade":
                    delta_buckets["kept_trade"].append(rec_entry)
                elif cmp_rec.get("same_measure_verdict") == "label-fix":
                    delta_buckets["label_fix"].append(rec_entry)
            rows.append(row)

        for k in totals_glb:
            totals_glb[k] += counts_glb[k]
        for k in totals_proj:
            totals_proj[k] += counts_proj[k]

        report_floors.append(
            {
                "floor": floor_key,
                "label": floor_label,
                "audit_status": inv.get("audit_status", ""),
                "revision": inv.get("revision", ""),
                "counts_glb": counts_glb,
                "counts_projected": counts_proj,
                "rows": rows,
            }
        )

    out_payload = {
        "release": release,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_head": head_sha,
        "glb_path": str(GLB_PATH.relative_to(ROOT)),
        "glb_sha256": glb_sha,
        "glb_mtime_utc": glb_mtime,
        "glb_named_node_count": len(glb_nodes),
        "staged_nodes_not_in_glb": sorted(staged_nodes),
        "placement_report_cameras": placement_meta.get("labels", 0),
        "placement_report_failures": len(placement_meta.get("failures", [])),
        "known_baselines": baseline_files,
        "known_baseline_counts": known_class_counts,
        "prev_release": {
            "label": prev_label,
            "json": str(prev_json_path) if prev_json_path else None,
            "glb": str(prev_glb_path) if prev_glb_path else None,
            "glb_sha256": prev_glb_sha or (prev_payload.get("glb_sha256") if prev_payload else None),
            "same_measure_report": str(same_measure_path) if same_measure_path else None,
            "same_measure_failures": len(same_measure_meta.get("failures", [])) if same_measure_meta else None,
            "totals_glb": prev_payload.get("totals_glb") if prev_payload else None,
            "delta_counts": {k: len(v) for k, v in delta_buckets.items()},
            "deltas": delta_buckets,
        }
        if prev_payload
        else None,
        "totals_glb": totals_glb,
        "totals_projected": totals_proj,
        "floors": report_floors,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out_payload, indent=2) + "\n")

    # Render Markdown report
    lines: list[str] = []
    lines.append(f"# {rel_title} Model Coverage Check")
    lines.append("")
    lines.append(f"- **Generated:** `{out_payload['generated_at']}` (repo HEAD `{head_sha}`)")
    lines.append(
        f"- **GLB inspected:** `app/public/models/mill-grey.glb` (sha256 `{glb_sha[:8]}` / `{glb_sha[:12]}`, built `{glb_mtime}`, `{len(glb_nodes)}` named nodes)"
    )
    bstr = " & ".join(f"`spec/placement/{b}`" for b in baseline_files) if baseline_files else "(none)"
    lines.append(
        f"- **Placement report + baselines:** `review/placement/report.json` (`{out_payload['placement_report_cameras']}` cameras, "
        f"`{out_payload['placement_report_failures']}` failures) classified via {bstr} "
        f"(`{known_class_counts.get('model-error', 0)}` `model-error` → **misplaced**; "
        f"`{known_class_counts.get('re-solve', 0)}` `re-solve` & `{known_class_counts.get('state', 0)}` `state` → **present**, noted)"
    )
    lines.append(
        "- **Ground-floor plan:** `review/audit/ground-floor-plan.json` (on `world-release-b5f8b7a`; fallback for dedicated ground-floor nodes not in `report.json`)"
    )
    if prev_payload:
        psha = (prev_glb_sha or prev_payload.get("glb_sha256") or "")[:8]
        sm_str = ""
        if same_measure_path and same_measure_meta:
            sm_str = (
                f"; same-measure `--pack` check on `{psha}`: `{len(same_measure_meta.get('failures', []))}` failures "
                f"vs `{out_payload['placement_report_failures']}` on `{glb_sha[:8]}`"
            )
        lines.append(
            f"- **Previous release comparison:** `{prev_label}` (GLB sha256 `{psha}`, glTF Y-up → world plan `x/−z`, height `y`; move threshold `{NODE_MOVED_TOL_CM:.1f}` cm{sm_str}). "
            "Cross-release offsets come from different cameras/labels and only flag **candidates**; verdicts come strictly from scoring the previous pack with the current release's cameras and labels (`--pack` + audit reviews)."
        )
    if staged_nodes:
        lines.append(f"- **Staged props not yet in GLB:** `{len(staged_nodes)}` nodes (`{', '.join(sorted(staged_nodes))}`)")
    else:
        lines.append("- **Staged props not yet in GLB:** `0` (all committed prop nodes are baked into `mill-grey.glb`)")
    lines.append("")

    lines.append(f"## Summary by Floor ({rel_title} Final `mill-grey.glb`)")
    lines.append("")
    if prev_payload:
        prev_by_floor = {pf["floor"]: pf["counts_glb"] for pf in prev_payload.get("floors", [])}
        ptot = prev_payload["totals_glb"]
        lines.append(f"| Floor | Active | Present (measured) | Misplaced | Missing | {prev_label} (P / M / X) |")
        lines.append("| --- | ---: | ---: | ---: | ---: | --- |")
        for f in report_floors:
            c = f["counts_glb"]
            pc = prev_by_floor.get(f["floor"], {})
            pstr = f"{pc.get('present', '?')} / {pc.get('misplaced', '?')} / {pc.get('missing', '?')}"
            lines.append(
                f"| {f['label']} | {c['active']} | {c['present']} ({c['present_measured']}) | {c['misplaced']} | {c['missing']} | {pstr} |"
            )
        lines.append(
            f"| **Total** | **{totals_glb['active']}** | **{totals_glb['present']} ({totals_glb['present_measured']})** | **{totals_glb['misplaced']}** | **{totals_glb['missing']}** | **{ptot['present']} / {ptot['misplaced']} / {ptot['missing']}** |"
        )
    else:
        lines.append("| Floor | Active | Present (measured) | Misplaced | Missing |")
        lines.append("| --- | ---: | ---: | ---: | ---: |")
        for f in report_floors:
            c = f["counts_glb"]
            lines.append(
                f"| {f['label']} | {c['active']} | {c['present']} ({c['present_measured']}) | {c['misplaced']} | {c['missing']} |"
            )
        lines.append(
            f"| **Total** | **{totals_glb['active']}** | **{totals_glb['present']} ({totals_glb['present_measured']})** | **{totals_glb['misplaced']}** | **{totals_glb['missing']}** |"
        )
    lines.append("")

    if prev_payload:
        psha = (prev_glb_sha or prev_payload.get("glb_sha256") or "")[:8]
        wins = delta_buckets["win"]
        fpp = delta_buckets["false_prev_pass"]
        nm = delta_buckets["newly_measured"]
        sm = delta_buckets["stricter_measure"]
        mb = delta_buckets["moved_better"]
        mwc = delta_buckets["moved_worse_candidate"]
        smwc = delta_buckets["still_misplaced_moved_worse_candidate"]
        smb = delta_buckets["still_misplaced_moved_better"]
        creg = delta_buckets["confirmed_regression"]
        ktrade = delta_buckets["kept_trade"]
        lfix = delta_buckets["label_fix"]
        p2m = len(fpp) + len(nm) + len(sm) + len(mb) + len(mwc)

        lines.append(f"## Delta vs {prev_label} (`{psha}` → `{glb_sha[:8]}`)")
        lines.append("")
        if any(abs(v) >= NODE_MOVED_TOL_CM for v in floor_datum_dz.values()):
            fz_parts = [f"`{k}` `{v:+.1f}` cm Z" for k, v in floor_datum_dz.items() if abs(v) >= NODE_MOVED_TOL_CM]
            lines.append(
                f"*Floor datum re-stack shifts subtracted when checking per-object motion: {', '.join(fz_parts)}.*"
            )
            lines.append("")
        lines.append("| Category | Count | Meaning |")
        lines.append("| --- | ---: | --- |")
        lines.append(f"| **Wins (`misplaced → present`)** | **{len(wins)}** | Now within tolerance in `{rel_title}` |")
        lines.append(f"| **Confirmed same-measure regressions (`--pack`)** | **{len(creg)}** | Worse on identical cameras & labels (`{psha}` → `{glb_sha[:8]}`) |")
        if ktrade:
            lines.append(f"| **Kept trades (same-measure)** | **{len(ktrade)}** | Large gain on primary cameras trading a secondary camera |")
        lines.append(f"| **Newly flagged (`present → misplaced`) — total** | **{p2m}** | Breakdown below |")
        lines.append(
            f"| ↳ **False `{prev_label}` passes (pick-sheet / stricter audit, unmoved on floor)** | **{len(fpp)}** | Reported `present (measured)` in `{prev_label}`, unmoved relative to floor/shell, now `FAIL` on audited footage-only picks |"
        )
        lines.append(f"| ↳ Newly measured (was unmeasured / unverified present) | {len(nm)} | Newly measured on settled cameras in `{rel_title}` |")
        if sm:
            lines.append(f"| ↳ Same object, stricter measure (unmoved `< {NODE_MOVED_TOL_CM:.0f}` cm) | {len(sm)} | Node did not move; change is camera re-pose / stricter baseline / per-piece check |")
        lines.append(f"| ↳ Moved and better | {len(mb)} | Node moved and offset improved vs `{prev_label}` despite stricter baseline |")
        lines.append(
            f"| ↳ Moved, number worse: candidate (`present → misplaced`) | {len(mwc)} | Cross-measure number increased (all {len(mwc)} cleared as same-measure IMPROVED) |"
            if len(mwc) and all(r.get("same_measure_verdict") == "improved" for r in mwc)
            else f"| ↳ Moved, number worse: candidate (`present → misplaced`) | {len(mwc)} | Cross-measure number increased |"
        )
        lines.append(
            f"| **Still misplaced — moved, number worse: candidate (`> {OFFSET_CHANGE_TOL_CM:.0f}` cm)** | **{len(smwc)}** | Cleared: {len([r for r in smwc if r.get('same_measure_verdict') in ('improved', 'label-fix')])}, Pending: {len([r for r in smwc if r.get('same_measure_verdict') not in ('improved', 'label-fix', 'regressed', 'kept-trade')])} |"
        )
        lines.append(
            f"| Still misplaced, moved and better (`> {OFFSET_CHANGE_TOL_CM:.0f}` cm) | {len(smb)} | Already misplaced in `{prev_label}`, node moved and offset improved |"
        )
        if lfix:
            lines.append(f"| Label fixes recorded | {len(lfix)} | Same-measure delta due to corrected label |")
        lines.append("")

        def _fmt_item(rec: dict) -> str:
            po = (
                f"{rec['prev_offset_cm']} cm"
                if rec["prev_offset_cm"] is not None
                else ("extra leak" if rec["prev_status"] == "misplaced" else "unmeasured")
            )
            co = (
                f"{rec['curr_offset_cm']} cm"
                if rec["curr_offset_cm"] is not None
                else ("extra leak" if rec["curr_status"] == "misplaced" else "present (resolved)")
            )
            if rec.get("restacked_only") and rec.get("shift"):
                mv = f"re-stacked {rec['shift']['d_height_cm']:+.1f} cm Z (unmoved on floor)"
            elif rec.get("shift"):
                mv = format_shift(rec.get("shift"))
            else:
                mv = "unmoved"
            ver = ""
            sv = rec.get("same_measure_verdict")
            if sv == "regressed":
                ver = f" — **CONFIRMED REGRESSION ({rec['same_measure_by']})**: {rec['same_measure_note']}"
            elif sv == "kept-trade":
                ver = f" — **KEPT TRADE ({rec['same_measure_by']})**: {rec['same_measure_note']}"
            elif sv == "label-fix":
                ver = f" — **LABEL FIX ({rec['same_measure_by']})**: {rec['same_measure_note']}"
            elif sv == "improved":
                ver = f" — **CLEARED (same-measure IMPROVED, {rec['same_measure_by']})**: {rec['same_measure_note']}"
            elif sv == "pending":
                ver = f" — *pending same-measure score ({rec['same_measure_by']})*"
            return f"`{rec['id']}` (`{rec['shift_node'] or rec['node']}`: {po} → {co}; {mv}){ver}"

        if fpp:
            lines.append(f"### False {prev_label} Passes Exposed by Pick-Sheet Audit ({len(fpp)})")
            for rec in fpp:
                lines.append(f"- {_fmt_item(rec)}")
            lines.append("")
        if creg:
            lines.append(f"### Confirmed Regressions (same-measure `--pack`, {len(creg)})")
            for rec in creg:
                lines.append(f"- {_fmt_item(rec)}")
            lines.append("")
        if ktrade:
            lines.append(f"### Kept Trades (same-measure `--pack`, {len(ktrade)})")
            for rec in ktrade:
                lines.append(f"- {_fmt_item(rec)}")
            lines.append("")
        if lfix:
            lines.append(f"### Label Fixes ({len(lfix)})")
            for rec in lfix:
                lines.append(f"- {_fmt_item(rec)}")
            lines.append("")
        if mwc:
            lines.append(f"### Moved, Number Worse: Candidates (`present → misplaced`, {len(mwc)})")
            for rec in mwc:
                lines.append(f"- {_fmt_item(rec)}")
            lines.append("")
        if smwc:
            lines.append(f"### Still Misplaced — Moved, Number Worse: Candidates ({len(smwc)})")
            for rec in smwc:
                lines.append(f"- {_fmt_item(rec)}")
            lines.append("")
        if wins:
            lines.append(f"### Wins (`misplaced → present`, {len(wins)})")
            for rec in wins:
                lines.append(f"- {_fmt_item(rec)}")
            lines.append("")
        if mb:
            lines.append(f"### Newly Flagged — Moved and Better ({len(mb)})")
            for rec in mb:
                lines.append(f"- {_fmt_item(rec)}")
            lines.append("")
        if nm:
            lines.append(f"### Newly Flagged — Newly Measured (was unmeasured / unverified present, {len(nm)})")
            for rec in nm:
                lines.append(f"- {_fmt_item(rec)}")
            lines.append("")
        if sm:
            lines.append(f"### Newly Flagged — Same Object, Stricter Measure (unmoved, {len(sm)})")
            for rec in sm:
                lines.append(f"- {_fmt_item(rec)}")
            lines.append("")

    for f in report_floors:
        c = f["counts_glb"]
        lines.append(
            f"## {f['label']} ({c['active']} active: {c['present']} present [{c['present_measured']} measured] / {c['misplaced']} misplaced / {c['missing']} missing)"
        )
        lines.append("")
        if prev_payload:
            lines.append(
                f"| # | Item ID | Kind | Status | Model Node | Offset & Direction | {prev_label} | Measurement Source | Notes |"
            )
            lines.append("| ---: | --- | --- | --- | --- | --- | --- | --- | --- |")
        else:
            lines.append("| # | Item ID | Kind | Status | Model Node | Offset & Direction | Measurement Source | Notes |")
            lines.append("| ---: | --- | --- | --- | --- | --- | --- | --- |")
        for idx, r in enumerate(f["rows"], 1):
            st_disp = r["status_glb"]
            if r["status_glb"] == "missing" and r["status_projected"] == "present":
                st_disp = "missing *(staged)*"
            if prev_payload:
                pc = r.get("prev_comparison")
                pcell = pc["cell"] if pc else "—"
                lines.append(
                    f"| {idx} | `{r['id']}` | {r['kind']} | **{st_disp}** | `{r['node']}` | {r['offset']} | {pcell} | {r['source']} | {r['note']} |"
                )
            else:
                lines.append(
                    f"| {idx} | `{r['id']}` | {r['kind']} | **{st_disp}** | `{r['node']}` | {r['offset']} | {r['source']} | {r['note']} |"
                )
        lines.append("")
        missing_ids = [r["id"] for r in f["rows"] if r["status_glb"] == "missing"]
        lines.append(f"**Missing ({len(missing_ids)}):** " + (", ".join(f"`{x}`" for x in missing_ids) if missing_ids else "none"))
        lines.append("")

    out_md.write_text("\n".join(lines) + "\n")
    print(f"Wrote {out_md.relative_to(ROOT)} and {out_json.relative_to(ROOT)}")
    print("GLB totals:", totals_glb)
    if prev_payload:
        print(f"Delta vs {prev_label}:", {k: len(v) for k, v in delta_buckets.items() if v})
    for f in report_floors:
        print(f"  {f['floor']:14s}: {f['counts_glb']}")


if __name__ == "__main__":
    main()

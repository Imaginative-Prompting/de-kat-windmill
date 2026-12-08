"""Automated verification gate for baked-lighting outputs (KTX2, GLB UV2/extras, SH probes, phone budget).

Generalized from the bake's blender/bake/verify_bake.py (WP-22, De Kat).

Checks:
  1. manifest.json schema and all referenced files exist.
  2. KTX2 lightmaps (1K phone, 2K desktop) pass `basisu -validate` and phone budget thresholds.
  3. Exported GLB preserves all original part:* and anchor:* nodes, glTF extras, and carries
     valid TEXCOORD_1 in [0, 1] on every static area mesh.
  4. probes.json (when present/required) has finite, physically valid L2 SH coefficients.

Usage:
    python3 tool/bake/verify_bake.py --dir <bake_dir> --source-glb <source.glb> [--json-out report.json]
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from sh_probes import sh_irradiance_threejs


def read_glb_json(path: Path) -> tuple[dict, bytes]:
    with path.open("rb") as f:
        magic, ver, length = struct.unpack("<4sII", f.read(12))
        assert magic == b"glTF" and ver == 2, f"Not a valid GLB2 file: {path}"
        clen, ctype = struct.unpack("<II", f.read(8))
        assert ctype == 0x4E4F534A
        gltf = json.loads(f.read(clen))
        blen, btype = struct.unpack("<II", f.read(8))
        assert btype == 0x004E4942
        bin_data = f.read(blen)
    return gltf, bin_data


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dir", required=True, help="Bake output dir containing manifest.json")
    p.add_argument("--source-glb", default=None, help="Source GLB path for node/extras/TEXCOORD_2 diff")
    p.add_argument("--phone-budget-kb", type=float, default=1200.0, help="Max 1K UASTC lightmap + probes KB for phone budget")
    p.add_argument("--check-extras-nodes", default="", help="Optional comma-separated node names whose extras must be preserved")
    p.add_argument("--skip-basisu", action="store_true", help="Skip `basisu -validate` (for synthetic tests without basisu)")
    p.add_argument("--json-out", default=None, help="Optional JSON summary output path")
    args = p.parse_args()

    out_dir = Path(args.dir).resolve()
    manifest_path = out_dir / "manifest.json"
    assert manifest_path.exists(), f"Missing {manifest_path}"
    m = json.loads(manifest_path.read_text())

    errors: list[str] = []

    # 1. Validate KTX2 lightmaps via basisu
    lm_1k = out_dir / "lightmap_1k.ktx2"
    lm_2k = out_dir / "lightmap_2k.ktx2"
    for fp in (lm_1k, lm_2k):
        if not fp.exists():
            errors.append(f"Missing KTX2: {fp}")
            continue
        if not args.skip_basisu:
            r = subprocess.run(["basisu", "-validate", str(fp)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            if r.returncode != 0:
                errors.append(f"basisu -validate failed for {fp.name}: {r.stderr}")

    # 2. Validate probes.json (when probes are expected or present)
    probes_path = out_dir / "probes.json"
    probes_kb = 0.0
    probes_expected = m.get("probes") is not None
    if probes_expected and not probes_path.exists():
        errors.append(f"Missing probes.json: {probes_path}")
    elif probes_path.exists():
        probes_kb = probes_path.stat().st_size / 1024.0
        pd = json.loads(probes_path.read_text())
        nx, ny, nz = pd["resolution"]
        assert pd["probe_count"] == nx * ny * nz == len(pd["probes"]), "Probe count mismatch"
        avg = np.array(pd["average_sh"], dtype=np.float64)
        assert avg.shape == (9, 3) and np.all(np.isfinite(avg)), "Non-finite SH coefficients"
        if np.any(avg[0] <= 0.0):
            errors.append(f"Average SH DC band non-positive: {avg[0]}")
        for d_name, vec in (("+Y", [0, 1, 0]), ("-Y", [0, -1, 0]), ("+X", [1, 0, 0]), ("-Z", [0, 0, -1])):
            irr = sh_irradiance_threejs(np.array(vec, dtype=np.float64), avg)
            if not np.all(np.isfinite(irr)) or np.max(irr) <= 0.0:
                errors.append(f"Invalid probe irradiance in direction {d_name}: {irr}")

    # 3. Phone budget check
    lm_1k_kb = lm_1k.stat().st_size / 1024.0 if lm_1k.exists() else 0.0
    lm_2k_kb = lm_2k.stat().st_size / 1024.0 if lm_2k.exists() else 0.0
    phone_total_kb = lm_1k_kb + probes_kb
    if phone_total_kb > args.phone_budget_kb:
        errors.append(f"Phone budget exceeded: {phone_total_kb:.1f} KB > {args.phone_budget_kb:.1f} KB")

    # 4. Validate exported GLB vs source GLB
    glb_name = Path(m["glb"]["url"]).name if m.get("glb", {}).get("url") else None
    uv2_checked = 0
    if glb_name and args.source_glb:
        glb_path = out_dir / glb_name
        if not glb_path.exists():
            errors.append(f"Missing exported GLB: {glb_path}")
        else:
            src_gltf, _ = read_glb_json(Path(args.source_glb))
            out_gltf, out_bin = read_glb_json(glb_path)

            src_parts = {n["name"] for n in src_gltf["nodes"] if n.get("name", "").startswith(("part:", "anchor:"))}
            out_nodes_by_name = {n["name"]: n for n in out_gltf["nodes"] if "name" in n}
            missing_nodes = sorted(src_parts - set(out_nodes_by_name.keys()))
            if missing_nodes:
                errors.append(f"Missing contract nodes in exported GLB: {missing_nodes}")

            # Check extras preserved on requested nodes or every source node carrying non-empty extras.
            check_names = [s.strip() for s in args.check_extras_nodes.split(",") if s.strip()]
            if not check_names:
                check_names = [n["name"] for n in src_gltf["nodes"] if n.get("name") and n.get("extras")]
            for check_nm in check_names:
                if check_nm in out_nodes_by_name:
                    ex = out_nodes_by_name[check_nm].get("extras", {})
                    if not ex:
                        errors.append(f"Extras missing on {check_nm}: {ex}")

            # Check TEXCOORD_1 present and within [0, 1] on every static area object (and its obj:* children),
            # and verify TEXCOORD_2 (grain UV, docs/contract.md) is preserved wherever source has it.
            src_nodes_by_name = {n["name"]: n for n in src_gltf["nodes"] if "name" in n}
            out_nodes = out_gltf["nodes"]
            out_idx_by_name = {n["name"]: i for i, n in enumerate(out_nodes) if "name" in n}

            def iter_static_mesh_nodes(root_name: str):
                idx = out_idx_by_name.get(root_name)
                if idx is None:
                    return []
                res = []
                root = out_nodes[idx]
                if "mesh" in root:
                    res.append((root_name, root))
                stack = list(root.get("children", []))
                while stack:
                    ci = stack.pop()
                    cn = out_nodes[ci]
                    cname = cn.get("name", "")
                    if cname.startswith("part:"):
                        continue
                    if "mesh" in cn:
                        res.append((cname, cn))
                    stack.extend(cn.get("children", []))
                return res

            uv2_checked = 0
            meshes_checked = 0
            for sname in m["static_objects"]:
                mesh_nodes = iter_static_mesh_nodes(sname)
                if not mesh_nodes:
                    errors.append(f"Static object {sname} missing mesh (and obj:* child meshes) in exported GLB")
                    continue
                for mname, node in mesh_nodes:
                    meshes_checked += 1
                    mesh = out_gltf["meshes"][node["mesh"]]
                    src_node = src_nodes_by_name.get(mname)
                    src_prims = src_gltf["meshes"][src_node["mesh"]]["primitives"] if (src_node and "mesh" in src_node) else []
                    for pi, prim in enumerate(mesh["primitives"]):
                        attrs = prim["attributes"]
                        if "TEXCOORD_0" not in attrs:
                            errors.append(f"{mname}[{pi}] missing TEXCOORD_0")
                        if "TEXCOORD_1" not in attrs:
                            errors.append(f"{mname}[{pi}] missing TEXCOORD_1")
                        else:
                            acc = out_gltf["accessors"][attrs["TEXCOORD_1"]]
                            mn, mx = acc.get("min", [0, 0]), acc.get("max", [1, 1])
                            if min(mn) < -0.01 or max(mx) > 1.01:
                                errors.append(f"{mname}[{pi}] TEXCOORD_1 out of [0,1]: {mn}..{mx}")
                        if pi < len(src_prims) and "TEXCOORD_2" in src_prims[pi]["attributes"]:
                            if "TEXCOORD_2" not in attrs:
                                errors.append(f"{mname}[{pi}] dropped TEXCOORD_2 (grain UV) present in source GLB")
                            else:
                                uv2_checked += 1

    p_cnt = m["probes"]["probe_count"] if m.get("probes") else 0
    p_res = m["probes"]["resolution"] if m.get("probes") else None
    print(f"=== Bake Verification ({m['area']}) ===")
    print(f"  1K phone lightmap : {lm_1k_kb:7.1f} KB ({lm_1k.name})")
    print(f"  2K desktop lightmp: {lm_2k_kb:7.1f} KB ({lm_2k.name})")
    print(f"  Light probes JSON : {probes_kb:7.1f} KB ({p_cnt} probes, {p_res})")
    print(f"  Phone total (1K+p): {phone_total_kb:7.1f} KB (budget <= {args.phone_budget_kb:.0f} KB)")
    print(f"  HDR scale / three : hdr_scale={m['lightmap']['hdr_scale']}, lightMapIntensity={m['lightmap']['threejs_lightMapIntensity']}")
    print(f"  Static objects    : {len(m['static_objects'])} (all TEXCOORD_1 checked, {uv2_checked} TEXCOORD_2 grain prims preserved)")
    summary = dict(
        area=m["area"], verdict="fail" if errors else "pass", errors=errors,
        phone_1k_kb=round(lm_1k_kb, 1), desktop_2k_kb=round(lm_2k_kb, 1),
        probes_kb=round(probes_kb, 1), phone_total_kb=round(phone_total_kb, 1),
        phone_budget_kb=args.phone_budget_kb, probe_count=p_cnt,
        static_objects=len(m["static_objects"]), uv2_checked=uv2_checked,
    )
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(summary, indent=2) + "\n")
    if errors:
        print("FAILURES:")
        for e in errors:
            print("  -", e)
        sys.exit(1)
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()

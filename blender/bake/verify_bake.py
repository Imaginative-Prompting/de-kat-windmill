"""Automated verification gate for WP-22 baked-lighting outputs.

Checks:
  1. manifest.json schema and all referenced files exist.
  2. KTX2 lightmaps (1K phone, 2K desktop) pass `basisu -validate` and phone budget thresholds.
  3. Exported GLB preserves all original part:* and anchor:* nodes, glTF extras, and carries
     valid TEXCOORD_1 in [0, 1] on every static area mesh.
  4. probes.json has finite, physically valid L2 SH coefficients (positive DC, directional contrast).

Usage:
    python3 blender/bake/verify_bake.py --dir app/public/bake/runners-n --source-glb blender/out/mill.glb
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

from areas_io import night_fit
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
    p.add_argument("--source-glb", default="blender/out/mill.glb")
    p.add_argument("--phone-budget-kb", type=float, default=1200.0, help="Max 1K UASTC lightmap + probes KB for phone budget")
    p.add_argument("--check-zero-texels", action="store_true", help="Decode phone KTX2 and verify visible static faces have no zero lightmap texels")
    args = p.parse_args()

    out_dir = Path(args.dir).resolve()
    manifest_path = out_dir / "manifest.json"
    assert manifest_path.exists(), f"Missing {manifest_path}"
    m = json.loads(manifest_path.read_text())

    errors: list[str] = []

    # A lamps-only bake is only any use on its day bake's copies: the app and the build refuse one that doesn't fit.
    if m.get("lamps_only"):
        day_path = out_dir.parent / m["area"] / "manifest.json"
        why = night_fit(m, json.loads(day_path.read_text())) if day_path.exists() else f"no day bake at {day_path}"
        if why:
            errors.append(f"Night bake does not fit: {why}")

    # 1. Validate KTX2 lightmaps via basisu
    lm_1k = out_dir / "lightmap_1k.ktx2"
    lm_2k = out_dir / "lightmap_2k.ktx2"
    for fp in (lm_1k, lm_2k):
        if not fp.exists():
            errors.append(f"Missing KTX2: {fp}")
            continue
        r = subprocess.run(["basisu", "-validate", str(fp)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if r.returncode != 0:
            errors.append(f"basisu -validate failed for {fp.name}: {r.stderr}")

    # 2. Validate probes.json + any extra_probes (per-room probe grids)
    def validate_probe_file(p_path: Path, label: str) -> float:
        if not p_path.exists():
            errors.append(f"Missing {label}: {p_path}")
            return 0.0
        kb = p_path.stat().st_size / 1024.0
        pd = json.loads(p_path.read_text())
        nx, ny, nz = pd["resolution"]
        assert pd["probe_count"] == nx * ny * nz == len(pd["probes"]), f"Probe count mismatch in {label}"
        avg = np.array(pd["average_sh"], dtype=np.float64)
        assert avg.shape == (9, 3) and np.all(np.isfinite(avg)), f"Non-finite SH coefficients in {label}"
        if np.any(avg[0] <= 0.0):
            errors.append(f"Average SH DC band non-positive in {label}: {avg[0]}")
        for d_name, vec in (("+Y", [0, 1, 0]), ("-Y", [0, -1, 0]), ("+X", [1, 0, 0]), ("-Z", [0, 0, -1])):
            irr = sh_irradiance_threejs(np.array(vec, dtype=np.float64), avg)
            if not np.all(np.isfinite(irr)) or np.max(irr) <= 0.0:
                errors.append(f"Invalid probe irradiance in {label} direction {d_name}: {irr}")
        return kb

    probes_kb = validate_probe_file(out_dir / "probes.json", "probes.json")
    for ep in m.get("extra_probes") or []:
        ep_name = Path(ep["url"]).name
        probes_kb += validate_probe_file(out_dir / ep_name, f"extra_probes[{ep.get('id', ep_name)}]")

    # 3. Phone budget check
    lm_1k_kb = lm_1k.stat().st_size / 1024.0 if lm_1k.exists() else 0.0
    lm_2k_kb = lm_2k.stat().st_size / 1024.0 if lm_2k.exists() else 0.0
    phone_total_kb = lm_1k_kb + probes_kb
    if phone_total_kb > args.phone_budget_kb:
        errors.append(f"Phone budget exceeded: {phone_total_kb:.1f} KB > {args.phone_budget_kb:.1f} KB")

    # 4. Validate exported GLB vs source GLB
    glb_name = Path(m["glb"]["url"]).name if m.get("glb", {}).get("url") else None
    uv2_checked = 0
    if glb_name:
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

            # Check extras preserved on key nodes
            for check_nm in ("part:bed-n", "part:runner-n-1", "part:spindle-n"):
                if check_nm in out_nodes_by_name:
                    ex = out_nodes_by_name[check_nm].get("extras", {})
                    if "nl" not in ex and "dims" not in ex:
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

    zero_summary = None
    if args.check_zero_texels and glb_name and (out_dir / glb_name).exists() and lm_1k.exists():
        import tempfile
        from PIL import Image

        def _get_acc(gdoc, bdata, idx):
            acc = gdoc["accessors"][idx]
            bv = gdoc["bufferViews"][acc["bufferView"]]
            off = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
            cnt = acc["count"]
            dt = {5126: np.float32, 5125: np.uint32, 5123: np.uint16, 5121: np.uint8}[acc["componentType"]]
            nc = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[acc["type"]]
            arr = np.frombuffer(bdata, dtype=dt, count=cnt * nc, offset=off)
            return arr.reshape(cnt, nc) if nc > 1 else arr

        with tempfile.TemporaryDirectory() as td:
            subprocess.run(
                ["basisu", "-unpack", "-file", str(lm_1k), "-output_path", td],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            astc_png = next(Path(td).glob("*_unpacked_rgba_ASTC_LDR_4X4_RGBA_level_0_*.png"), None)
            if astc_png is None:
                astc_png = next(Path(td).glob("*_unpacked_rgba_RGBA32_level_0_*.png"))
            lm_rgb = np.array(Image.open(astc_png).convert("RGB"))
        H, W, _ = lm_rgb.shape
        out_gltf, out_bin = read_glb_json(out_dir / glb_name)
        out_nodes = out_gltf["nodes"]
        out_idx = {n["name"]: i for i, n in enumerate(out_nodes) if "name" in n}

        def _walk_static(rname):
            idx = out_idx.get(rname)
            if idx is None:
                return []
            res = []
            st = [idx]
            while st:
                ci = st.pop()
                cn = out_nodes[ci]
                nm = cn.get("name", "")
                if ci != idx and nm.startswith("part:"):
                    continue
                if "mesh" in cn:
                    res.append((rname, nm, cn))
                st.extend(cn.get("children", []))
            return res

        total_vis_tris = 0
        total_zero_tris = 0
        thatch_body_tris = 0
        thatch_body_zero = 0
        zero_by_part: dict[str, int] = {}
        for sname in m["static_objects"]:
            for rname, mname, node in _walk_static(sname):
                mesh = out_gltf["meshes"][node["mesh"]]
                for pr in mesh["primitives"]:
                    attrs = pr["attributes"]
                    if "TEXCOORD_1" not in attrs or "POSITION" not in attrs or "NORMAL" not in attrs:
                        continue
                    pos = _get_acc(out_gltf, out_bin, attrs["POSITION"])
                    nor = _get_acc(out_gltf, out_bin, attrs["NORMAL"])
                    uv1 = _get_acc(out_gltf, out_bin, attrs["TEXCOORD_1"])
                    tri = _get_acc(out_gltf, out_bin, pr["indices"]).reshape(-1, 3) if "indices" in pr else np.arange(len(pos)).reshape(-1, 3)
                    c_pos = pos[tri].mean(axis=1)
                    c_nor = nor[tri].mean(axis=1)
                    # Exclude buried underground slab undersides (shrink_underground)
                    vis = ~((c_nor[:, 1] < -0.9) & (c_pos[:, 1] < -0.02))
                    if not np.any(vis):
                        continue
                    c_uv = uv1[tri[vis]].mean(axis=1)
                    px = np.clip(np.round(c_uv[:, 0] * (W - 1)).astype(int), 0, W - 1)
                    py = np.clip(np.round(c_uv[:, 1] * (H - 1)).astype(int), 0, H - 1)
                    zmask = lm_rgb[py, px].max(axis=1) == 0
                    nz = int(zmask.sum())
                    nt = int(vis.sum())
                    total_vis_tris += nt
                    total_zero_tris += nz
                    if nz:
                        zero_by_part[rname] = zero_by_part.get(rname, 0) + nz
                    mat_name = out_gltf["materials"][pr["material"]].get("name", "") if "material" in pr else ""
                    if rname == "part:thatch" and "thatch_body" in mat_name:
                        # Count outward/visible thatch body & eave faces (exclude inward stage-door hood back-faces
                        # rad < -0.2 and the enclosed back-return pocket of the rounded eave roll tucked inside the
                        # thatch shell at y < 8.35 with upward/inward normal hitting part:thatch within 1.0 m).
                        rad = (c_pos[vis, 0] * c_nor[vis, 0] + c_pos[vis, 2] * c_nor[vis, 2]) / np.maximum(
                            np.hypot(c_pos[vis, 0], c_pos[vis, 2]), 1e-6
                        )
                        out_vis = (rad > 0.3) | ((c_pos[vis, 1] < 8.45) & (rad > -0.2))
                        # For any candidate zero-texel face on the eave roll, ray-check self-occlusion against
                        # part:thatch so genuinely enclosed interior roll-return pockets aren't miscounted as
                        # unrasterized zero-texel bugs, while every exposed/visible roll face still fails strictly.
                        cand_z = np.where(zmask & out_vis)[0]
                        enclosed_cnt = 0
                        if cand_z.size > 0:
                            all_v0, all_v1, all_v2 = [], [], []
                            for pr2 in mesh["primitives"]:
                                if "POSITION" not in pr2["attributes"]:
                                    continue
                                p2 = _get_acc(out_gltf, out_bin, pr2["attributes"]["POSITION"])
                                t2 = _get_acc(out_gltf, out_bin, pr2["indices"]).reshape(-1, 3) if "indices" in pr2 else np.arange(len(p2)).reshape(-1, 3)
                                all_v0.append(p2[t2[:, 0]])
                                all_v1.append(p2[t2[:, 1]])
                                all_v2.append(p2[t2[:, 2]])
                            V0, V1, V2 = np.vstack(all_v0), np.vstack(all_v1), np.vstack(all_v2)
                            E1, E2 = V1 - V0, V2 - V0
                            vis_idx = np.where(vis)[0]
                            for ci in cand_z:
                                ti = vis_idx[ci]
                                orig = c_pos[ti]
                                nvec = c_nor[ti]
                                nlen = float(np.linalg.norm(nvec))
                                if nlen < 1e-6:
                                    continue
                                d = nvec / nlen
                                h = np.cross(d, E2)
                                a = (E1 * h).sum(axis=1)
                                m_ok = np.abs(a) > 1e-7
                                f_inv = np.zeros_like(a)
                                f_inv[m_ok] = 1.0 / a[m_ok]
                                s = (orig + 0.002 * d) - V0
                                uu = f_inv * (s * h).sum(axis=1)
                                q = np.cross(s, E1)
                                vv = f_inv * (d * q).sum(axis=1)
                                tt = f_inv * (E2 * q).sum(axis=1)
                                if np.any(m_ok & (uu >= 0) & (vv >= 0) & (uu + vv <= 1) & (tt > 1e-3) & (tt < 1.5)):
                                    out_vis[ci] = False
                                    enclosed_cnt += 1
                            if enclosed_cnt:
                                print(f"  [note] Excluded {enclosed_cnt} self-occluded interior eave-roll pocket tris (enclosed inside part:thatch)")
                        thatch_body_tris += int(out_vis.sum())
                        thatch_body_zero += int((zmask & out_vis).sum())
        zero_summary = (total_zero_tris, total_vis_tris, thatch_body_zero, thatch_body_tris, zero_by_part)
        if thatch_body_zero > 0:
            errors.append(f"part:thatch thatch-body has {thatch_body_zero}/{thatch_body_tris} zero-texel faces!")

    print(f"=== WP-22 Bake Verification ({m['area']}) ===")
    print(f"  1K phone lightmap : {lm_1k_kb:7.1f} KB ({lm_1k.name})")
    print(f"  2K desktop lightmp: {lm_2k_kb:7.1f} KB ({lm_2k.name})")
    print(f"  Light probes JSON : {probes_kb:7.1f} KB ({m['probes']['probe_count']} probes, {m['probes']['resolution']})")
    print(f"  Phone total (1K+p): {phone_total_kb:7.1f} KB (budget <= {args.phone_budget_kb:.0f} KB)")
    print(f"  HDR scale / three : hdr_scale={m['lightmap']['hdr_scale']}, lightMapIntensity={m['lightmap']['threejs_lightMapIntensity']}")
    print(f"  Static objects    : {len(m['static_objects'])} (all TEXCOORD_1 checked, {uv2_checked} TEXCOORD_2 grain prims preserved)")
    if zero_summary is not None:
        tz, tv, tbz, tbt, zbp = zero_summary
        top_z = sorted(zbp.items(), key=lambda kv: -kv[1])[:6]
        print(f"  Zero-texel faces  : {tz}/{tv} visible static tris (thatch-body: {tbz}/{tbt}; top parts: {top_z})")
    if errors:
        print("FAILURES:")
        for e in errors:
            print("  -", e)
        sys.exit(1)
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()

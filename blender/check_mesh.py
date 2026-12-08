"""Full zero-clash, gear-train & connectivity audit for the exported mill GLB (Blender C++ BVHTree).

Run headless:
    blender -b --factory-startup -P blender/check_mesh.py -- blender/out/mill-grey.glb [--json out.json]
        [--connectivity] [--connectivity-only] [--connectivity-max-mm 10.0]

Tests (and EXITS 1 on ANY failure — no print-only contacts):
  1. Static all-pairs (including per-material primitives within a single part): every mesh pair at rest
     (excluding ground/water planes) must have 0 triangle crossings.
  2. Meshing gear pairs (4 pairs x 3 cap yaws x 2 tooth periods): 0 overlap and closest approach < 3 cm.
  3. Chopping chisels riding cams (72 steps over 1 cam period, exact lift height, no +2 mm hack): 0 overlap
     and lifting gap < 1 cm.
  4. Full motion all-pairs: every moving x fixed and moving x moving pair across full sail rotation (with
     runner rolling spin), full 360 deg cap yaw, wervelbalk +-swing, brake-lever +-swing, and chisel stroke
     must have 0 triangle crossings.
  5. Connectivity gate (--connectivity / --connectivity-only; release gate from Release 12 on): every welded
     solid island (0.2 mm seam weld) in every non-exempt mesh must (a) contact at least one other island within
     --connectivity-max-mm (default 10.0 mm, surface-to-surface via BVHTree + edge sampling) AND (b) be
     transitively reachable from ground/water anchors (part:ground, part:water) through <= threshold contacts,
     catching both single floating planks/ropes and floating multi-island clusters. Listed exceptions only when
     the real thing hangs free or is non-physical, each with a mandatory reason.
"""
from collections import defaultdict, deque
import json
import math
import os
import sys

import numpy as np
import bpy
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
GLB = argv[0]
OUT = argv[argv.index('--json') + 1] if '--json' in argv else None
CONN_ONLY = '--connectivity-only' in argv
RUN_CONN = CONN_ONLY or ('--connectivity' in argv)
CONN_MAX_MM = float(argv[argv.index('--connectivity-max-mm') + 1]) if '--connectivity-max-mm' in argv else 10.0
KNOWN_CONN = argv[argv.index('--known-connectivity') + 1] if '--known-connectivity' in argv else None
JOINERY_ONLY = '--joinery-only' in argv
RUN_JOINERY = JOINERY_ONLY or ('--joinery' in argv)
JOINERY_MAX_MM = float(argv[argv.index('--joinery-max-mm') + 1]) if '--joinery-max-mm' in argv else 5.0
COPLANAR_ONLY = '--coplanar-only' in argv
COPLANAR_MAX_AREA_M2 = float(argv[argv.index('--coplanar-max-area') + 1]) if '--coplanar-max-area' in argv else 0.01
COPLANAR_TOL_M = float(argv[argv.index('--coplanar-tol-m') + 1]) if '--coplanar-tol-m' in argv else 0.001
COPLANAR_OPP_TOL_M = float(argv[argv.index('--coplanar-opp-tol-m') + 1]) if '--coplanar-opp-tol-m' in argv else 0.005

# Explicit intended-decal coplanar exceptions (object_pair_key -> reason). Every real surface must be separated or merged.
COPLANAR_DECAL_EXCEPTIONS = {}

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from connectivity import evaluate_connectivity, load_spec_files  # noqa: E402
from joinery import evaluate_joinery  # noqa: E402

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=GLB)
obs = {o.name: o for o in bpy.data.objects}
basis0 = {n: o.matrix_basis.copy() for n, o in obs.items()}
drive = json.load(open(os.path.join(REPO_ROOT, 'spec', 'drive.json')))
T = {k: w['teeth'] for k, w in drive['wheels'].items()}

# Which LOCAL axis of an imported node is its spin axis? The upright shaft spins about world up.
up_ob = obs['part:upright-shaft']
bpy.context.view_layer.update()
mw = up_ob.matrix_world.to_3x3()
spin_local = None
for name, v in (('Z', Vector((0, 0, 1))), ('Y', Vector((0, 1, 0))), ('-Y', Vector((0, -1, 0))), ('X', Vector((1, 0, 0)))):
    if (mw @ v).normalized().z > 0.999:
        spin_local = v
        print('spin axis = imported local', name)
        break
assert spin_local is not None, "cannot find the upright shaft's spin axis"

RUNNERS = [n for n in sorted(obs) if n.startswith('part:runner-') and obs[n].type == 'MESH']
CHISELS = [n for n in sorted(obs) if n.startswith('part:chisel-') and obs[n].type == 'MESH']
WERVELBALKEN = [n for n in sorted(obs) if n.startswith('part:wervelbalk-') and obs[n].type == 'MESH']

# Motion groups (each mesh inherits the nearest animated ancestor)
STAGE_GATES = [n for n in sorted(obs) if obs[n].get('gate') and 'open_deg' in obs[n]['gate']]
gate_open_degs = {gn: float(obs[gn]['gate']['open_deg']) for gn in STAGE_GATES}
gate_reach_yaws = {gn: set() for gn in STAGE_GATES}
MOVER_IDS = {'part:cap', 'part:windshaft', 'part:upright-shaft', 'part:spindle-n', 'part:spindle-s',
             'part:camshaft', 'part:brake-lever', 'part:winding-wheel', *STAGE_GATES,
             *RUNNERS, *CHISELS, *WERVELBALKEN}
IGNORE_MESHES = {'part:ground', 'part:water'}


def _gate_in_reach(gn, deg_y, margin=8.0):
    d_mod = deg_y % 360.0
    for ry in gate_reach_yaws.get(gn, ()):
        diff = abs((d_mod - ry + 180.0) % 360.0 - 180.0)
        if diff <= margin:
            return True
    return False


def _logical_name(ob):
    """Resolve gltfpack-split child mesh names (e.g. Mesh_289) to their enclosing part:/obj:/cloth: node name."""
    p = ob
    while p is not None:
        if p.name.startswith(('part:', 'obj:', 'cloth:')):
            return p.name
        p = p.parent
    return ob.name


def motion_group(ob):
    p = ob
    while p is not None:
        if p.name in MOVER_IDS:
            return p.name
        p = p.parent
    return None


def set_pose(a=0.0, yaw=0.0, chisels=None, swings=None):
    u = T['brake-wheel'] / T['wallower'] * a + yaw
    sp_n = u * T['lantern'] / T['stone-wheel-n']
    sp_s = u * T['lantern'] / T['stone-wheel-s']
    cam = u * T['lower-wallower'] / T['cam-wheel']
    ang = {
        'part:cap': yaw, 'part:windshaft': a, 'part:upright-shaft': u,
        'part:spindle-n': sp_n, 'part:spindle-s': sp_s, 'part:camshaft': cam,
    }
    for n, o in obs.items():
        o.matrix_basis = basis0[n]
    for p, x in ang.items():
        if p in obs:
            obs[p].matrix_basis = basis0[p] @ Matrix.Rotation(x, 4, spin_local)
    # Runner rolling spin about each runner's own axle
    for rn in RUNNERS:
        ro = obs[rn]
        sp_ang = sp_n if '-n-' in rn else sp_s
        tr = float(ro.get('track_radius_m', 0.0))
        rr = float(ro.get('runner_radius_m', 1.0))
        if tr > 0 and rr > 0:
            ro.matrix_basis = basis0[rn] @ Matrix.Rotation(sp_ang * tr / rr, 4, spin_local)
    # Chisel vertical lift
    cam_deg = math.degrees(cam)
    for cn in CHISELS:
        co = obs[cn]
        if chisels is not None and cn in chisels:
            h = chisels[cn]
        else:
            cpr = float(co['cams_per_rev'])
            share = float(co['lift_share'])
            rc = float(co['cam_radius_m'])
            ph0 = float(co['cam_phase_deg'])
            per = 360.0 / cpr
            phi = (cam_deg - ph0) % per
            h = rc * math.sin(math.radians(phi)) if phi < share * per else 0.0
        if h > 0.0:
            co.matrix_basis = basis0[cn] @ Matrix.Translation(spin_local * h)
    # Lever / wervelbalk / stage-gate swings (every node with extras.gate.open_deg)
    for gn in STAGE_GATES:
        gate_sw = None
        if swings and gn in swings:
            gate_sw = swings[gn]
        elif gn in gate_open_degs and _gate_in_reach(gn, math.degrees(yaw)):
            gate_sw = gate_open_degs[gn]
        if gate_sw is not None and gn in obs:
            obs[gn].matrix_basis = basis0[gn] @ Matrix.Rotation(math.radians(gate_sw), 4, spin_local)
    if swings:
        for sn, deg in swings.items():
            if sn not in STAGE_GATES and sn in obs:
                obs[sn].matrix_basis = basis0[sn] @ Matrix.Rotation(math.radians(deg), 4, spin_local)
    bpy.context.view_layer.update()


def tree(name, mat_index=None):
    o = obs[name]
    mw_o = o.matrix_world
    me = o.data
    verts = [mw_o @ v.co for v in me.vertices]
    if mat_index is None:
        polys = [tuple(p.vertices) for p in me.polygons]
    else:
        polys = [tuple(p.vertices) for p in me.polygons if p.material_index == mat_index]
    if not polys:
        return None, verts, None
    xs = [v.x for v in verts]
    ys = [v.y for v in verts]
    zs = [v.z for v in verts]
    aabb = (min(xs), max(xs), min(ys), max(ys), min(zs), max(zs))
    return BVHTree.FromPolygons(verts, polys, all_triangles=False), verts, aabb


def aabb_overlap(a, b, eps=1e-4):
    return (a[0] <= b[1] + eps and a[1] >= b[0] - eps and
            a[2] <= b[3] + eps and a[3] >= b[2] - eps and
            a[4] <= b[5] + eps and a[5] >= b[4] - eps)


def overlap(a, b):
    ta, _, ba = tree(a)
    tb, _, bb = tree(b)
    if ta is None or tb is None or not aabb_overlap(ba, bb):
        return 0
    return len(ta.overlap(tb))


def closest(a, b):
    ta, va, _ = tree(a)
    tb, vb, _ = tree(b)
    best = 1e9
    for t, vs in ((ta, vb), (tb, va)):
        for v in vs:
            hit = t.find_nearest(v)
            if hit[0] is not None:
                best = min(best, hit[3])
    return best


report = {'static': [], 'internal': [], 'pairs': {}, 'chisels': {}, 'motion': {}}
fails = []


def run_connectivity_gate(max_mm=10.0):
    """Test 5: Intended-support & island-level connectivity gate (delegates to blender/connectivity.py)."""
    set_pose(0.0, 0.0, swings={gn: 0.0 for gn in STAGE_GATES})
    spec, exc = load_spec_files(REPO_ROOT)
    res, ok = evaluate_connectivity(obs, spec=spec, exceptions=exc, max_mm=max_mm,
                                    known_file=KNOWN_CONN, glb_path=GLB)
    print(f"{'OK  ' if ok else 'FAIL'} connectivity (<={max_mm:.1f} mm, {res['total_islands']} islands): "
          f"{res['direct_detached_count']} direct detached, {res['support_violation_count']} intended-support violations, "
          f"{res['floating_cluster_count']} floating clusters "
          f"({len(res['exceptions'])} exceptions, {len(res['undeclared_parts'])} undeclared)")
    for sv in res['support_violations'][:20]:
        print(f"  SUPPORT  {sv['gap_mm']:6.1f} mm (limit {sv['limit_mm']:.0f}) {sv['node']} [{sv['kind']}:{sv['where']}] "
              f"expected {sv['expected_supports']} (nearest={sv['nearest_expected']})")
    for cl in res['floating_clusters'][:20]:
        print(f"  FLOATING {cl['root_gap_mm']:6.1f} mm -> {str(cl['nearest_external']):26s} "
              f"(n={cl['n_islands']:3d}, ctr={cl['center']}, sz={cl['size']}): {', '.join(cl['nodes'])}")
    if res.get('ratchet'):
        rt = res['ratchet']
        print(f"  RATCHET  known={rt['known_count']} fresh={len(rt['fresh'])} worse={len(rt['worse'])} resolved={len(rt['resolved'])}")
    return res, ok


def run_joinery_gate(max_mm=5.0):
    """Test 6: Joinery & architectural carpentry gate (delegates to blender/joinery.py)."""
    set_pose(0.0, 0.0, swings={gn: 0.0 for gn in STAGE_GATES})
    mesh_objs = [o for o in obs.values() if o.type == 'MESH' and o.name not in IGNORE_MESHES]
    res, ok = evaluate_joinery(mesh_objs, max_mm=max_mm)
    cnt = res['counts']
    chk = res['checked']
    print(f"{'OK  ' if ok else 'FAIL'} joinery (<={max_mm:.1f} mm; checked openings={chk['openings']}, "
          f"beams={chk['beams']}, boards={chk['boards']}, rails={chk['rails']}): "
          f"openings={cnt['opening_4sides']}, lintels={cnt['lintel_bearing']}, "
          f"boards={cnt['board_ends']}, rails={cnt['rail_to_posts']} (total={cnt['total']})")
    for f in res['opening_4sides'][:15]:
        if f['kind'] == 'open_door_hinge':
            print(f"  JOINERY OPENING {f['node']} [hinge]: {f['gap_mm']:.1f} mm -> {f['nearest_host']}")
        else:
            s_txt = ', '.join(f"{k}={v['gap_mm']:.1f}mm({v['nearest_host']})" for k, v in f['sides'].items())
            print(f"  JOINERY OPENING {f['node']}: {s_txt}")
    for key, tag in (('lintel_bearing', 'LINTEL'), ('board_ends', 'BOARD '), ('rail_to_posts', 'RAIL  ')):
        for f in res[key][:15]:
            print(f"  JOINERY {tag}  {f['node']}[{f['island']}] L={f['length_m']:.2f}m: "
                  f"endA={f['end_a_mm']:.1f}mm({f['end_a_nearest']}) endB={f['end_b_mm']:.1f}mm({f['end_b_nearest']}) ctr={f['center']}")
    return res, ok


def _owner_node_name(ob):
    """Nearest enclosing obj:/part: owner (matching glb_dups.py owner attribution)."""
    cur = ob
    found_part = None
    while cur is not None:
        if cur.name.startswith('obj:'):
            return cur.name
        if cur.name.startswith('part:') and found_part is None:
            found_part = cur.name
        cur = cur.parent
    return found_part or ob.name


def _cloth_variant_name(ob):
    """If mesh belongs to a sail reefing cloth variant (cloth:<setting>), return its name; else None."""
    cur = ob
    while cur is not None:
        if cur.name.startswith('cloth:') or '__cloth:' in cur.name:
            return cur.name
        cur = cur.parent
    return None


def _glb_double_sided_map(glb_path):
    """Read exact glTF material.doubleSided flags straight from the GLB JSON header (immune to Blender importer defaults)."""
    import struct
    with open(glb_path, 'rb') as f:
        hdr = f.read(20)
        jlen = struct.unpack_from('<I', hdr, 12)[0]
        doc = json.loads(f.read(jlen))
    return {m.get('name', ''): bool(m.get('doubleSided', False)) for m in doc.get('materials', [])}


def run_coplanar_gate(tol_m=0.001, max_area_m2=0.01, opp_tol_m=0.005):
    """Test 7: coplanar overlapping triangles (z-fighting gate).
    Checks BOTH same-facing overlaps (<= tol_m true plane offset) AND opposite-facing (back-to-back)
    overlaps (<= opp_tol_m true plane offset) where either material is doubleSided in the GLB.
    Fails on any object pair with overlap area > max_area_m2, excluding only mutually-exclusive sail
    reefing cloth variants and listed intended decals."""
    set_pose(0.0, 0.0)
    ds_by_name = _glb_double_sided_map(GLB)
    tri_pts = []
    tri_meta = []  # (owner, cloth_var, mat_name, is_double_sided)
    for name, o in sorted(obs.items()):
        if o.type != 'MESH' or name in IGNORE_MESHES:
            continue
        owner = _owner_node_name(o)
        cvar = _cloth_variant_name(o)
        me = o.data
        me.calc_loop_triangles()
        if not me.loop_triangles:
            continue
        mw = o.matrix_world
        M = np.array(mw, dtype=np.float64)
        n_v = len(me.vertices)
        co = np.empty(n_v * 3, dtype=np.float64)
        me.vertices.foreach_get('co', co)
        co = co.reshape(n_v, 3)
        co_w = co @ M[:3, :3].T + M[:3, 3]
        n_t = len(me.loop_triangles)
        idx = np.empty(n_t * 3, dtype=np.int32)
        me.loop_triangles.foreach_get('vertices', idx)
        mats_i = np.empty(n_t, dtype=np.int32)
        me.loop_triangles.foreach_get('material_index', mats_i)
        mat_names = [m.name if m else '' for m in me.materials]
        mat_ds = [ds_by_name.get(mn, False) for mn in mat_names]
        T = co_w[idx.reshape(n_t, 3)]
        tri_pts.append(T)
        for mi in mats_i:
            mname = mat_names[mi] if 0 <= mi < len(mat_names) else ''
            mds = mat_ds[mi] if 0 <= mi < len(mat_ds) else False
            tri_meta.append((owner, cvar, mname, mds))
    if not tri_pts:
        return {'tol_m': tol_m, 'max_area_m2': max_area_m2, 'violations': [], 'all_overlaps': []}, True
    A = np.concatenate(tri_pts, axis=0)
    tri_ds = np.array([m[3] for m in tri_meta], dtype=bool)
    e01 = A[:, 1] - A[:, 0]
    e02 = A[:, 2] - A[:, 0]
    cr = np.cross(e01, e02)
    area = 0.5 * np.linalg.norm(cr, axis=1)
    ok_idx = np.nonzero(area > 1e-5)[0]
    nrm = np.zeros_like(cr)
    nrm[ok_idx] = cr[ok_idx] / (2.0 * area[ok_idx])[:, None]
    cen = A.mean(axis=1)
    pad = max(tol_m, opp_tol_m)
    bmin = A.min(axis=1) - pad
    bmax = A.max(axis=1) + pad
    # Canonical unsigned normal so both same-facing AND opposite-facing pairs land in the same normal/plane bucket!
    nsign = np.where(np.abs(nrm[:, 0]) > 1e-3, np.sign(nrm[:, 0]),
                     np.where(np.abs(nrm[:, 1]) > 1e-3, np.sign(nrm[:, 1]), np.sign(nrm[:, 2])))
    nrm_u = nrm * nsign[:, None]
    d_u = np.einsum('ij,ij->i', nrm_u, cen)
    d_step = max(4.0 * tol_m, opp_tol_m)
    buckets = defaultdict(list)
    for i in ok_idx:
        nu = nrm_u[i]
        k = (int(round(nu[0] * 20.0)), int(round(nu[1] * 20.0)), int(round(nu[2] * 20.0)), int(math.floor(d_u[i] / d_step)))
        buckets[k].append(int(i))

    def _pt_in_tri(q, T, n):
        for ke in range(3):
            a_p, b_p = T[ke], T[(ke + 1) % 3]
            ed = b_p - a_p
            el = math.sqrt(float(ed[0] * ed[0] + ed[1] * ed[1] + ed[2] * ed[2]))
            if el < 1e-9:
                return False
            c_v = np.cross(ed, q - a_p)
            if float(c_v[0] * n[0] + c_v[1] * n[1] + c_v[2] * n[2]) / el < 0.0005:
                return False
        return True

    groups_ov = {}
    seen_pairs = set()
    for k, L in buckets.items():
        cand_list = list(L) + buckets.get(k[:3] + (k[3] - 1,), []) + buckets.get(k[:3] + (k[3] + 1,), [])
        if len(cand_list) < 2:
            continue
        L_arr = np.array(L, dtype=np.int64)
        C_arr = np.array(cand_list, dtype=np.int64)
        for i in L_arr:
            ii = int(i)
            # Vectorized AABB + normal + true-plane-distance pre-filter!
            ov_box = (
                (bmin[C_arr, 0] <= bmax[ii, 0]) & (bmax[C_arr, 0] >= bmin[ii, 0]) &
                (bmin[C_arr, 1] <= bmax[ii, 1]) & (bmax[C_arr, 1] >= bmin[ii, 1]) &
                (bmin[C_arr, 2] <= bmax[ii, 2]) & (bmax[C_arr, 2] >= bmin[ii, 2])
            )
            sub_c = C_arr[ov_box]
            if len(sub_c) == 0:
                continue
            dots = nrm[sub_c] @ nrm[ii]
            same_ang = dots >= 0.995
            opp_ang = (dots <= -0.995) & (tri_ds[ii] | tri_ds[sub_c])
            keep_ang = same_ang | opp_ang
            sub_c = sub_c[keep_ang]
            if len(sub_c) == 0:
                continue
            same_sub = same_ang[keep_ang]
            diff = cen[sub_c] - cen[ii]
            pdist_i = np.abs(diff @ nrm[ii])
            pdist_j = np.abs(np.einsum('ij,ij->i', diff, nrm[sub_c]))
            lim = np.where(same_sub, tol_m, opp_tol_m)
            sub_c = sub_c[(pdist_i <= lim) & (pdist_j <= lim)]
            oi, ci_var, mi_mat, _ = tri_meta[ii]
            for j in sub_c:
                jj = int(j)
                if jj == ii:
                    continue
                pk = (ii, jj) if ii < jj else (jj, ii)
                if pk in seen_pairs:
                    continue
                seen_pairs.add(pk)
                oj, cj_var, mj_mat, _ = tri_meta[jj]
                # Skip mutually-exclusive sail reefing cloth variants under the same sail (only 1 visible at runtime!)
                if oi == oj and ci_var is not None and cj_var is not None and ci_var != cj_var:
                    continue
                if not _pt_in_tri(cen[jj], A[ii], nrm[ii]) and not _pt_in_tri(cen[ii], A[jj], nrm[jj]):
                    continue
                key = ' ~ '.join(sorted([oi, oj]))
                g = groups_ov.setdefault(key, {'pair': key, 'count': 0, 'area_m2': 0.0, 'at': [round(float(x), 3) for x in cen[ii]], 'mats': set()})
                g['count'] += 1
                g['area_m2'] += float(min(area[ii], area[jj]))
                g['mats'].add(mi_mat)
                g['mats'].add(mj_mat)

    all_ov = []
    violations = []
    for key, g in sorted(groups_ov.items(), key=lambda x: -x[1]['area_m2']):
        rec = {'pair': key, 'count': g['count'], 'area_m2': round(g['area_m2'], 4), 'at': g['at'], 'mats': sorted(g['mats'])}
        all_ov.append(rec)
        if g['area_m2'] > max_area_m2 and key not in COPLANAR_DECAL_EXCEPTIONS:
            violations.append(rec)
    ok = (len(violations) == 0)
    print(f"{'OK  ' if ok else 'FAIL'} coplanar duplicates (same <= {tol_m * 1000:.1f} mm, opp-2sided <= {opp_tol_m * 1000:.1f} mm, limit {max_area_m2:.3f} m2): "
          f"{len(violations)} violations ({len(all_ov)} total pairs)")
    for v in violations[:20]:
        print(f"  COPLANAR {v['pair']}: {v['count']} pairs, ~{v['area_m2']:.4f} m2 at {v['at']} {v['mats']}")
    return {'tol_m': tol_m, 'opp_tol_m': opp_tol_m, 'max_area_m2': max_area_m2, 'exceptions': dict(COPLANAR_DECAL_EXCEPTIONS),
            'violations': violations, 'all_overlaps': all_ov}, ok


if CONN_ONLY or JOINERY_ONLY or COPLANAR_ONLY:
    if COPLANAR_ONLY:
        cop_res, cop_ok = run_coplanar_gate(COPLANAR_TOL_M, COPLANAR_MAX_AREA_M2, COPLANAR_OPP_TOL_M)
        report['coplanar'] = cop_res
        if not cop_ok:
            fails.append(f"coplanar({len(cop_res['violations'])})")
    if CONN_ONLY or RUN_CONN:
        conn_res, conn_ok = run_connectivity_gate(CONN_MAX_MM)
        report['connectivity'] = conn_res
        if not conn_ok:
            fails.append(f"connectivity(direct={conn_res['direct_detached_count']},"
                         f"support={conn_res['support_violation_count']},"
                         f"clusters={conn_res['floating_cluster_count']})")
    if JOINERY_ONLY or RUN_JOINERY:
        join_res, join_ok = run_joinery_gate(JOINERY_MAX_MM)
        report['joinery'] = join_res
        if not join_ok:
            c = join_res['counts']
            fails.append(f"joinery(open={c['opening_4sides']},lintel={c['lintel_bearing']},board={c['board_ends']},rail={c['rail_to_posts']})")
    if OUT:
        with open(OUT, 'w') as f:
            json.dump(report, f, indent=1)
    print('MESH CHECK', 'FAIL ' + ', '.join(fails) if fails else 'OK')
    if fails:
        sys.exit(1)
    sys.exit(0)

# ------------------------------------------------------------------ 0. Derive stage-gate reach zones (closed outside, open inside)
mesh_names = sorted(n for n, o in obs.items() if o.type == 'MESH' and n not in IGNORE_MESHES)
groups = {n: motion_group(obs[n]) for n in mesh_names}


if STAGE_GATES:
    all_closed = {gn: 0.0 for gn in STAGE_GATES}
    set_pose(0.0, 0.0, swings=all_closed)
    gate_closed_trees = {gn: tree(gn) for gn in STAGE_GATES}
    cap_swept = [n for n in mesh_names
                 if groups[n] in ('part:cap', 'part:windshaft', 'part:winding-wheel')
                 and (not n.startswith('cloth:') or n.endswith(':vol'))]
    for deg_y in range(0, 360, 2):
        unhit = [gn for gn in STAGE_GATES]
        for deg_a in (0.0, 22.5, 45.0, 67.5):
            if not unhit:
                break
            set_pose(math.radians(deg_a), math.radians(deg_y), swings=all_closed)
            for cn in cap_swept:
                tc_s, _, bc_s = tree(cn)
                if tc_s is None:
                    continue
                for gn in list(unhit):
                    tg, _, bg = gate_closed_trees[gn]
                    if tg is not None and aabb_overlap(bg, bc_s) and len(tg.overlap(tc_s)) > 0:
                        gate_reach_yaws[gn].add(deg_y)
                        unhit.remove(gn)
    report['stage_gates'] = {}
    for gn in STAGE_GATES:
        intervals = []
        for d in sorted(gate_reach_yaws[gn]):
            if not intervals or d > intervals[-1][1] + 2:
                intervals.append([d, d])
            else:
                intervals[-1][1] = d
        report['stage_gates'][gn] = {'open_deg': gate_open_degs[gn], 'reach_zones_deg': intervals}
        print(f"INFO {gn} open_deg={gate_open_degs[gn]:+.1f} deg; derived reach zones (2 deg step): {intervals}")

# ------------------------------------------------------------------ 1. Static all-pairs + internal multi-mat checks
set_pose(0.0, 0.0)
static_trees = {}
for n in mesh_names:
    t, _, bb = tree(n)
    if t is not None:
        static_trees[n] = (t, bb)

def _is_sibling_cloth(a, b):
    """Per docs/contract.md: cloth:<setting> siblings under the same part:sail-N are mutually exclusive (only one shown)."""
    oa, ob = obs[a], obs[b]
    return (oa.parent is not None and oa.parent == ob.parent
            and a.startswith('cloth:') and b.startswith('cloth:'))


static_clashes = []
for i, a in enumerate(mesh_names):
    if a not in static_trees:
        continue
    ta, ba = static_trees[a]
    for b in mesh_names[i + 1:]:
        if b not in static_trees or _is_sibling_cloth(a, b):
            continue
        tb, bb = static_trees[b]
        if aabb_overlap(ba, bb):
            ov = len(ta.overlap(tb))
            if ov > 0:
                static_clashes.append((a, b, ov))

internal_clashes = []
for n in mesh_names:
    me = obs[n].data
    n_mats = len(me.materials)
    if n_mats < 2:
        continue
    sub = []
    for mi in range(n_mats):
        tm, _, bm = tree(n, mat_index=mi)
        if tm is not None:
            mname = me.materials[mi].name if me.materials[mi] else f'slot{mi}'
            sub.append((mi, mname, tm, bm))
    for i in range(len(sub)):
        for j in range(i + 1, len(sub)):
            if aabb_overlap(sub[i][3], sub[j][3]):
                ov = len(sub[i][2].overlap(sub[j][2]))
                if ov > 0:
                    internal_clashes.append((n, sub[i][1], sub[j][1], ov))

report['static'] = [{'a': a, 'b': b, 'overlaps': ov} for a, b, ov in static_clashes]
report['internal'] = [{'part': n, 'mat_a': ma, 'mat_b': mb, 'overlaps': ov} for n, ma, mb, ov in internal_clashes]
print(f"{'OK  ' if not static_clashes else 'FAIL'} static all-pairs: {len(static_clashes)} clashing pairs")
for a, b, ov in static_clashes[:30]:
    print(f"  STATIC CLASH {a} x {b}: {ov} overlapping tri pairs")
print(f"{'OK  ' if not internal_clashes else 'FAIL'} internal multi-material primitives: {len(internal_clashes)} clashing pairs")
for n, ma, mb, ov in internal_clashes[:30]:
    print(f"  INTERNAL CLASH {n} ({ma} x {mb}): {ov} overlapping tri pairs")
if static_clashes:
    fails.append(f'static({len(static_clashes)})')
if internal_clashes:
    fails.append(f'internal({len(internal_clashes)})')

# ------------------------------------------------------------------ 2. Meshing gear pairs
PAIRS = [('brake-wheel', 'wallower', 'windshaft', T['brake-wheel']),
         ('lantern', 'stone-wheel-n', 'upright', T['lantern']),
         ('lantern', 'stone-wheel-s', 'upright', T['lantern']),
         ('lower-wallower', 'cam-wheel', 'upright', T['lower-wallower'])]
for a, b, driver, n in PAIRS:
    period = 2 * math.pi / n
    worst, gaps = 0, []
    for yaw in (0.0, math.radians(37.0), math.radians(200.0)):
        steps = 48 if yaw == 0.0 else 16
        for i in range(steps):
            x = 2 * period * i / steps
            ang = x if driver == 'windshaft' else x * T['wallower'] / T['brake-wheel']
            set_pose(ang, yaw)
            ov = overlap('part:' + a, 'part:' + b)
            worst = max(worst, ov)
            if yaw == 0.0 and i % 6 == 0:
                gaps.append(closest('part:' + a, 'part:' + b))
    report['pairs'][f'{a}/{b}'] = {'max_overlapping_triangle_pairs': worst, 'closest_m': round(min(gaps), 4),
                                   'farthest_closest_m': round(max(gaps), 4)}
    ok = worst == 0 and max(gaps) < 0.03
    print(f"{'OK  ' if ok else 'FAIL'} mesh {a} / {b}: collisions {worst}, closest approach {min(gaps) * 100:.1f}-{max(gaps) * 100:.1f} cm")
    if not ok:
        fails.append(f'{a}/{b}')

# ------------------------------------------------------------------ 3. Chopping chisels ride the cams (exact height, no +2 mm hack!)
worst_pen, worst_gap = 0, 0.0
for cn in CHISELS:
    ex = obs[cn]
    cpr, share, rc, ph0 = ex['cams_per_rev'], ex['lift_share'], ex['cam_radius_m'], ex['cam_phase_deg']
    period = 360.0 / cpr
    for step in range(0, 72):
        th = period * step / 72
        u_ang = math.radians(th) * T['cam-wheel'] / T['lower-wallower']
        set_pose(u_ang * T['wallower'] / T['brake-wheel'], 0.0)
        phi = (th - ph0) % period
        lifting = phi < share * period
        pen = overlap(cn, 'part:camshaft')
        worst_pen = max(worst_pen, pen)
        if lifting and 3.0 < phi < share * period - 3.0:
            worst_gap = max(worst_gap, closest('part:camshaft', cn))
ok = worst_pen == 0 and worst_gap < 0.01
report['chisels'] = {'max_overlapping_triangle_pairs': worst_pen, 'max_gap_while_lifting_m': round(worst_gap, 4)}
print(f"{'OK  ' if ok else 'FAIL'} chisels ride the cams (exact): collisions {worst_pen}, largest gap while lifting {worst_gap * 100:.1f} cm")
if not ok:
    fails.append('chisels')

# ------------------------------------------------------------------ 4. Full motion all-pairs (drive + cap yaw + swings + chisel stroke)
motion_states = []
for k in range(24):
    motion_states.append((f'sail {15 * k}deg', math.radians(15 * k) + 0.013, 0.0, None, None))
for k in range(1, 24):
    y_deg = 15.0 * k
    opened = [gn.split(':')[1] for gn in STAGE_GATES if _gate_in_reach(gn, y_deg)]
    lbl = f'cap {15 * k}deg' + (f' (open: {",".join(opened)})' if opened else '')
    motion_states.append((lbl, 0.0, math.radians(y_deg), None, None))
for gn in STAGE_GATES:
    motion_states.append((f'{gn} closed (cap 90deg)', 0.0, math.radians(90.0), None, {gn: 0.0}))
    motion_states.append((f'{gn} open {gate_open_degs[gn]:+.1f}deg', 0.0, 0.0, None, {gn: gate_open_degs[gn]}))
for wn in WERVELBALKEN:
    sw = float(obs[wn].get('swing_deg', 4.5))
    for sgn in (-1.0, 1.0):
        motion_states.append((f'{wn} {sgn * sw:+.1f}deg', 0.0, 0.0, None, {wn: sgn * sw}))
if 'part:brake-lever' in obs:
    sw = float(obs['part:brake-lever'].get('swing_deg', 4.0))
    for sgn in (-1.0, 1.0):
        motion_states.append((f'brake-lever {sgn * sw:+.1f}deg', 0.0, 0.0, None, {'part:brake-lever': sgn * sw}))
if 'part:winding-wheel' in obs:
    for deg_ww in (30.0, 90.0, 150.0, 210.0, 270.0, 330.0):
        motion_states.append((f'winding-wheel {deg_ww:.0f}deg', 0.0, 0.0, None, {'part:winding-wheel': deg_ww}))
for cn in CHISELS:
    lift_m = float(obs[cn]['lift_m'])
    for frac in (0.5, 1.0):
        motion_states.append((f'{cn} lift {frac:.1f}', 0.0, 0.0, {cn: lift_m * frac}, None))

motion_clashes = {}
# Cache static trees (motion_group is None) once
fixed_trees = {n: static_trees[n] for n in mesh_names if groups[n] is None and n in static_trees}
moving_names = [n for n in mesh_names if groups[n] is not None]
fixed_names = [n for n in mesh_names if groups[n] is None and n in fixed_trees]

for label, a_rad, y_rad, ch_dict, sw_dict in motion_states:
    set_pose(a_rad, y_rad, chisels=ch_dict, swings=sw_dict)
    mtrees = {}
    for n in moving_names:
        t, _, bb = tree(n)
        if t is not None:
            mtrees[n] = (t, bb)
    # Moving x Fixed
    for mn in moving_names:
        if mn not in mtrees:
            continue
        tm, bm = mtrees[mn]
        for fn in fixed_names:
            tf, bf = fixed_trees[fn]
            if aabb_overlap(bm, bf):
                ov = len(tm.overlap(tf))
                if ov > 0:
                    key = f'{mn} x {fn}'
                    motion_clashes.setdefault(key, []).append((label, ov))
    # Moving x Moving (different motion groups)
    for i, m1 in enumerate(moving_names):
        if m1 not in mtrees:
            continue
        t1, b1 = mtrees[m1]
        for m2 in moving_names[i + 1:]:
            if groups[m1] == groups[m2] or m2 not in mtrees:
                continue
            t2, b2 = mtrees[m2]
            if aabb_overlap(b1, b2):
                ov = len(t1.overlap(t2))
                if ov > 0:
                    key = f'{m1} x {m2}'
                    motion_clashes.setdefault(key, []).append((label, ov))

report['motion'] = {k: {'count': len(v), 'first': v[0][0], 'max_overlaps': max(x[1] for x in v)}
                    for k, v in sorted(motion_clashes.items())}
print(f"{'OK  ' if not motion_clashes else 'FAIL'} motion all-pairs ({len(motion_states)} states): {len(motion_clashes)} clashing pairs")
for k, v in sorted(motion_clashes.items())[:30]:
    print(f"  MOTION CLASH {k}: {len(v)} states (e.g. {v[0][0]}, max {max(x[1] for x in v)} tri pairs)")
if motion_clashes:
    fails.append(f'motion({len(motion_clashes)})')

if RUN_CONN:
    conn_res, conn_ok = run_connectivity_gate(CONN_MAX_MM)
    report['connectivity'] = conn_res
    if not conn_ok:
        fails.append(f"connectivity(direct={conn_res['direct_detached_count']},clusters={conn_res['floating_cluster_count']})")

if RUN_JOINERY:
    join_res, join_ok = run_joinery_gate(JOINERY_MAX_MM)
    report['joinery'] = join_res
    if not join_ok:
        c = join_res['counts']
        fails.append(f"joinery(open={c['opening_4sides']},lintel={c['lintel_bearing']},board={c['board_ends']},rail={c['rail_to_posts']})")

cop_res, cop_ok = run_coplanar_gate(COPLANAR_TOL_M, COPLANAR_MAX_AREA_M2, COPLANAR_OPP_TOL_M)
report['coplanar'] = cop_res
if not cop_ok:
    fails.append(f"coplanar({len(cop_res['violations'])})")

if OUT:
    with open(OUT, 'w') as f:
        json.dump(report, f, indent=1)
print('MESH CHECK', 'FAIL ' + ', '.join(fails) if fails else 'OK')
if fails:
    sys.exit(1)

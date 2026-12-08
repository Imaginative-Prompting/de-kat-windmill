"""Intended-support & island-level connectivity gate (Test 5 of blender/check_mesh.py).

Checks three invariants on a Blender scene at rest:
  1. Direct island attachment: every welded solid island (0.2 mm seam weld) in every non-exempt mesh
     must contact at least one other island within max_mm (default 10.0 mm, surface-to-surface via
     BVHTree + 10 cm edge sampling so mid-span crossings and plane penetrations are exact).
  2. Intended support (spec/connectivity.json): each declared part/class verifies contact with its
     DECLARED support(s) AT THE DECLARED PLACE:
       - 'endpoints': low_end contacts low_supports AND high_end contacts high_supports (<= max_mm)
       - 'rests_on': bottom contacts supports (<= max_mm)
       - 'hangs_from': top contacts supports (<= max_mm)
       - 'mounted_on': surface contacts supports (<= max_mm)
       - 'joint': moving part contacts its bearing/support within joint_max_mm (recorded in moving_joints)
     Undeclared parts fall back to any-contact and are explicitly listed in undeclared_parts.
  3. Transitive grounding: BFS from ground/water anchors through valid support edges (same-node internal
     edges <= max_mm, declared-support edges <= edge_thr, or any-contact for undeclared parts). Every
     non-exempt island must trace to ground/water.
"""
from collections import defaultdict, deque
import hashlib
import json
import math
import os

from mathutils.bvhtree import BVHTree


def logical_name(ob):
    """Resolve gltfpack-split child mesh names (e.g. Mesh_289) to their enclosing part:/obj:/cloth: node name."""
    p = ob
    while p is not None:
        if p.name.startswith(('part:', 'obj:', 'cloth:')):
            return p.name
        p = p.parent
    return ob.name


def extract_welded_islands(ob):
    """Extract 3D-welded topological solid islands (0.2 mm weld merges split UV/normal seams of one solid)."""
    me = ob.data
    mw = ob.matrix_world
    n_v = len(me.vertices)
    if n_v == 0 or len(me.polygons) == 0:
        return []
    wverts = [mw @ v.co for v in me.vertices]
    key_to_id = {}
    v_to_weld = [0] * n_v
    for i, v in enumerate(wverts):
        k = (round(v.x * 5000), round(v.y * 5000), round(v.z * 5000))
        wid = key_to_id.get(k)
        if wid is None:
            wid = len(key_to_id)
            key_to_id[k] = wid
        v_to_weld[i] = wid

    parent = list(range(len(key_to_id)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    polys = [tuple(p.vertices) for p in me.polygons]
    for poly in polys:
        w0 = v_to_weld[poly[0]]
        for vi in poly[1:]:
            union(w0, v_to_weld[vi])

    comp_polys = defaultdict(list)
    for poly in polys:
        comp_polys[find(v_to_weld[poly[0]])].append(poly)

    lname = logical_name(ob)
    islands = []
    for ci, (_, cpolys) in enumerate(comp_polys.items()):
        vmap = {}
        cverts = []
        remapped = []
        for poly in cpolys:
            rp = []
            for vi in poly:
                ni = vmap.get(vi)
                if ni is None:
                    ni = len(cverts)
                    vmap[vi] = ni
                    cverts.append(wverts[vi])
                rp.append(ni)
            remapped.append(tuple(rp))
        xs = [v.x for v in cverts]
        ys = [v.y for v in cverts]
        zs = [v.z for v in cverts]
        aabb = (min(xs), max(xs), min(ys), max(ys), min(zs), max(zs))
        seen_s = set()
        samples = []
        for v in cverts:
            sk = (round(v.x * 2000), round(v.y * 2000), round(v.z * 2000))
            if sk not in seen_s:
                seen_s.add(sk)
                samples.append(v)
        seen_e = set()
        for poly in remapped:
            m = len(poly)
            for k in range(m):
                a, b = poly[k], poly[(k + 1) % m]
                if a > b:
                    a, b = b, a
                if (a, b) in seen_e:
                    continue
                seen_e.add((a, b))
                va, vb = cverts[a], cverts[b]
                elen = (vb - va).length
                if elen > 0.12:
                    steps = min(40, int(elen / 0.10))
                    for s in range(1, steps):
                        samples.append(va.lerp(vb, s / steps))
        bvh = BVHTree.FromPolygons(cverts, remapped, all_triangles=False)
        islands.append({
            'node': lname, 'raw_node': ob.name, 'idx': ci,
            'samples': samples, 'aabb': aabb, 'bvh': bvh,
        })
    return islands


def aabb_dist_lb(a, b):
    dx = max(0.0, a[0] - b[1], b[0] - a[1])
    dy = max(0.0, a[2] - b[3], b[2] - a[3])
    dz = max(0.0, a[4] - b[5], b[4] - a[5])
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def island_surface_dist(ia, ib, max_d=1e9):
    lb = aabb_dist_lb(ia['aabb'], ib['aabb'])
    if lb > max_d:
        return lb
    if lb <= 1e-4 and len(ia['bvh'].overlap(ib['bvh'])) > 0:
        return 0.0
    best = max_d
    for src, dst in ((ia, ib), (ib, ia)):
        bd = dst['aabb']
        td = dst['bvh']
        for v in src['samples']:
            dx = max(0.0, bd[0] - v.x, v.x - bd[1])
            if dx >= best:
                continue
            dy = max(0.0, bd[2] - v.y, v.y - bd[3])
            if dy >= best:
                continue
            dz = max(0.0, bd[4] - v.z, v.z - bd[5])
            if dz >= best or (dx * dx + dy * dy + dz * dz) >= best * best:
                continue
            hit = td.find_nearest(v, best)
            if hit[0] is not None and hit[3] < best:
                best = hit[3]
                if best <= 1e-4:
                    return best
    return best


def samples_to_islands_dist(sample_pts, target_islands, max_d=1e9):
    """Exact minimum surface distance from a subset of sample points (e.g. low_end/top) to target islands."""
    if not sample_pts or not target_islands:
        return 1e9, None
    xs = [v.x for v in sample_pts]
    ys = [v.y for v in sample_pts]
    zs = [v.z for v in sample_pts]
    s_aabb = (min(xs), max(xs), min(ys), max(ys), min(zs), max(zs))
    cands = [(aabb_dist_lb(s_aabb, isl['aabb']), isl) for isl in target_islands]
    cands.sort(key=lambda x: x[0])
    best, best_node = max_d, None
    for lb, isl in cands:
        if lb >= best:
            break
        bd = isl['aabb']
        td = isl['bvh']
        for v in sample_pts:
            dx = max(0.0, bd[0] - v.x, v.x - bd[1])
            if dx >= best:
                continue
            dy = max(0.0, bd[2] - v.y, v.y - bd[3])
            if dy >= best:
                continue
            dz = max(0.0, bd[4] - v.z, v.z - bd[5])
            if dz >= best or (dx * dx + dy * dy + dz * dz) >= best * best:
                continue
            hit = td.find_nearest(v, best)
            if hit[0] is not None and hit[3] < best:
                best = hit[3]
                best_node = isl['node']
                if best <= 1e-4:
                    return best, best_node
    return best, best_node


def band_surface_dist(nd_islands, sample_pts, z_lo, z_hi, target_islands, max_d=1e9):
    """Symmetric minimum distance between a Z-band [z_lo, z_hi] of nd_islands and target_islands.
    Checks BOTH sample_pts -> target BVH AND target samples -> nd BVH (accepting hits inside [z_lo, z_hi]),
    so a thin rope/rod touching the center of a flat top/bottom face is measured accurately."""
    best, best_node = samples_to_islands_dist(sample_pts, target_islands, max_d=max_d)
    if best <= 1e-4 or not nd_islands or not target_islands:
        return best, best_node
    for isl_a in nd_islands:
        ba = isl_a['aabb']
        if ba[5] < z_lo - 1e-4 or ba[4] > z_hi + 1e-4:
            continue
        ta = isl_a['bvh']
        cands = [(aabb_dist_lb(ba, isl_b['aabb']), isl_b) for isl_b in target_islands]
        cands.sort(key=lambda x: x[0])
        for lb, isl_b in cands:
            if lb >= best:
                break
            for v in isl_b['samples']:
                if v.z < z_lo - best or v.z > z_hi + best:
                    continue
                dx = max(0.0, ba[0] - v.x, v.x - ba[1])
                if dx >= best:
                    continue
                dy = max(0.0, ba[2] - v.y, v.y - ba[3])
                if dy >= best:
                    continue
                dz = max(0.0, ba[4] - v.z, v.z - ba[5])
                if dz >= best or (dx * dx + dy * dy + dz * dz) >= best * best:
                    continue
                hit = ta.find_nearest(v, best)
                if hit[0] is not None and hit[3] < best and (z_lo - 1e-4 <= hit[0].z <= z_hi + 1e-4):
                    best = hit[3]
                    best_node = isl_b['node']
                    if best <= 1e-4:
                        return best, best_node
    return best, best_node


def resolve_rule(node_name, spec):
    if not spec:
        return None
    rules = spec.get('rules', {})
    if node_name in rules:
        return rules[node_name]
    for pr in spec.get('prefix_rules', ()):
        if node_name.startswith(pr['prefix']):
            return pr
    return None


def load_spec_files(repo_root):
    spec_path = os.path.join(repo_root, 'spec', 'connectivity.json')
    exc_path = os.path.join(repo_root, 'spec', 'connectivity-exceptions.json')
    spec = json.load(open(spec_path)) if os.path.exists(spec_path) else None
    exc = {}
    if os.path.exists(exc_path):
        exc = json.load(open(exc_path)).get('exceptions', {})
    for ex_name, ex_reason in exc.items():
        if not isinstance(ex_reason, str) or not ex_reason.strip():
            raise ValueError(f'connectivity-exceptions.json[{ex_name!r}] must have a non-empty reason')
    return spec, exc


def evaluate_connectivity(obs, spec=None, exceptions=None, max_mm=10.0, known_file=None, glb_path=None):
    """Run Test 5 connectivity audit on Blender objects dict `obs`."""
    exceptions = dict(exceptions or {})
    for ex_name, ex_reason in exceptions.items():
        if not isinstance(ex_reason, str) or not ex_reason.strip():
            raise ValueError(f'connectivity exception {ex_name!r} must have a non-empty reason')

    anchors = set((spec or {}).get('anchors', ['part:ground', 'part:water']))
    thr = max_mm / 1000.0
    max_joint_mm = max_mm
    if spec:
        for r in list(spec.get('rules', {}).values()) + list(spec.get('prefix_rules', [])):
            if r.get('kind') == 'joint':
                max_joint_mm = max(max_joint_mm, float(r.get('joint_max_mm', max_mm)))
    search_r = max(0.05, max_joint_mm / 1000.0 + 0.01)

    islands = []
    node_rules = {}
    undeclared = set()
    for n in sorted(obs):
        ob = obs[n]
        if ob.type != 'MESH':
            continue
        lname = logical_name(ob)
        if lname in exceptions or n in exceptions:
            continue
        if (n.startswith('cloth:') or '__cloth:' in n) and not n.endswith(':vol'):
            continue
        r = resolve_rule(lname, spec)
        if r is None and lname not in anchors:
            undeclared.add(lname)
        else:
            node_rules[lname] = r
        islands.extend(extract_welded_islands(ob))

    n_isl = len(islands)
    by_node = defaultdict(list)
    for idx, isl in enumerate(islands):
        by_node[isl['node']].append(idx)

    # Spatial grid for fast neighbor discovery up to search_r
    cell = 0.50
    grid = defaultdict(list)
    huge_ids = []
    for idx, isl in enumerate(islands):
        a = isl['aabb']
        if (a[1] - a[0]) > 15.0 or (a[3] - a[2]) > 15.0 or (a[5] - a[4]) > 15.0:
            huge_ids.append(idx)
            continue
        x0, x1 = int(math.floor((a[0] - search_r) / cell)), int(math.floor((a[1] + search_r) / cell))
        y0, y1 = int(math.floor((a[2] - search_r) / cell)), int(math.floor((a[3] + search_r) / cell))
        z0, z1 = int(math.floor((a[4] - search_r) / cell)), int(math.floor((a[5] + search_r) / cell))
        for gx in range(x0, x1 + 1):
            for gy in range(y0, y1 + 1):
                for gz in range(z0, z1 + 1):
                    grid[(gx, gy, gz)].append(idx)

    adj = defaultdict(list)
    nearest_any = [(1e9, -1)] * n_isl
    checked = set()

    def _pair(i, j):
        if i == j:
            return
        if i > j:
            i, j = j, i
        if (i, j) in checked:
            return
        checked.add((i, j))
        d = island_surface_dist(islands[i], islands[j], search_r + 1e-4)
        if d < search_r - 1e-6:
            adj[i].append((j, d))
            adj[j].append((i, d))
            if d < nearest_any[i][0]:
                nearest_any[i] = (d, j)
            if d < nearest_any[j][0]:
                nearest_any[j] = (d, i)

    for clist in grid.values():
        m = len(clist)
        for p in range(m):
            ip = clist[p]
            for q in range(p + 1, m):
                jq = clist[q]
                if aabb_dist_lb(islands[ip]['aabb'], islands[jq]['aabb']) <= search_r:
                    _pair(ip, jq)
    for hi in huge_ids:
        for j in range(n_isl):
            if hi != j and aabb_dist_lb(islands[hi]['aabb'], islands[j]['aabb']) <= search_r:
                _pair(hi, j)

    # Exact global nearest neighbor for islands > search_r from everything
    for i in range(n_isl):
        if nearest_any[i][1] != -1:
            continue
        cands = [(aabb_dist_lb(islands[i]['aabb'], islands[j]['aabb']), j) for j in range(n_isl) if j != i]
        cands.sort()
        best_d, best_j = 1e9, -1
        for lb, j in cands:
            if lb >= best_d:
                break
            d = island_surface_dist(islands[i], islands[j], best_d)
            if d < best_d:
                best_d, best_j = d, j
        nearest_any[i] = (best_d, best_j)

    # Helper: allowed support threshold between island u and island v for support graph
    def _support_edge_thr(node_u, node_v):
        if node_u == node_v:
            return thr
        ru = node_rules.get(node_u)
        if ru is None:
            return thr  # undeclared fallback: any contact <= thr
        kind = ru.get('kind')
        if kind == 'anchor':
            return thr
        if kind == 'joint':
            sup = ru.get('supports', ())
            if node_v in sup:
                return float(ru.get('joint_max_mm', max_mm)) / 1000.0
            return None
        if kind == 'endpoints':
            sup = set(ru.get('low_supports', ())) | set(ru.get('high_supports', ()))
            return thr if node_v in sup else None
        sup = ru.get('supports', ())
        return thr if node_v in sup else None

    # 1. Direct island attachment check
    direct_detached = []
    for i in range(n_isl):
        nd = islands[i]['node']
        if nd in anchors:
            continue
        d, j = nearest_any[i]
        # Allow a single-island joint node to attach to its declared support within joint_max_mm
        allowed_thr = thr
        ru = node_rules.get(nd)
        if ru and ru.get('kind') == 'joint' and j >= 0 and islands[j]['node'] in ru.get('supports', ()):
            allowed_thr = float(ru.get('joint_max_mm', max_mm)) / 1000.0
        if d > allowed_thr:
            a = islands[i]['aabb']
            direct_detached.append({
                'node': nd,
                'island': islands[i]['idx'],
                'gap_mm': round(d * 1000.0, 1),
                'nearest_node': islands[j]['node'] if j >= 0 else None,
                'center': [round(0.5 * (a[0] + a[1]), 2), round(0.5 * (a[2] + a[3]), 2), round(0.5 * (a[4] + a[5]), 2)],
                'size': [round(a[1] - a[0], 2), round(a[3] - a[2], 2), round(a[5] - a[4], 2)],
            })
    direct_detached.sort(key=lambda x: -x['gap_mm'])

    # 2. Intended-support place checks per declared node
    support_violations = []
    moving_joints = []
    for nd in sorted(by_node):
        if nd in anchors:
            continue
        ru = node_rules.get(nd)
        if not ru or ru.get('kind') == 'anchor':
            continue
        kind = ru['kind']
        nd_isls = [islands[idx] for idx in by_node[nd]]
        all_pts = [p for isl in nd_isls for p in isl['samples']]
        if not all_pts:
            continue
        z_min = min(p.z for p in all_pts)
        z_max = max(p.z for p in all_pts)
        h_nd = max(0.01, z_max - z_min)

        def _target_isls(sup_names):
            out = []
            for sn in sup_names:
                for idx in by_node.get(sn, ()):
                    out.append(islands[idx])
            return out

        def _min_node_to_sups(sup_names, limit_m):
            t_isls = _target_isls(sup_names)
            best_d, best_sn = 1e9, None
            # Check precomputed close adjacency first (includes overlap=0.0!)
            sup_set = set(sup_names)
            for idx in by_node[nd]:
                for v, d in adj[idx]:
                    if islands[v]['node'] in sup_set and d < best_d:
                        best_d, best_sn = d, islands[v]['node']
            if best_d <= limit_m:
                return best_d, best_sn
            # Fallback full surface distance across all target islands
            for isl_a in nd_isls:
                cands = [(aabb_dist_lb(isl_a['aabb'], isl_b['aabb']), isl_b) for isl_b in t_isls]
                cands.sort(key=lambda x: x[0])
                for lb, isl_b in cands:
                    if lb >= best_d:
                        break
                    d = island_surface_dist(isl_a, isl_b, best_d)
                    if d < best_d:
                        best_d, best_sn = d, isl_b['node']
            return best_d, best_sn

        if kind == 'endpoints':
            band = max(0.15, 0.15 * h_nd)
            low_pts = [p for p in all_pts if p.z <= z_min + band]
            high_pts = [p for p in all_pts if p.z >= z_max - band]
            for end_lbl, pts_sub, zlo_b, zhi_b, sups in (
                ('low_end', low_pts, z_min - 1e-3, z_min + band, ru['low_supports']),
                ('high_end', high_pts, z_max - band, z_max + 1e-3, ru['high_supports']),
            ):
                d_end, sn = band_surface_dist(nd_isls, pts_sub, zlo_b, zhi_b, _target_isls(sups))
                # Also check direct overlap if an endpoint penetrates a ground/floor plane
                if d_end > thr:
                    for isl_a in nd_isls:
                        if isl_a['aabb'][4] <= z_min + band if end_lbl == 'low_end' else isl_a['aabb'][5] >= z_max - band:
                            for isl_b in _target_isls(sups):
                                if aabb_dist_lb(isl_a['aabb'], isl_b['aabb']) <= 1e-4 and len(isl_a['bvh'].overlap(isl_b['bvh'])) > 0:
                                    d_end, sn = 0.0, isl_b['node']
                                    break
                if d_end > thr:
                    support_violations.append({
                        'node': nd, 'kind': kind, 'where': end_lbl,
                        'expected_supports': list(sups), 'nearest_expected': sn,
                        'gap_mm': round(d_end * 1000.0, 1), 'limit_mm': max_mm,
                    })
        elif kind == 'rests_on':
            band = max(0.08, 0.12 * h_nd)
            bot_pts = [p for p in all_pts if p.z <= z_min + band]
            sups = ru['supports']
            d_bot, sn = band_surface_dist(nd_isls, bot_pts, z_min - 1e-3, z_min + band, _target_isls(sups))
            if d_bot > thr:
                # Check direct plane penetration at bottom (e.g. posts sunk into ground/water!)
                for isl_a in nd_isls:
                    if isl_a['aabb'][4] <= z_min + band:
                        for isl_b in _target_isls(sups):
                            if aabb_dist_lb(isl_a['aabb'], isl_b['aabb']) <= 1e-4 and len(isl_a['bvh'].overlap(isl_b['bvh'])) > 0:
                                d_bot, sn = 0.0, isl_b['node']
                                break
            if d_bot > thr:
                support_violations.append({
                    'node': nd, 'kind': kind, 'where': 'bottom',
                    'expected_supports': list(sups), 'nearest_expected': sn,
                    'gap_mm': round(d_bot * 1000.0, 1), 'limit_mm': max_mm,
                })
        elif kind == 'hangs_from':
            band = max(0.08, 0.12 * h_nd)
            top_pts = [p for p in all_pts if p.z >= z_max - band]
            sups = ru['supports']
            d_top, sn = band_surface_dist(nd_isls, top_pts, z_max - band, z_max + 1e-3, _target_isls(sups))
            if d_top > thr:
                support_violations.append({
                    'node': nd, 'kind': kind, 'where': 'top',
                    'expected_supports': list(sups), 'nearest_expected': sn,
                    'gap_mm': round(d_top * 1000.0, 1), 'limit_mm': max_mm,
                })
        elif kind == 'mounted_on':
            sups = ru['supports']
            d_m, sn = _min_node_to_sups(sups, thr)
            if d_m > thr:
                support_violations.append({
                    'node': nd, 'kind': kind, 'where': 'mount',
                    'expected_supports': list(sups), 'nearest_expected': sn,
                    'gap_mm': round(d_m * 1000.0, 1), 'limit_mm': max_mm,
                })
        elif kind == 'joint':
            sups = ru['supports']
            j_mm = float(ru.get('joint_max_mm', max_mm))
            d_j, sn = _min_node_to_sups(sups, j_mm / 1000.0)
            moving_joints.append({
                'node': nd, 'supports': list(sups), 'nearest_support': sn,
                'gap_mm': round(d_j * 1000.0, 1), 'limit_mm': j_mm,
                'ok': d_j <= j_mm / 1000.0, 'note': ru.get('note', ''),
            })
            if d_j > j_mm / 1000.0:
                support_violations.append({
                    'node': nd, 'kind': kind, 'where': 'joint',
                    'expected_supports': list(sups), 'nearest_expected': sn,
                    'gap_mm': round(d_j * 1000.0, 1), 'limit_mm': j_mm,
                })
    support_violations.sort(key=lambda x: -x['gap_mm'])

    # 3. Transitive grounding BFS from anchors through VALID support edges (u supports v OR same node)
    grounded = set()
    q = deque()
    for i, isl in enumerate(islands):
        if isl['node'] in anchors:
            grounded.add(i)
            q.append(i)
    while q:
        u = q.popleft()
        nu = islands[u]['node']
        for v, d in adj[u]:
            if v in grounded:
                continue
            nv = islands[v]['node']
            # v can be grounded by u if u is a declared support of v (or same node, or v is undeclared)
            ethr = _support_edge_thr(nv, nu)
            if ethr is not None and d <= ethr:
                grounded.add(v)
                q.append(v)

    unreached = [i for i in range(n_isl) if i not in grounded]
    cvis = set()
    clusters = []
    for i in unreached:
        if i in cvis:
            continue
        comp = []
        cq = deque([i])
        cvis.add(i)
        while cq:
            u = cq.popleft()
            comp.append(u)
            for v, d in adj[u]:
                if d <= thr and v not in grounded and v not in cvis:
                    cvis.add(v)
                    cq.append(v)
        comp_set = set(comp)
        best_ext_d, best_ext_node = 1e9, None
        for u in comp:
            for v, d in adj[u]:
                if v not in comp_set and d < best_ext_d:
                    best_ext_d, best_ext_node = d, islands[v]['node']
        if best_ext_node is None:
            for u in comp:
                cands = [(aabb_dist_lb(islands[u]['aabb'], islands[v]['aabb']), v)
                         for v in range(n_isl) if v not in comp_set]
                cands.sort()
                for lb, v in cands:
                    if lb >= best_ext_d:
                        break
                    d = island_surface_dist(islands[u], islands[v], best_ext_d)
                    if d < best_ext_d:
                        best_ext_d, best_ext_node = d, islands[v]['node']
        bbs = [islands[u]['aabb'] for u in comp]
        cbb = (min(b[0] for b in bbs), max(b[1] for b in bbs),
               min(b[2] for b in bbs), max(b[3] for b in bbs),
               min(b[4] for b in bbs), max(b[5] for b in bbs))
        clusters.append({
            'nodes': sorted(set(islands[u]['node'] for u in comp)),
            'n_islands': len(comp),
            'root_gap_mm': round(best_ext_d * 1000.0, 1),
            'nearest_external': best_ext_node,
            'center': [round(0.5 * (cbb[0] + cbb[1]), 2), round(0.5 * (cbb[2] + cbb[3]), 2), round(0.5 * (cbb[4] + cbb[5]), 2)],
            'size': [round(cbb[1] - cbb[0], 2), round(cbb[3] - cbb[2], 2), round(cbb[5] - cbb[4], 2)],
        })
    clusters.sort(key=lambda c: -c['root_gap_mm'])

    res = {
        'threshold_mm': max_mm,
        'total_islands': n_isl,
        'grounded_islands': len(grounded),
        'exceptions': exceptions,
        'undeclared_parts': sorted(undeclared),
        'direct_detached_count': len(direct_detached),
        'support_violation_count': len(support_violations),
        'floating_cluster_count': len(clusters),
        'moving_joints': moving_joints,
        'support_violations': support_violations,
        'direct_detached': direct_detached,
        'floating_clusters': clusters,
    }

    # Optional pack-pinned known-list ratchet
    ratchet = None
    if known_file:
        kd = json.load(open(known_file))
        if glb_path and kd.get('pack'):
            sha = hashlib.sha256(open(glb_path, 'rb').read()).hexdigest()
            if not sha.startswith(kd['pack']):
                raise ValueError(f'known-connectivity pack mismatch: file names {kd["pack"]}, GLB is {sha[:8]}')
        known_map = {}
        for item in kd.get('known', ()):
            known_map[(item['node'], item.get('where', 'cluster'))] = float(item['max_gap_mm'])
        cur = {}
        for sv in support_violations:
            k = (sv['node'], sv['where'])
            cur[k] = max(cur.get(k, 0.0), sv['gap_mm'])
        for cl in clusters:
            for nd in cl['nodes']:
                k = (nd, 'cluster')
                cur[k] = max(cur.get(k, 0.0), cl['root_gap_mm'])
        fresh, worse, resolved = [], [], []
        for k, g in sorted(cur.items()):
            if k not in known_map:
                fresh.append({'node': k[0], 'where': k[1], 'gap_mm': g})
            elif g > known_map[k] + 2.0:
                worse.append({'node': k[0], 'where': k[1], 'was_mm': known_map[k], 'now_mm': g})
        for k, g in sorted(known_map.items()):
            if k not in cur:
                resolved.append({'node': k[0], 'where': k[1], 'was_mm': g})
        ratchet = {'fresh': fresh, 'worse': worse, 'resolved': resolved, 'known_count': len(known_map)}
        res['ratchet'] = ratchet
        ok = (len(fresh) == 0 and len(worse) == 0)
    else:
        ok = (len(direct_detached) == 0 and len(support_violations) == 0 and len(clusters) == 0)

    return res, ok

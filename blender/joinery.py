"""Joinery & architectural carpentry gate (Test 6 of blender/check_mesh.py, beside Test 5).

Enforces four structural joinery invariants at rest (default threshold <= 5.0 mm):
  1. opening_4sides: Every door/window/hatch frame meets its surrounding opening/host on all 4 sides
     (top, bottom, left, right <= max_mm). Open swinging leaves (door-flat-2, door-flat-6) verify
     hinge-to-jamb contact <= max_mm, while all 3 stage-door casings (Flats 2, 4, 6) are checked on
     all 4 sides against part:weeg, part:thatch, part:stage, and jamb-to-lintel corners.
  2. lintel_bearing: Every horizontal beam/lintel bears on posts, walls, or masonry within <= max_mm
     at both ends (or across >= 2 well-separated bearing stations for cantilevered joists/spruits).
  3. board_ends: Every floor/stage plank, stair tread, ladder rung, and drying-rack shelf ends on a
     supporting joist, stringer, stile, post, or wall within <= max_mm at both ends.
  4. rail_to_posts: Every railing bar, fence rail, guardrail, handrail, gate bar, and barrier rope
     segment meets its posts/stiles/walls within <= max_mm at both ends.
"""
from collections import defaultdict
import math

from mathutils import Vector
from mathutils.bvhtree import BVHTree

from connectivity import extract_welded_islands, logical_name


STRUCTURAL_HOSTS = {
    'part:base', 'part:weeg', 'part:thatch', 'part:shed', 'part:red-room',
    'part:stage', 'part:floor-0', 'part:floor-1', 'part:floor-2', 'part:floor-3',
    'part:cap', 'part:cap-frame', 'part:drying-shed', 'part:curb',
    'part:kapperij-frame', 'part:spoorbalk', 'part:spruit', 'part:dock',
    'part:ground',
}
OPENING_PREFIXES = ('obj:window-', 'obj:door-', 'obj:hatch-')
OPEN_SWINGING_DOORS = {'obj:door-flat-2', 'obj:door-flat-6'}
# Doors that bundle an open inward-swinging leaf or exterior step beside the wall-mounted casing:
# filter to wall-mounted casing islands when testing 4-side frame-to-wall contact.
COMPOSITE_OPEN_DOORS = {'obj:door-shed-east-entry'}
BEAM_GROUPS = {
    'part:cap-frame', 'part:base', 'part:thatch', 'part:weeg', 'part:shed',
    'part:red-room', 'part:kapperij-frame', 'part:spoorbalk', 'part:spruit',
    'part:drying-shed',
}
BOARD_GROUPS = {
    'part:floor-0', 'part:floor-1', 'part:floor-2', 'part:floor-3',
    'part:stage', 'obj:ext-drying-shed-racks-1',
}
BOARD_PREFIXES = ('obj:stair-', 'obj:ladder-')
RAIL_GROUPS = {
    'part:runner-barrier', 'part:stage-gate', 'part:stage-gate-se',
    'obj:ext-east-yard-fence-1', 'obj:ext-north-door-picket-fence-1',
}
RAIL_PREFIXES = ('obj:railing-stage-', 'obj:drive-fence-', 'obj:guardrail-', 'obj:stair-', 'obj:ladder-')


def _aabb_expand(bb, pad):
    return (bb[0] - pad, bb[1] + pad, bb[2] - pad, bb[3] + pad, bb[4] - pad, bb[5] + pad)


def _aabb_overlap(a, b):
    return (a[0] <= b[1] and a[1] >= b[0] and
            a[2] <= b[3] and a[3] >= b[2] and
            a[4] <= b[5] and a[5] >= b[4])


def _aabb_center(bb):
    return [round(0.5 * (bb[0] + bb[1]), 2), round(0.5 * (bb[2] + bb[3]), 2), round(0.5 * (bb[4] + bb[5]), 2)]


def _aabb_size(bb):
    return [round(bb[1] - bb[0], 3), round(bb[3] - bb[2], 3), round(bb[5] - bb[4], 3)]


def _pca_axes(verts):
    """Return (centroid, (axis0, axis1, axis2), (span0, span1, span2)) sorted largest->smallest span."""
    n = len(verts)
    if n == 0:
        return Vector(), (Vector((1, 0, 0)), Vector((0, 1, 0)), Vector((0, 0, 1))), (0.0, 0.0, 0.0)
    cx = sum(v.x for v in verts) / n
    cy = sum(v.y for v in verts) / n
    cz = sum(v.z for v in verts) / n
    c = Vector((cx, cy, cz))
    # 3x3 symmetric covariance matrix via Jacobi iterations (no numpy dependency)
    m = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    for v in verts:
        dx, dy, dz = v.x - cx, v.y - cy, v.z - cz
        m[0][0] += dx * dx
        m[0][1] += dx * dy
        m[0][2] += dx * dz
        m[1][1] += dy * dy
        m[1][2] += dy * dz
        m[2][2] += dz * dz
    m[1][0], m[2][0], m[2][1] = m[0][1], m[0][2], m[1][2]
    eig = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    for _ in range(18):
        p, q, best = 0, 1, abs(m[0][1])
        for a, b in ((0, 2), (1, 2)):
            if abs(m[a][b]) > best:
                p, q, best = a, b, abs(m[a][b])
        if best < 1e-12:
            break
        diff = m[q][q] - m[p][p]
        tau = diff / (2.0 * m[p][q])
        t = (1.0 / (abs(tau) + math.hypot(1.0, tau))) * (1.0 if tau >= 0 else -1.0)
        cs = 1.0 / math.hypot(1.0, t)
        sn = t * cs
        mpq = m[p][q]
        m[p][p] -= t * mpq
        m[q][q] += t * mpq
        m[p][q] = m[q][p] = 0.0
        for r in range(3):
            if r != p and r != q:
                mrp, mrq = m[r][p], m[r][q]
                m[r][p] = m[p][r] = cs * mrp - sn * mrq
                m[r][q] = m[q][r] = sn * mrp + cs * mrq
        for r in range(3):
            ep, eq = eig[r][p], eig[r][q]
            eig[r][p] = cs * ep - sn * eq
            eig[r][q] = sn * ep + cs * eq
    axes_spans = []
    for k in range(3):
        ax = Vector((eig[0][k], eig[1][k], eig[2][k])).normalized()
        projs = [(v - c).dot(ax) for v in verts]
        axes_spans.append((max(projs) - min(projs), ax, min(projs), max(projs)))
    axes_spans.sort(key=lambda x: -x[0])
    return c, tuple(x[1] for x in axes_spans), tuple(x[0] for x in axes_spans)


def _min_dist_pts_to_candidates(pts, cand_indices, islands, cutoff_m):
    """Return (min_dist_m, nearest_node_name) from sample points to candidate island BVHs."""
    best_d = 1e9
    best_node = None
    if not pts:
        return best_d, best_node
    pxs = [p.x for p in pts]
    pys = [p.y for p in pts]
    pzs = [p.z for p in pts]
    pbb = (min(pxs) - cutoff_m, max(pxs) + cutoff_m,
           min(pys) - cutoff_m, max(pys) + cutoff_m,
           min(pzs) - cutoff_m, max(pzs) + cutoff_m)
    for j in cand_indices:
        isl = islands[j]
        if not _aabb_overlap(pbb, isl['aabb']):
            continue
        bvh = isl['bvh']
        for p in pts:
            _, _, _, d = bvh.find_nearest(p)
            if d is not None and d < best_d:
                best_d = d
                best_node = isl['node']
                if best_d <= 0.0005:
                    return best_d, best_node
    return best_d, best_node


def _group_matches(node, exact_set, prefixes=()):
    return node in exact_set or any(node.startswith(p) for p in prefixes)


def evaluate_joinery(mesh_objects, max_mm=5.0, report_cap=80):
    """Run all 4 joinery checks on mesh_objects at rest. Returns (report_dict, ok_bool)."""
    max_m = max_mm / 1000.0
    search_pad = max(0.15, max_m * 10.0)

    islands = []
    by_node = defaultdict(list)
    for ob in mesh_objects:
        for isl in extract_welded_islands(ob):
            idx = len(islands)
            islands.append(isl)
            by_node[isl['node']].append(idx)

    # Spatial grid for fast neighbor lookup (0.5 m cells)
    cell = 0.5
    grid = defaultdict(list)
    for idx, isl in enumerate(islands):
        bb = isl['aabb']
        ix0, ix1 = int(math.floor(bb[0] / cell)), int(math.floor(bb[1] / cell))
        iy0, iy1 = int(math.floor(bb[2] / cell)), int(math.floor(bb[3] / cell))
        iz0, iz1 = int(math.floor(bb[4] / cell)), int(math.floor(bb[5] / cell))
        for ix in range(ix0, ix1 + 1):
            for iy in range(iy0, iy1 + 1):
                for iz in range(iz0, iz1 + 1):
                    grid[(ix, iy, iz)].append(idx)

    def nearby_islands(bb, pad, exclude_idx=None, exclude_node=None, allowed_nodes=None):
        ebb = _aabb_expand(bb, pad)
        ix0, ix1 = int(math.floor(ebb[0] / cell)), int(math.floor(ebb[1] / cell))
        iy0, iy1 = int(math.floor(ebb[2] / cell)), int(math.floor(ebb[3] / cell))
        iz0, iz1 = int(math.floor(ebb[4] / cell)), int(math.floor(ebb[5] / cell))
        seen = set()
        out = []
        for ix in range(ix0, ix1 + 1):
            for iy in range(iy0, iy1 + 1):
                for iz in range(iz0, iz1 + 1):
                    for j in grid.get((ix, iy, iz), ()):
                        if j in seen or j == exclude_idx:
                            continue
                        seen.add(j)
                        jn = islands[j]['node']
                        if exclude_node is not None and jn == exclude_node:
                            continue
                        if allowed_nodes is not None and jn not in allowed_nodes:
                            continue
                        if _aabb_overlap(ebb, islands[j]['aabb']):
                            out.append(j)
        return out

    # Host nodes acceptable for doors/windows (structural walls/floors/frames + adjacent wall objects)
    host_nodes = set(STRUCTURAL_HOSTS)
    for n in by_node:
        if n.startswith(('obj:wall-', 'obj:stage-')) or (n.startswith('obj:door-') and n.endswith('-frame')):
            host_nodes.add(n)

    # ------------------------------------------------------------------
    # 1. Opening 4-side joinery: every window/door/hatch meets its host on top, bottom, left, right <= max_mm
    # ------------------------------------------------------------------
    opening_fails = []
    openings_checked = 0
    for node, idxs in sorted(by_node.items()):
        if not node.startswith(OPENING_PREFIXES):
            continue
        openings_checked += 1
        all_pts = []
        bb = [1e9, -1e9, 1e9, -1e9, 1e9, -1e9]
        use_idxs = idxs
        if node in COMPOSITE_OPEN_DOORS:
            # Exclude inward-swung open door leaf & exterior entry steps (which sit on part:ground, not wall),
            # keeping the wall-mounted doorframe jambs/lintel/reveal so all 4 sides of the casing are still checked <= max_mm!
            frame_idxs = []
            for idx in idxs:
                ibb = islands[idx]['aabb']
                if ibb[5] < 0.60:
                    continue  # exterior stair tread sitting on part:ground
                # Swung open leaf projects >0.6 m perpendicular to wall
                c_i, _, sp_i = _pca_axes(islands[idx]['samples'])
                if sp_i[0] > 1.0 and sp_i[1] > 0.65:
                    continue
                frame_idxs.append(idx)
            if frame_idxs:
                use_idxs = frame_idxs
        for idx in use_idxs:
            isl = islands[idx]
            all_pts.extend(isl['samples'])
            ibb = isl['aabb']
            bb[0], bb[1] = min(bb[0], ibb[0]), max(bb[1], ibb[1])
            bb[2], bb[3] = min(bb[2], ibb[2]), max(bb[3], ibb[3])
            bb[4], bb[5] = min(bb[4], ibb[4]), max(bb[5], ibb[5])
        bb_t = tuple(bb)
        # Find horizontal wall-tangent axis U: for vertical openings, cross Z with the thinnest axis (wall normal)
        # so exact-square openings (where the two in-plane PCA axes are degenerate at 45 deg!) never fall through to normal!
        c, axes, spans = _pca_axes(all_pts)
        u_ax = None
        if len(axes) == 3 and abs(axes[-1].z) < 0.55:
            n_h = Vector((axes[-1].x, axes[-1].y, 0.0))
            if n_h.length > 1e-4:
                n_h.normalize()
                u_ax = Vector((-n_h.y, n_h.x, 0.0)).normalized()
        if u_ax is None:
            for ax in axes:
                if abs(ax.z) < 0.45:
                    u_ax = Vector((ax.x, ax.y, 0.0)).normalized()
                    break
        if u_ax is None:
            u_ax = Vector((1.0, 0.0, 0.0))
        u_vals = [(p - c).dot(u_ax) for p in all_pts]
        u_lo, u_hi = min(u_vals), max(u_vals)
        z_lo, z_hi = bb_t[4], bb_t[5]
        band_u = min(0.05, max(0.015, 0.08 * (u_hi - u_lo)))
        band_z = min(0.05, max(0.015, 0.08 * (z_hi - z_lo)))

        cands = nearby_islands(bb_t, 0.25, exclude_node=node, allowed_nodes=host_nodes)
        if node in OPEN_SWINGING_DOORS:
            # Open swinging leaf: at least one vertical hinge edge (left or right) must meet the doorframe <= max_mm
            left_pts = [p for p, u in zip(all_pts, u_vals) if u <= u_lo + band_u]
            right_pts = [p for p, u in zip(all_pts, u_vals) if u >= u_hi - band_u]
            dl, nl = _min_dist_pts_to_candidates(left_pts, cands, islands, 0.25)
            dr, nr = _min_dist_pts_to_candidates(right_pts, cands, islands, 0.25)
            best_d, best_n = (dl, nl) if dl <= dr else (dr, nr)
            if best_d > max_m:
                opening_fails.append({
                    'node': node, 'kind': 'open_door_hinge', 'side': 'hinge',
                    'gap_mm': round(best_d * 1000.0, 1), 'nearest_host': best_n,
                    'center': _aabb_center(bb_t), 'size': _aabb_size(bb_t),
                })
            continue

        sides = {
            'top':    [p for p in all_pts if p.z >= z_hi - band_z],
            'bottom': [p for p in all_pts if p.z <= z_lo + band_z],
            'left':   [p for p, u in zip(all_pts, u_vals) if u <= u_lo + band_u],
            'right':  [p for p, u in zip(all_pts, u_vals) if u >= u_hi - band_u],
        }
        bad_sides = {}
        for sname, spts in sides.items():
            d, nn = _min_dist_pts_to_candidates(spts, cands, islands, 0.25)
            if d > max_m:
                bad_sides[sname] = {'gap_mm': round(d * 1000.0, 1), 'nearest_host': nn}
        if bad_sides:
            opening_fails.append({
                'node': node, 'kind': 'opening_4sides',
                'max_gap_mm': max(v['gap_mm'] for v in bad_sides.values()),
                'sides': bad_sides,
                'center': _aabb_center(bb_t), 'size': _aabb_size(bb_t),
            })

    # ------------------------------------------------------------------
    # Helper: check both ends of an elongated island along its major axis
    # ------------------------------------------------------------------
    def check_two_ends(idx, allow_cantilever=False, host_only=False):
        isl = islands[idx]
        pts = isl['samples']
        c, axes, spans = _pca_axes(pts)
        ax0 = axes[0]
        L = spans[0]
        if L < 0.15:
            return None
        projs = [(p - c).dot(ax0) for p in pts]
        p_lo, p_hi = min(projs), max(projs)
        end_band = min(0.06, max(0.015, 0.08 * L))
        pts_a = [p for p, pr in zip(pts, projs) if pr <= p_lo + end_band]
        pts_b = [p for p, pr in zip(pts, projs) if pr >= p_hi - end_band]
        cands = nearby_islands(isl['aabb'], search_pad, exclude_idx=idx,
                               allowed_nodes=host_nodes if host_only else None)
        da, na = _min_dist_pts_to_candidates(pts_a, cands, islands, search_pad)
        db, nb = _min_dist_pts_to_candidates(pts_b, cands, islands, search_pad)
        if da <= max_m and db <= max_m:
            return None
        if allow_cantilever:
            # Check if beam bears on >= 2 distinct support stations separated by >= 35% of its length
            supported_projs = []
            for p, pr in zip(pts, projs):
                d, _ = _min_dist_pts_to_candidates([p], cands, islands, max_m + 0.002)
                if d <= max_m:
                    supported_projs.append(pr)
            if supported_projs and (max(supported_projs) - min(supported_projs)) >= 0.35 * L:
                return None
        return {
            'node': isl['node'], 'island': isl['idx'],
            'length_m': round(L, 3),
            'end_a_mm': round(da * 1000.0, 1), 'end_a_nearest': na,
            'end_b_mm': round(db * 1000.0, 1), 'end_b_nearest': nb,
            'max_gap_mm': round(max(da, db) * 1000.0, 1),
            'center': _aabb_center(isl['aabb']), 'size': _aabb_size(isl['aabb']),
        }

    # ------------------------------------------------------------------
    # 2. Lintel & horizontal beam bearing
    # ------------------------------------------------------------------
    lintel_fails = []
    beams_checked = 0
    for node, idxs in sorted(by_node.items()):
        if node not in BEAM_GROUPS:
            continue
        for idx in idxs:
            isl = islands[idx]
            c, axes, spans = _pca_axes(isl['samples'])
            L, W, T = spans
            if L < 0.45 or W < 0.035 or (L / max(W, 1e-4)) < 3.0:
                continue  # skip thin decorative rods (e.g. 24 mm weathervane crossbar) & short cleats
            if abs(axes[0].z) > 0.25:
                continue  # vertical/steep post or rafter, not horizontal beam/lintel
            beams_checked += 1
            res = check_two_ends(idx, allow_cantilever=True)
            if res is not None:
                res['kind'] = 'lintel_bearing'
                lintel_fails.append(res)

    # ------------------------------------------------------------------
    # 3. Board / plank / tread / shelf end support
    # ------------------------------------------------------------------
    board_fails = []
    boards_checked = 0
    for node, idxs in sorted(by_node.items()):
        if not _group_matches(node, BOARD_GROUPS, BOARD_PREFIXES):
            continue
        for idx in idxs:
            isl = islands[idx]
            c, axes, spans = _pca_axes(isl['samples'])
            L, W, T = spans
            # Flat board/plank/tread/shelf: thin in one axis (<= 0.065 m), elongated (>= 0.30 m), non-rod (W >= 0.055 m)
            if T > 0.065 or L < 0.30 or W < 0.055:
                continue
            if abs(axes[0].z) > 0.35:
                continue  # vertical stile/stringer/post, not horizontal board/tread
            boards_checked += 1
            res = check_two_ends(idx, allow_cantilever=True)
            if res is not None:
                res['kind'] = 'board_ends'
                board_fails.append(res)

    # ------------------------------------------------------------------
    # 4. Rail / fence / guardrail / handrail / gate-bar / barrier-rope to posts
    # ------------------------------------------------------------------
    rail_fails = []
    rails_checked = 0
    for node, idxs in sorted(by_node.items()):
        if not _group_matches(node, RAIL_GROUPS, RAIL_PREFIXES):
            continue
        for idx in idxs:
            isl = islands[idx]
            c, axes, spans = _pca_axes(isl['samples'])
            L, W, T = spans
            if L < 0.20 or (L / max(W, 1e-4)) < 3.5:
                continue
            if abs(axes[0].z) > 0.85:
                continue  # vertical picket/post (base checked by Test 5); check horizontal & sloped rails
            rails_checked += 1
            res = check_two_ends(idx, allow_cantilever=False)
            if res is not None:
                res['kind'] = 'rail_to_posts'
                rail_fails.append(res)

    opening_fails.sort(key=lambda x: -x.get('max_gap_mm', x.get('gap_mm', 0)))
    lintel_fails.sort(key=lambda x: -x['max_gap_mm'])
    board_fails.sort(key=lambda x: -x['max_gap_mm'])
    rail_fails.sort(key=lambda x: -x['max_gap_mm'])

    total_fails = len(opening_fails) + len(lintel_fails) + len(board_fails) + len(rail_fails)
    report = {
        'threshold_mm': max_mm,
        'checked': {
            'openings': openings_checked,
            'beams': beams_checked,
            'boards': boards_checked,
            'rails': rails_checked,
        },
        'counts': {
            'opening_4sides': len(opening_fails),
            'lintel_bearing': len(lintel_fails),
            'board_ends': len(board_fails),
            'rail_to_posts': len(rail_fails),
            'total': total_fails,
        },
        'opening_4sides': opening_fails[:report_cap],
        'lintel_bearing': lintel_fails[:report_cap],
        'board_ends': board_fails[:report_cap],
        'rail_to_posts': rail_fails[:report_cap],
    }
    return report, total_fails == 0

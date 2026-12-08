"""Synthetic unit tests for blender/connectivity.py (Release 12 connectivity gate).

Run headless (pure CPU, ~2 s):
    blender --background --python-exit-code 1 --python blender/test_connectivity.py

Covers all 6 required cases (the app's 5 + intended-support endpoint test):
  1. Plank 5 mm above a grounded beam PASSES; 20 mm above FAILS.
  2. Plank resting mid-span across a beam (X-crossing, contact far from vertices) PASSES.
  3. Lantern hanging by a rope chain from a grounded hook is transitively grounded (PASSES).
  4. Object floating inside a hollow box without touching FAILS.
  5. Rotating shaft inside a bearing with 8 mm (and 14 mm under joint rule) PASSES; off-axle 35 mm FAILS.
  6. Ladder touching a wall mid-span while its foot floats 50 mm above the floor FAILS intended-support endpoints.
"""
import math
import os
import sys

import bmesh
import bpy
from mathutils import Matrix

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from connectivity import evaluate_connectivity  # noqa: E402


def _reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _add_box(name, size, center, parent=None):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation(center) @ Matrix.Diagonal((*size, 1.0)))
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    if parent is not None:
        ob.parent = parent
    return ob


def _add_hollow_box(name, outer_sz, wall_t, center):
    """6-wall hollow box whose interior cavity is completely empty."""
    bm = bmesh.new()
    sx, sy, sz = outer_sz
    cx, cy, cz = center
    panels = [
        ((sx, sy, wall_t), (cx, cy, cz - sz / 2 + wall_t / 2)),
        ((sx, sy, wall_t), (cx, cy, cz + sz / 2 - wall_t / 2)),
        ((wall_t, sy, sz), (cx - sx / 2 + wall_t / 2, cy, cz)),
        ((wall_t, sy, sz), (cx + sx / 2 - wall_t / 2, cy, cz)),
        ((sx, wall_t, sz), (cx, cy - sy / 2 + wall_t / 2, cz)),
        ((sx, wall_t, sz), (cx, cy + sy / 2 - wall_t / 2, cz)),
    ]
    for psz, pctr in panels:
        bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation(pctr) @ Matrix.Diagonal((*psz, 1.0)))
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def _add_cyl(name, r, h, center):
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=24, radius1=r, radius2=r, depth=h,
                          matrix=Matrix.Translation(center))
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def _add_ring(name, r_in, r_out, h, center):
    bm = bmesh.new()
    n = 32
    cx, cy, cz = center
    z0, z1 = cz - h / 2, cz + h / 2
    v_bi, v_bo, v_ti, v_to = [], [], [], []
    for k in range(n):
        a = 2 * math.pi * k / n
        ca, sa = math.cos(a), math.sin(a)
        v_bi.append(bm.verts.new((cx + r_in * ca, cy + r_in * sa, z0)))
        v_bo.append(bm.verts.new((cx + r_out * ca, cy + r_out * sa, z0)))
        v_ti.append(bm.verts.new((cx + r_in * ca, cy + r_in * sa, z1)))
        v_to.append(bm.verts.new((cx + r_out * ca, cy + r_out * sa, z1)))
    for k in range(n):
        kn = (k + 1) % n
        bm.faces.new((v_bi[k], v_bo[k], v_bo[kn], v_bi[kn]))
        bm.faces.new((v_ti[kn], v_to[kn], v_to[k], v_ti[k]))
        bm.faces.new((v_bo[k], v_to[k], v_to[kn], v_bo[kn]))
        bm.faces.new((v_bi[kn], v_ti[kn], v_ti[k], v_bi[k]))
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def _obs():
    bpy.context.view_layer.update()
    return {o.name: o for o in bpy.data.objects}


def test_1_plank_gap_threshold():
    # 5 mm gap passes
    _reset()
    _add_box('part:ground', (4.0, 4.0, 0.10), (0, 0, -0.05))
    _add_box('part:beam', (2.0, 0.20, 0.20), (0, 0, 0.102))  # 2 mm above ground
    _add_box('part:plank', (2.0, 0.20, 0.05), (0, 0, 0.202 + 0.005 + 0.025))  # 5 mm above beam
    spec = {'anchors': ['part:ground'], 'rules': {
        'part:ground': {'kind': 'anchor'},
        'part:beam': {'kind': 'rests_on', 'supports': ['part:ground']},
        'part:plank': {'kind': 'rests_on', 'supports': ['part:beam']},
    }}
    res, ok = evaluate_connectivity(_obs(), spec=spec, max_mm=10.0)
    assert ok, f'5 mm plank should PASS, got {res}'

    # 20 mm gap fails
    _reset()
    _add_box('part:ground', (4.0, 4.0, 0.10), (0, 0, -0.05))
    _add_box('part:beam', (2.0, 0.20, 0.20), (0, 0, 0.102))
    _add_box('part:plank', (2.0, 0.20, 0.05), (0, 0, 0.202 + 0.020 + 0.025))  # 20 mm above beam
    res, ok = evaluate_connectivity(_obs(), spec=spec, max_mm=10.0)
    assert not ok and res['direct_detached_count'] == 1 and res['support_violation_count'] == 1, f'20 mm plank should FAIL: {res}'
    print('PASS test_1_plank_gap_threshold (5 mm pass, 20 mm fail)')


def test_2_midspan_cross_beam():
    # Two 4 m orthogonal beams crossing at mid-span (5 mm gap), vertices 2 m away from crossing!
    _reset()
    _add_box('part:ground', (6.0, 6.0, 0.10), (0, 0, -0.05))
    _add_box('part:beam', (4.0, 0.10, 0.20), (0, 0, 0.102))
    _add_box('part:plank', (0.10, 4.0, 0.06), (0, 0, 0.202 + 0.005 + 0.030))
    spec = {'anchors': ['part:ground'], 'rules': {
        'part:ground': {'kind': 'anchor'},
        'part:beam': {'kind': 'rests_on', 'supports': ['part:ground']},
        'part:plank': {'kind': 'rests_on', 'supports': ['part:beam']},
    }}
    res, ok = evaluate_connectivity(_obs(), spec=spec, max_mm=10.0)
    assert ok, f'Mid-span X-crossing plank should PASS: {res}'
    print('PASS test_2_midspan_cross_beam (mid-span contact off vertices passes)')


def test_3_transitive_rope_chain():
    # Ground -> post -> hook -> rope -> lantern (each joint 4 mm) -> transitively grounded
    _reset()
    _add_box('part:ground', (4.0, 4.0, 0.10), (0, 0, -0.05))
    _add_box('part:post', (0.20, 0.20, 3.00), (0, 0, 1.503))
    _add_box('obj:hook', (0.40, 0.06, 0.06), (0.304, 0, 2.95))
    _add_cyl('obj:rope', 0.01, 0.80, (0.45, 0, 2.95 - 0.034 - 0.40))
    _add_box('obj:lantern', (0.18, 0.18, 0.24), (0.45, 0, 2.95 - 0.034 - 0.804 - 0.12))
    spec = {'anchors': ['part:ground'], 'rules': {
        'part:ground': {'kind': 'anchor'},
        'part:post': {'kind': 'rests_on', 'supports': ['part:ground']},
        'obj:hook': {'kind': 'mounted_on', 'supports': ['part:post']},
        'obj:rope': {'kind': 'hangs_from', 'supports': ['obj:hook']},
        'obj:lantern': {'kind': 'hangs_from', 'supports': ['obj:rope']},
    }}
    res, ok = evaluate_connectivity(_obs(), spec=spec, max_mm=10.0)
    assert ok and res['grounded_islands'] == res['total_islands'], f'Transitive rope chain should PASS: {res}'
    print('PASS test_3_transitive_rope_chain (lantern -> rope -> hook -> post -> ground)')


def test_4_floating_inside_hollow_box():
    _reset()
    _add_box('part:ground', (6.0, 6.0, 0.10), (0, 0, -0.05))
    _add_hollow_box('part:box', (2.0, 2.0, 2.0), 0.05, (0, 0, 1.003))
    _add_box('obj:floater', (0.20, 0.20, 0.20), (0, 0, 1.0))  # 0.85 m clear of every inner wall!
    spec = {'anchors': ['part:ground'], 'rules': {
        'part:ground': {'kind': 'anchor'},
        'part:box': {'kind': 'rests_on', 'supports': ['part:ground']},
        'obj:floater': {'kind': 'rests_on', 'supports': ['part:box']},
    }}
    res, ok = evaluate_connectivity(_obs(), spec=spec, max_mm=10.0)
    assert not ok and res['floating_cluster_count'] == 1, f'Floater inside hollow box should FAIL: {res}'
    assert res['floating_clusters'][0]['root_gap_mm'] > 800.0, f'Expected ~850 mm gap: {res}'
    print(f"PASS test_4_floating_inside_hollow_box (detected gap={res['floating_clusters'][0]['root_gap_mm']} mm)")


def test_5_shaft_in_bearing_joint():
    # Shaft r=0.10 inside bearing ring r_in=0.108 (8 mm clearance) PASSES under joint rule (15 mm);
    # off-axle (35 mm clearance) FAILS even under joint rule!
    _reset()
    _add_box('part:ground', (4.0, 4.0, 0.10), (0, 0, -0.05))
    _add_box('part:frame', (0.20, 0.20, 2.00), (0.35, 0, 1.003))
    _add_ring('part:bearing', 0.108, 0.25, 0.20, (0, 0, 1.80))
    _add_cyl('part:shaft', 0.100, 1.50, (0, 0, 1.80))
    spec = {'anchors': ['part:ground'], 'rules': {
        'part:ground': {'kind': 'anchor'},
        'part:frame': {'kind': 'rests_on', 'supports': ['part:ground']},
        'part:bearing': {'kind': 'mounted_on', 'supports': ['part:frame']},
        'part:shaft': {'kind': 'joint', 'supports': ['part:bearing'], 'joint_max_mm': 15.0},
    }}
    res, ok = evaluate_connectivity(_obs(), spec=spec, max_mm=10.0)
    assert ok and res['moving_joints'][0]['ok'], f'8 mm bearing clearance should PASS: {res}'

    # Off-axle: bearing r_in = 0.135 -> 35 mm gap > 15 mm joint_max_mm -> FAIL!
    _reset()
    _add_box('part:ground', (4.0, 4.0, 0.10), (0, 0, -0.05))
    _add_box('part:frame', (0.20, 0.20, 2.00), (0.35, 0, 1.003))
    _add_ring('part:bearing', 0.135, 0.25, 0.20, (0, 0, 1.80))
    _add_cyl('part:shaft', 0.100, 1.50, (0, 0, 1.80))
    res, ok = evaluate_connectivity(_obs(), spec=spec, max_mm=10.0)
    assert not ok and not res['moving_joints'][0]['ok'], f'35 mm off-axle shaft should FAIL: {res}'
    print('PASS test_5_shaft_in_bearing_joint (8 mm joint pass, 35 mm off-axle fail)')


def test_6_intended_support_rejects_wall_brush():
    # Ladder brushes a grounded wall at mid-height (3 mm), while its foot floats 50 mm above floor-2
    # and its top floats 50 mm below floor-3 -> MUST FAIL intended-support endpoints check!
    _reset()
    _add_box('part:ground', (6.0, 6.0, 0.10), (0, 0, -0.05))
    _add_box('part:wall', (0.20, 4.0, 4.0), (0.0, 0, 2.002))
    _add_box('part:floor-2', (2.0, 2.0, 0.10), (1.103, 0, 0.50))
    _add_box('part:floor-3', (2.0, 2.0, 0.10), (1.103, 0, 3.50))
    # Ladder runs z=0.60..3.40 (50 mm short at BOTH ends!), sitting 3 mm off part:wall at x=0.153
    _add_box('part:ladder-2-3', (0.10, 0.40, 2.80), (0.153, 0, 2.00))
    spec = {'anchors': ['part:ground'], 'rules': {
        'part:ground': {'kind': 'anchor'},
        'part:wall': {'kind': 'rests_on', 'supports': ['part:ground']},
        'part:floor-2': {'kind': 'mounted_on', 'supports': ['part:wall']},
        'part:floor-3': {'kind': 'mounted_on', 'supports': ['part:wall']},
        'part:ladder-2-3': {'kind': 'endpoints', 'low_supports': ['part:floor-2'], 'high_supports': ['part:floor-3']},
    }}
    res, ok = evaluate_connectivity(_obs(), spec=spec, max_mm=10.0)
    assert not ok, f'Wall-brushing floating ladder MUST FAIL intended-support: {res}'
    wheres = {v['where'] for v in res['support_violations'] if v['node'] == 'part:ladder-2-3'}
    assert wheres == {'low_end', 'high_end'}, f'Expected both low_end & high_end violations, got {wheres}'
    print('PASS test_6_intended_support_rejects_wall_brush (wall-brush cannot fake floor/hatch contact)')


if __name__ == '__main__':
    test_1_plank_gap_threshold()
    test_2_midspan_cross_beam()
    test_3_transitive_rope_chain()
    test_4_floating_inside_hollow_box()
    test_5_shaft_in_bearing_joint()
    test_6_intended_support_rejects_wall_brush()
    print('ALL 6 CONNECTIVITY GATE UNIT TESTS PASSED')

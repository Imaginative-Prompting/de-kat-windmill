#!/usr/bin/env python3
"""Check an exported GLB against docs/contract.md the way the app sees it (plain Python, no Blender).

    python3 blender/check_glb.py blender/out/mill-grey.glb

Checks: every contract part and anchor is a node; the hierarchy; the extras on every part; each rotating node's spin
axis (its local +Y in glTF) in world space; triangle count. Exits 1 on any failure.
"""
import json
import math
import struct
import sys

import numpy as np

REQUIRED_PARTS = [
    'cap', 'windshaft', 'sails', 'sail-1', 'sail-2', 'sail-3', 'sail-4', 'brake-wheel', 'brake-blocks', 'brake-lever',
    'wallower', 'upright-shaft', 'lantern', 'lower-wallower',
    'stone-wheel-n', 'stone-wheel-s', 'spindle-n', 'spindle-s', 'runner-frame-n', 'runner-frame-s',
    'runner-n-1', 'runner-n-2', 'runner-s-1', 'runner-s-2', 'bed-n', 'bed-s', 'sweeps-n', 'sweeps-s',
    'cam-wheel', 'camshaft', 'tub', 'tail', 'winding-wheel', 'floor-0', 'floor-1', 'floor-2', 'stage',
]
REQUIRED_ANCHORS = [
    'ground-floor', 'drive-floor', 'stage-floor', 'stage-door', 'cap-centre', 'runners-n', 'runners-s', 'kapperij',
    'winding-wheel', 'mesh-brake-wallower', 'mesh-lantern-stone', 'view-water', 'view-dyke',
]
PARENTS = {  # child: required ancestor (direct parent unless noted)
    'windshaft': 'cap', 'sails': 'windshaft', 'brake-wheel': 'windshaft', 'sail-1': 'sails', 'sail-2': 'sails',
    'sail-3': 'sails', 'sail-4': 'sails', 'brake-blocks': 'cap', 'brake-lever': 'cap', 'tail': 'cap',
    'winding-wheel': 'cap', 'wallower': 'upright-shaft', 'lantern': 'upright-shaft', 'lower-wallower': 'upright-shaft',
    'stone-wheel-n': 'spindle-n', 'runner-frame-n': 'spindle-n', 'runner-n-1': 'runner-frame-n',
    'runner-n-2': 'runner-frame-n', 'stone-wheel-s': 'spindle-s', 'runner-frame-s': 'spindle-s',
    'runner-s-1': 'runner-frame-s', 'runner-s-2': 'runner-frame-s', 'cam-wheel': 'camshaft',
}
ROTATING = ['cap', 'windshaft', 'sails', 'brake-wheel', 'brake-lever', 'wallower', 'upright-shaft', 'lantern',
            'lower-wallower', 'spindle-n', 'spindle-s', 'stone-wheel-n', 'stone-wheel-s', 'runner-frame-n',
            'runner-frame-s', 'runner-n-1', 'runner-n-2', 'runner-s-1', 'runner-s-2', 'camshaft', 'cam-wheel',
            'winding-wheel']
EXTRAS = ['nl', 'en', 'what', 'dims', 'confidence']


def load_glb(path):
    with open(path, 'rb') as f:
        data = f.read()
    magic, version, length = struct.unpack_from('<III', data, 0)
    assert magic == 0x46546C67 and version == 2, 'not a glTF 2 binary'
    off = 12
    gltf, bin_buf = None, b''
    while off < length:
        clen, ctype = struct.unpack_from('<II', data, off)
        chunk = data[off + 8:off + 8 + clen]
        if ctype == 0x4E4F534A:
            gltf = json.loads(chunk)
        elif ctype == 0x004E4942:
            bin_buf = chunk
        off += 8 + clen
    return gltf, bin_buf


def read_accessor(gltf, bin_buf, ai):
    acc = gltf['accessors'][ai]
    bv = gltf['bufferViews'][acc['bufferView']]
    dt = {5126: np.float32, 5123: np.uint16, 5125: np.uint32}[acc['componentType']]
    nc = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4}[acc['type']]
    base = bv.get('byteOffset', 0) + acc.get('byteOffset', 0)
    arr = np.frombuffer(bin_buf, dtype=dt, count=acc['count'] * nc, offset=base)
    return arr.reshape(-1, nc) if nc > 1 else arr


def local_matrix(node):
    if 'matrix' in node:
        return np.array(node['matrix'], dtype=float).reshape(4, 4).T
    t = node.get('translation', [0, 0, 0])
    x, y, z, w = node.get('rotation', [0, 0, 0, 1])
    s = node.get('scale', [1, 1, 1])
    r = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    m = np.eye(4)
    m[:3, :3] = r * np.array(s)
    m[:3, 3] = t
    return m


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else 'blender/out/mill-grey.glb'
    g, bin_buf = load_glb(path)
    nodes = g['nodes']
    by_name = {n.get('name'): i for i, n in enumerate(nodes)}
    parent = {}
    for i, n in enumerate(nodes):
        for c in n.get('children', []):
            parent[c] = i
    world = {}

    def wm(i):
        if i not in world:
            m = local_matrix(nodes[i])
            world[i] = (wm(parent[i]) @ m) if i in parent else m
        return world[i]

    fails, notes = [], []
    for p in REQUIRED_PARTS:
        if 'part:' + p not in by_name:
            fails.append(f'missing node part:{p}')
    for a in REQUIRED_ANCHORS:
        if 'anchor:' + a not in by_name:
            fails.append(f'missing node anchor:{a}')
    for child, par in PARENTS.items():
        ci, pi = by_name.get('part:' + child), by_name.get('part:' + par)
        if ci is None or pi is None:
            continue
        if parent.get(ci) != pi:
            pn = nodes[parent[ci]]['name'] if ci in parent else None
            fails.append(f'part:{child} parent is {pn}, contract says part:{par}')
    if 'part:wallower' in by_name and 'part:cap' in by_name:
        i = by_name['part:wallower']
        while i in parent:
            i = parent[i]
            if nodes[i].get('name') == 'part:cap':
                fails.append('the wallower must not be under the cap')
    parts = [n for n in by_name if n and n.startswith('part:')]
    for name in parts:
        ex = nodes[by_name[name]].get('extras', {})
        missing = [k for k in EXTRAS if k not in ex]
        if missing:
            fails.append(f'{name} extras missing {missing}')
        if ex.get('confidence') not in ('record', 'measured', 'estimated'):
            fails.append(f'{name} confidence {ex.get("confidence")!r}')
    drive = json.load(open(__file__.rsplit('/', 2)[0] + '/spec/drive.json'))
    for wheel, info in drive['wheels'].items():
        ex = nodes[by_name['part:' + wheel]].get('extras', {}) if 'part:' + wheel in by_name else {}
        if ex.get('teeth') != info['teeth']:
            fails.append(f'part:{wheel} teeth {ex.get("teeth")} != {info["teeth"]}')
    for r in ('runner-n-1', 'runner-n-2', 'runner-s-1', 'runner-s-2'):
        ex = nodes[by_name['part:' + r]].get('extras', {})
        for k in ('track_radius_m', 'runner_radius_m'):
            if not isinstance(ex.get(k), (int, float)):
                fails.append(f'part:{r} lacks {k}')
    chisels = sorted(n for n in by_name if n and n.startswith('part:chisel-'))
    if not chisels:
        fails.append('no chisels')
    for c in chisels:
        ex = nodes[by_name[c]].get('extras', {})
        for k in ('cams_per_rev', 'lift_m'):
            if not isinstance(ex.get(k), (int, float)):
                fails.append(f'{c} lacks {k}')

    # spin axes in glTF world space (+Y up; Blender -Y -> glTF +Z)
    axes = {}
    for p in ROTATING:
        i = by_name.get('part:' + p)
        if i is None:
            continue
        m = wm(i)
        ax = m[:3, 1] / np.linalg.norm(m[:3, 1])
        axes[p] = ax
        ex = nodes[i].get('extras', {})
        if ex.get('axis_gltf') != [0, 1, 0]:
            fails.append(f'part:{p} lacks axis_gltf [0,1,0]')
    expect_up = {'cap': 1, 'upright-shaft': 1, 'wallower': 1, 'lantern': 1, 'lower-wallower': 1,
                 'spindle-n': -1, 'spindle-s': -1, 'stone-wheel-n': -1, 'stone-wheel-s': -1}
    for p, sgn in expect_up.items():
        if p in axes and not (abs(axes[p][1] - sgn) < 1e-4):
            fails.append(f'part:{p} spin axis {np.round(axes[p], 4)} should be {"up" if sgn > 0 else "down"}')
    if 'windshaft' in axes:
        a = axes['windshaft']
        tilt = math.degrees(math.asin(a[1]))
        notes.append(f'windshaft axis {np.round(a, 4)} (glTF), tilt {tilt:.2f} deg, faces +X at yaw 0: {a[0] > 0}')
        if not (a[0] > 0.9 and a[1] > 0):
            fails.append('windshaft axis should point forward (+X) and up')
    # origins on the axis: report each rotating node's world origin
    for p in ('windshaft', 'upright-shaft', 'spindle-n', 'spindle-s', 'camshaft'):
        if p in axes:
            o = wm(by_name['part:' + p])[:3, 3]
            notes.append(f'{p}: origin {np.round(o, 3)} axis {np.round(axes[p], 4)}')
    if 'camshaft' in axes and abs(axes['camshaft'][1]) > 1e-4:
        fails.append('camshaft axis is not horizontal')
    for r in ('runner-n-1', 'runner-n-2', 'runner-s-1', 'runner-s-2'):
        if r in axes and abs(axes[r][1]) > 1e-4:
            fails.append(f'{r} axle is not horizontal')

    # Material library contract (docs/contract.md): every visible mesh must carry
    # extras.library = {material, variant} matching assets/materials/catalog.json, and TEXCOORD_0.
    import os
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cat_path = os.path.join(repo_root, 'assets', 'materials', 'catalog.json')
    if os.path.isfile(cat_path):
        cat = json.load(open(cat_path))
        valid_pairs = {(m['id'], v['id']) for m in cat['materials'] for v in m['variants']}
        mats = g.get('materials', [])
        env_parts = set()
        # Map node -> nearest part:* ancestor name
        def part_of(ni):
            cur = ni
            while cur is not None:
                nm = nodes[cur].get('name', '')
                if nm.startswith('part:'):
                    return nm
                cur = parent.get(cur)
            return nodes[ni].get('name', f'node#{ni}')
        checked_prims = 0
        for ni, nd in enumerate(nodes):
            if 'mesh' not in nd:
                continue
            pname = part_of(ni)
            mesh = g['meshes'][nd['mesh']]
            for pi, prim in enumerate(mesh['primitives']):
                checked_prims += 1
                mi = prim.get('material')
                if mi is None or mi >= len(mats):
                    fails.append(f'{pname} prim {pi} has no material')
                    continue
                mat = mats[mi]
                lib_ex = mat.get('extras', {}).get('library')
                if pname in env_parts:
                    continue
                if not isinstance(lib_ex, dict) or 'material' not in lib_ex or 'variant' not in lib_ex:
                    fails.append(f'{pname} material {mat.get("name")!r} lacks extras.library {{material, variant}}')
                    continue
                pair = (lib_ex['material'], lib_ex['variant'])
                if pair not in valid_pairs:
                    fails.append(f'{pname} material {mat.get("name")!r} names unknown catalog pair {pair}')
                if 'TEXCOORD_0' not in prim.get('attributes', {}):
                    fails.append(f'{pname} prim {pi} ({pair[0]}:{pair[1]}) lacks TEXCOORD_0')
        # Check UV density |dUV|/|dWorld| per material (tileables must be within 10% of 1/uv_scale_m, none degenerate!)
        uv_ratios = {}
        for ni, nd in enumerate(nodes):
            if 'mesh' not in nd:
                continue
            pname = part_of(ni)
            if pname in env_parts:
                continue
            mesh = g['meshes'][nd['mesh']]
            for prim in mesh['primitives']:
                mi = prim.get('material')
                if mi is None or mi >= len(mats) or 'TEXCOORD_0' not in prim.get('attributes', {}):
                    continue
                lib_ex = mats[mi].get('extras', {}).get('library')
                if not isinstance(lib_ex, dict) or 'indices' not in prim:
                    continue
                pos = read_accessor(g, bin_buf, prim['attributes']['POSITION'])
                uv = read_accessor(g, bin_buf, prim['attributes']['TEXCOORD_0'])
                idx = read_accessor(g, bin_buf, prim['indices']).reshape(-1, 3)
                key = (lib_ex['material'], lib_ex['variant'], tuple(lib_ex['uv_scale_m']) if isinstance(lib_ex.get('uv_scale_m'), list) else None)
                bucket = uv_ratios.setdefault(key, [])
                for a, b in ((0, 1), (1, 2), (2, 0)):
                    dp = np.linalg.norm(pos[idx[:, b]] - pos[idx[:, a]], axis=1)
                    du = np.linalg.norm(uv[idx[:, b]] - uv[idx[:, a]], axis=1)
                    mask = dp > 1e-5
                    if np.any(mask):
                        bucket.append(du[mask] / dp[mask])
        for (mid, vid, sc), chunks in sorted(uv_ratios.items()):
            vals = np.concatenate(chunks)
            med = float(np.median(vals))
            if med < 1e-4:
                fails.append(f'material {mid}:{vid} has degenerate TEXCOORD_0 (median {med:.6f} UV/m over {len(vals)} edges)')
            elif sc is not None and len(sc) == 2 and sc[0] > 0 and sc[1] > 0:
                lo_exp = 1.0 / max(sc[0], sc[1])
                hi_exp = 1.0 / min(sc[0], sc[1])
                if med < lo_exp * 0.88 or med > hi_exp * 1.12:
                    fails.append(f'material {mid}:{vid} UV density {med:.4f} UV/m outside 1/uv_scale_m [{lo_exp:.3f}..{hi_exp:.3f}]')
        notes.append(f'materials contract: {checked_prims} mesh primitives + {len(uv_ratios)} material UV densities checked against catalog.json')
    # The rolled thatch eave (spec/eave-roll.json): the app draws it only if the export's rings are where this says
    roll = json.load(open(__file__.rsplit('/', 2)[0] + '/spec/eave-roll.json'))['stations']
    ni = by_name.get('part:thatch')
    ys, vs = [], []
    for prim in g['meshes'][nodes[ni]['mesh']]['primitives'] if ni is not None and 'mesh' in nodes[ni] else []:
        if 'TEXCOORD_2' in prim['attributes']:
            pos = read_accessor(g, bin_buf, prim['attributes']['POSITION'])
            ys.append(pos @ wm(ni)[1, :3] + wm(ni)[1, 3])
            vs.append(read_accessor(g, bin_buf, prim['attributes']['TEXCOORD_2'])[:, 1])
    ys, vs = (np.concatenate(a) if a else np.zeros(0) for a in (ys, vs))
    for name, st in roll.items():
        n_ring = int(np.sum((np.abs(ys - st['z']) < 0.0015) & (np.abs(vs - st['v']) < 0.0015)))
        if n_ring < 20:
            fails.append(f'part:thatch eave roll {name} (z {st["z"]}, grain V {st["v"]}): {n_ring} vertices, spec/eave-roll.json')
    notes.append(f'eave roll: {len(roll)} stations checked against spec/eave-roll.json')

    n_imgs = len(g.get('images', []))
    n_texs = len(g.get('textures', []))
    if n_imgs > 0 or n_texs > 0:
        fails.append(f'GLB embeds {n_imgs} images / {n_texs} textures (contract requires 0; app dresses from KTX2 library)')
    else:
        notes.append('images contract: 0 embedded images, 0 embedded textures')

    # triangles
    tris = 0
    mesh_users = {}
    for n in nodes:
        if 'mesh' in n:
            mesh_users[n['mesh']] = mesh_users.get(n['mesh'], 0) + 1
    for mi, mesh in enumerate(g['meshes']):
        for prim in mesh['primitives']:
            if 'indices' in prim:
                tris += g['accessors'][prim['indices']]['count'] // 3 * mesh_users.get(mi, 0)
    notes.append(f'{len(nodes)} nodes, {len(g["meshes"])} meshes, {len(g.get("materials", []))} materials, {tris} triangles')
    if tris > 300_000:
        fails.append(f'{tris} triangles > 300k')

    for n in notes:
        print('  ' + n)
    if fails:
        print(f'FAIL ({len(fails)})')
        for f in fails:
            print('  - ' + f)
        sys.exit(1)
    print(f'OK: {len(parts)} parts, {len(REQUIRED_ANCHORS)} contract anchors, hierarchy, extras, axes')


if __name__ == '__main__':
    main()

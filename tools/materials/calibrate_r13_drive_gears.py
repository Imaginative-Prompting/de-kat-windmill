#!/usr/bin/env python3
"""Release 13 — the drive floor's great gears as filmed: chalk-grey and patchy, worn wood showing through, dark
wear towards the cog tips (`drive-projected/{cam-wheel, lower-wallower, upright-shaft, stone-wheel-n, stone-wheel-s,
lantern}` basecolours; used by those gears only).

Colours read light-independently on IMG_2052 f1113 against the white A4 sheet on the NNE wall (obj:drive-wall-a4-1,
taken as 0.80 reflectance), linear RGB: cam-wheel face 0.80/0.79/0.78, its cogs 0.55/0.49/0.43, the lower wallower's rim
0.40/0.35/0.31, its teeth 0.31/0.26/0.22, the upright shaft 0.36/0.30/0.23; a fence post (bare wood) 0.31/0.17/0.12.
The wheel faces are set a little under the measurement (they face a window, the sheet does not).

Every texel is coloured from the 3D point that uses it (geometry and UVMap from a built GLB): chalk lying on upward
faces, patches worn through to wood, grain, grime at the hub, cog pieces darkening towards their tips.  Where charts
overlap, cog pieces are drawn last (seen square-on, a cog covers the rim behind it).  Deterministic, and independent of
the textures already there, so it can be rerun after any change of the gears' mesh.

    python3 tools/materials/calibrate_r13_drive_gears.py [--glb blender/out/mill-grey.glb] [--check-only]   (from the lane)
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
import register_projected_catalog as reg  # noqa: E402

SIZE = 2048
MAT = 'drive-projected'
# variant: (node, horizontal wheel, colours in linear light, share of the surface worn through to wood)
GEARS = {
    'cam-wheel': ('part:cam-wheel', False, dict(body=(0.58, 0.565, 0.53), chalk=(0.72, 0.71, 0.68),
                  wood=(0.27, 0.205, 0.145), cog=(0.43, 0.32, 0.215), tip=(0.14, 0.095, 0.06)), 0.30),
    'lower-wallower': ('part:lower-wallower', True, dict(body=(0.38, 0.345, 0.30), chalk=(0.56, 0.54, 0.50),
                       wood=(0.19, 0.14, 0.095), cog=(0.28, 0.205, 0.135), tip=(0.10, 0.07, 0.045)), 0.45),
    'stone-wheel-n': ('part:stone-wheel-n', True, dict(body=(0.46, 0.44, 0.40), chalk=(0.64, 0.62, 0.58),
                      wood=(0.23, 0.175, 0.12), cog=(0.34, 0.25, 0.165), tip=(0.12, 0.084, 0.054)), 0.35),
    'stone-wheel-s': ('part:stone-wheel-s', True, dict(body=(0.46, 0.44, 0.40), chalk=(0.64, 0.62, 0.58),
                      wood=(0.23, 0.175, 0.12), cog=(0.34, 0.25, 0.165), tip=(0.12, 0.084, 0.054)), 0.35),
    'upright-shaft': ('part:upright-shaft', True, dict(body=(0.31, 0.265, 0.205), chalk=(0.50, 0.48, 0.43),
                      wood=(0.16, 0.115, 0.08), cog=(0.31, 0.265, 0.205), tip=(0.16, 0.115, 0.08)), 0.40),
    'lantern': ('part:lantern', True, dict(body=(0.34, 0.29, 0.23), chalk=(0.50, 0.48, 0.43),
                wood=(0.17, 0.125, 0.085), cog=(0.28, 0.23, 0.17), tip=(0.09, 0.068, 0.048)), 0.45),
}


def read_glb(path: Path) -> dict:
    """node name -> list of primitives {pos (model z-up, world), nrm, uv (TEXCOORD_0), tri, lib}"""
    b = path.read_bytes()
    n = struct.unpack('<I', b[12:16])[0]
    g = json.loads(b[20:20 + n])
    blob = b[28 + n:]
    types = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32, 5122: np.int16, 5120: np.int8}
    width = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4}

    def acc(i):
        a = g['accessors'][i]
        view = g['bufferViews'][a['bufferView']]
        dt, k = types[a['componentType']], width[a['type']]
        item = np.dtype(dt).itemsize * k
        stride = view.get('byteStride') or item
        start = view.get('byteOffset', 0) + a.get('byteOffset', 0)
        raw = np.frombuffer(blob, np.uint8, count=stride * (a['count'] - 1) + item, offset=start)
        rows = np.lib.stride_tricks.as_strided(raw, (a['count'], item), (stride, 1))
        out = np.ascontiguousarray(rows).view(dt).reshape(a['count'], k)
        return out.astype(np.float64) / np.iinfo(dt).max if a.get('normalized') else out

    def local(node):
        if 'matrix' in node:
            return np.array(node['matrix'], float).reshape(4, 4).T
        x, y, z, w = node.get('rotation', [0, 0, 0, 1])
        m = np.eye(4)
        m[:3, :3] = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                              [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                              [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]) * node.get('scale', [1, 1, 1])
        m[:3, 3] = node.get('translation', [0, 0, 0])
        return m

    parent = {c: i for i, nd in enumerate(g['nodes']) for c in nd.get('children', [])}
    out = {}
    for i, node in enumerate(g['nodes']):
        if 'mesh' not in node:
            continue
        m, k = local(node), i
        while k in parent:
            k = parent[k]
            m = local(g['nodes'][k]) @ m
        prims = []
        for p in g['meshes'][node['mesh']]['primitives']:
            mat = g['materials'][p['material']] if 'material' in p else {}
            lib = (mat.get('extras') or {}).get('library') or {}
            if lib.get('material') != MAT:
                continue
            pos = acc(p['attributes']['POSITION']).astype(float) @ m[:3, :3].T + m[:3, 3]
            nrm = acc(p['attributes']['NORMAL']).astype(float) @ np.linalg.inv(m[:3, :3])
            nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
            up = lambda v: np.c_[v[:, 0], -v[:, 2], v[:, 1]]                      # glTF y-up -> model z-up
            tri = acc(p['indices']).reshape(-1, 3).astype(np.int64) if 'indices' in p else np.arange(len(pos)).reshape(-1, 3)
            prims.append(dict(pos=up(pos), nrm=up(nrm), uv=acc(p['attributes']['TEXCOORD_0']).astype(float), tri=tri,
                              variant=lib.get('variant')))
        if prims:
            out[node.get('name', str(i))] = prims
    return out


def pieces(pos, tri):
    """connected piece of each triangle (corners welded)"""
    _, inv = np.unique(np.round(pos, 4), axis=0, return_inverse=True)
    t = inv.reshape(-1)[tri]
    parent = np.arange(t.max() + 1)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b, c in t:
        ra, rb = find(a), find(b)
        parent[rb] = ra
        parent[find(c)] = ra
    return np.unique(np.array([find(a) for a in t[:, 0]]), return_inverse=True)[1].reshape(-1)


def raster(uv, tri, order):
    """texel -> triangle and barycentrics; later in `order` wins"""
    tid = np.full((SIZE, SIZE), -1, np.int32)
    bary = np.zeros((SIZE, SIZE, 3), np.float32)
    corners = uv[tri] * SIZE - 0.5
    for k in order:
        a, b, c = corners[k]
        x0, y0 = np.floor(np.minimum(np.minimum(a, b), c) - 1).astype(int)
        x1, y1 = np.ceil(np.maximum(np.maximum(a, b), c) + 1).astype(int)
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, SIZE - 1), min(y1, SIZE - 1)
        det = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if x1 < x0 or y1 < y0 or abs(det) < 1e-9:
            continue
        xs, ys = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
        l1 = ((b[1] - c[1]) * (xs - c[0]) + (c[0] - b[0]) * (ys - c[1])) / det
        l2 = ((c[1] - a[1]) * (xs - c[0]) + (a[0] - c[0]) * (ys - c[1])) / det
        l3 = 1.0 - l1 - l2
        m = (l1 >= -0.002) & (l2 >= -0.002) & (l3 >= -0.002)
        tid[ys[m], xs[m]] = k
        bary[ys[m], xs[m]] = np.c_[l1[m], l2[m], l3[m]]
    return tid, bary


def noise(p, seed):
    """smooth value noise in 0..1 at points p (n, 3), one cell per unit"""
    i = np.floor(p).astype(np.int64)
    f = p - i
    f = f * f * (3.0 - 2.0 * f)
    total = 0.0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                h = ((i[:, 0] + dx) * 73856093 ^ (i[:, 1] + dy) * 19349663 ^ (i[:, 2] + dz) * 83492791 ^ seed * 2654435761)
                h = (h & 0xFFFFFFFF) * 2246822519 & 0xFFFFFFFF
                h = (h ^ (h >> 15)) * 3266489917 & 0xFFFFFFFF
                w = (f[:, 0] if dx else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1]) * (f[:, 2] if dz else 1 - f[:, 2])
                total = total + w * ((h ^ (h >> 16)) / 4294967295.0)
    return total


def fbm(p, seed, octaves=3):
    amp, tot, s = 0.0, 0.0, 1.0
    for o in range(octaves):
        tot = tot + s * noise(p * (2 ** o), seed + 17 * o)
        amp += s
        s *= 0.55
    return tot / amp


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def bake(variant: str, prim: dict) -> np.ndarray:
    node, horizontal, col, worn = GEARS[variant]
    pos, nrm, uv, tri = prim['pos'], prim['nrm'], prim['uv'], prim['tri']
    centre = (pos.min(0) + pos.max(0)) / 2
    if horizontal:
        axis = np.array([0.0, 0.0, 1.0])
    else:
        axis = np.linalg.eigh(np.cov((pos - centre).T))[1][:, 0]            # the thin direction of the wheel
    radius = lambda q: np.linalg.norm((q - centre) - np.outer((q - centre) @ axis, axis), axis=1)
    reach = radius(pos).max()
    comp = pieces(pos, tri)
    n_piece = comp.max() + 1
    cog = np.zeros(len(tri), bool)
    tip = np.zeros(len(pos))                                                # 0 at a cog's root .. 1 at its free end
    jitter = np.ones(len(tri))
    rng = np.random.default_rng(1313)
    for k in range(n_piece):
        faces = np.nonzero(comp == k)[0]
        verts = np.unique(tri[faces])
        q = pos[verts]
        if np.ptp(q, axis=0).max() >= 0.3 or radius(q).mean() < 0.7 * reach or variant == 'upright-shaft':
            continue
        cog[faces] = True
        jitter[faces] = rng.uniform(0.76, 1.18)
        along = (q - centre) @ axis
        if abs(along.mean()) > 0.09:                                        # a peg standing out of the face
            out = along * np.sign(along.mean())
        else:                                                               # a cog standing out of the rim
            out = radius(q)
        tip[verts] = (out - out.min()) / max(np.ptp(out), 1e-6)
    shaft = variant == 'upright-shaft'
    if shaft:                                                               # its chart runs off 0..1 and repeats
        shift = [np.array((du, dv), float) for du in (-1, 0, 1) for dv in (-1, 0, 1)]
        base = len(tri)
        uv_all = np.concatenate([uv + s for s in shift])
        tri_all = np.concatenate([tri + len(uv) * i for i in range(len(shift))])
        tid, bary = raster(uv_all, tri_all, range(len(tri_all)))
        tid = np.where(tid >= 0, tid % base, -1)
    else:
        order = np.concatenate([np.nonzero(~cog)[0], np.nonzero(cog)[0]])
        tid, bary = raster(uv, tri, order)
    used = tid >= 0
    t, w = tid[used], bary[used].astype(float)
    at = lambda attr: (attr[tri[t]] * (w[:, :, None] if attr.ndim == 2 else w)).sum(1)
    p = at(pos)
    normal = at(nrm)
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)
    rel = p - centre
    c = {k: np.array(v) for k, v in col.items()}
    mix = lambda a, b, f: a + (b - a) * f[:, None]
    base = np.tile(c['body'], (len(p), 1))
    # patches worn through to the wood, largest first
    patch = fbm(rel * 3.2, 5)
    thresh = np.quantile(patch, 1.0 - worn)
    base = mix(base, c['wood'], 0.75 * smooth(thresh - 0.05, thresh + 0.07, patch))
    # chalk lies on what faces up; the upright wheel and the shaft are dusted in drifts, the shaft most near the floor
    if variant == 'cam-wheel':
        dust = 0.55 * smooth(0.42, 0.72, fbm(rel * 1.7, 11))
    elif shaft:
        dust = 0.22 * smooth(6.6, 5.3, p[:, 2]) * (0.5 + fbm(rel * 4.0, 11)) + 0.16 * smooth(0.55, 0.8, fbm(rel * 2.0, 23))
    else:
        dust = smooth(0.25, 0.95, normal[:, 2]) * (0.45 + 0.75 * fbm(rel * 2.4, 11))
    base = mix(base, c['chalk'], np.clip(dust, 0, 0.9))
    # cogs: their own wood, darkening to the worn tips
    is_cog = cog[t]
    if is_cog.any():
        k = at(tip)[is_cog]
        wear = smooth(0.28, 0.88, k + 0.45 * (fbm(rel[is_cog] * 22.0, 31) - 0.5))
        face = mix(np.tile(c['cog'], (is_cog.sum(), 1)), c['tip'], wear)
        face = mix(face, c['chalk'], 0.35 * np.clip(dust[is_cog], 0, 1) * (1 - wear))
        base[is_cog] = face * jitter[t][is_cog][:, None]
    if variant == 'lantern':                                                # tallow and wear where the staves are driven
        band = np.exp(-((p[:, 2] - centre[2]) / 0.16) ** 2) * (radius(p) > 0.5 * reach)
        base = mix(base, c['tip'], 0.75 * band * (0.6 + 0.8 * fbm(rel * 9.0, 41)))
    if not shaft:                                                           # grime round the hub
        base *= (1.0 - 0.28 * smooth(0.34, 0.10, radius(p) / reach))[:, None]
    # grain and mottle
    grain_axes = np.array([34.0, 34.0, 2.2]) if shaft else np.array([2.2, 34.0, 34.0])
    base *= (1.0 + 0.30 * (noise(rel * grain_axes, 53) - 0.5))[:, None]
    base *= (1.0 + 0.34 * (fbm(rel * 13.0, 61) - 0.5))[:, None]
    img = np.zeros((SIZE, SIZE, 3))
    img[used] = np.clip(base, 0.0, 0.95)
    # fill the gutters from the nearest texel in use
    near = distance_transform_edt(~used, return_distances=False, return_indices=True)
    img = img[near[0], near[1]]
    srgb = np.where(img <= 0.0031308, 12.92 * img, 1.055 * np.power(np.maximum(img, 1e-9), 1 / 2.4) - 0.055)
    return np.clip(srgb, 0.0, 1.0).astype(np.float32)


def write(variant: str, srgb: np.ndarray, files: dict, phone_res: int) -> dict:
    """the PNGs and the four KTX2 tiers, in the library's own profiles; returns the sizes for library.json"""
    p2 = ROOT / files['png_2k']['basecolor']
    p1 = ROOT / files['png_1k']['basecolor']
    p2.parent.mkdir(parents=True, exist_ok=True)
    big = Image.fromarray((srgb * 255.0 + 0.5).astype(np.uint8), 'RGB')
    big.save(p2)
    big.resize((1024, 1024), Image.Resampling.LANCZOS).save(p1)
    out = {'k2': ROOT / files['ktx2_2k']['basecolor'], 'k1': ROOT / files['ktx2_1k']['basecolor'],
           'phone': ROOT / files['ktx2_phone']['basecolor'], 'preview': ROOT / files['ktx2_preview']['basecolor']}
    reg.encode_ktx2(p1, out['k1'], 'desktop_color')
    reg.encode_ktx2(p2, out['k2'], 'phone_color')
    with tempfile.TemporaryDirectory(prefix='r13_gears_') as tmp:
        for key, res, mode in (('phone', phone_res, 'phone_color'), ('preview', 128, 'preview_color')):
            png = Path(tmp) / f'{variant}_{key}.png'
            Image.fromarray((reg.box_downscale_srgb(srgb, res) * 255.0 + 0.5).astype(np.uint8), 'RGB').save(png)
            reg.encode_ktx2(png, out[key], mode)
    return {str(p.relative_to(ROOT / 'app/public')): p.stat().st_size for p in out.values()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--glb', type=Path, default=ROOT / 'blender/out/mill-grey.glb')
    ap.add_argument('--check-only', type=Path, help='write PNG previews here and change nothing')
    a = ap.parse_args()
    meshes = read_glb(a.glb)
    mat_path = ROOT / f'assets/materials/{MAT}/material.json'
    mat = json.loads(mat_path.read_text())
    variants = {v['id']: v for v in mat['variants']}
    sizes, done = {}, {}
    for variant, (node, *_) in GEARS.items():
        prims = [p for p in meshes.get(node, []) if p['variant'] == variant]
        if len(prims) != 1:
            raise SystemExit(f'{node}: expected one {MAT}/{variant} primitive, found {len(prims)}')
        srgb = bake(variant, prims[0])
        med = np.median(srgb.reshape(-1, 3), axis=0)
        done[variant] = reg.to_hex(med)
        print(f'{variant}: median {done[variant]}', flush=True)
        if a.check_only:
            a.check_only.mkdir(parents=True, exist_ok=True)
            Image.fromarray((srgb * 255 + 0.5).astype(np.uint8), 'RGB').resize((512, 512), Image.Resampling.LANCZOS).save(
                a.check_only / f'{variant}.png')
            continue
        files = variants[variant]['files']
        sizes.update(write(variant, srgb, files, int(files['ktx2_phone']['resolution'])))
    if a.check_only:
        return
    note = {'method': 'Gear basecolours re-baked from the gear meshes: chalk-grey with patches worn to wood, cog tips dark; '
                      'colours read against the white A4 sheet on IMG_2052 f1113 (calibrate_r13_drive_gears.py).',
            'median_srgb_hex': done}
    cat_path = ROOT / 'assets/materials/catalog.json'
    cat = json.loads(cat_path.read_text())
    for entry in [mat] + [m for m in cat['materials'] if m['id'] == MAT]:
        entry.setdefault('footage_provenance', {})['release13_gear_wear'] = note
        for v in entry['variants']:
            if v['id'] in done:
                v['achieved_median_srgb_hex'] = v['target_srgb_hex'] = done[v['id']]
    mat_path.write_text(json.dumps(mat, indent=2) + '\n')
    cat_path.write_text(json.dumps(cat, indent=2) + '\n')
    lib_path = ROOT / 'app/public/textures/library.json'
    if lib_path.exists():
        lib = json.loads(lib_path.read_text())
        lib.setdefault('sizes', {}).update(sizes)
        lib_path.write_text(json.dumps(lib, separators=(',', ':')) + '\n')
    (ROOT / 'local').mkdir(exist_ok=True)
    (ROOT / 'local/r13-gear-textures.json').write_text(json.dumps({'sizes': sizes, 'median': done}, indent=1) + '\n')
    print(f'wrote {len(sizes)} KTX2 files; library.json sizes updated')


if __name__ == '__main__':
    main()

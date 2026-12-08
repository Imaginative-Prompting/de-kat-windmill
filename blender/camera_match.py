"""Camera-match De Kat's GLB to the exterior photos (IMG_2058, IMG_2065, IMG_2068)
and render wireframe overlays into review/model/match-*.png.

Two modes:
  1. Pure Python solve (no Blender / no GPU needed):
       python3 blender/camera_match.py --solve [--save-cameras blender/out/match_cameras.json]
  2. Blender wireframe overlay render:
       blender -b --factory-startup -P blender/camera_match.py -- \\
           --glb blender/out/mill-grey.glb --out-dir review/model [--only 2058,2065,2068]
"""
import argparse
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PHOTOS_DIR = os.path.join(ROOT, 'data', 'capture-2026-11-30')
DIMS_PATH = os.path.join(HERE, 'dimensions.json')


def load_dims():
    with open(DIMS_PATH) as f:
        return {k: v['value'] for k, v in json.load(f)['dims'].items()}


def rot_z_mat(ang):
    import numpy as np
    c, s = math.cos(ang), math.sin(ang)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def cam_R_from_ypr(yaw_deg, pitch_deg, roll_deg):
    """World-to-camera rotation matrix matching Blender camera (-Z forward, +Y up, +X right).
    yaw_deg: compass bearing of optical axis (0 = +Y north, 90 = +X east).
    pitch_deg: elevation angle (+ = looking up).
    roll_deg: camera roll (+ = clockwise around optical axis).
    """
    import numpy as np
    yb = math.radians(yaw_deg)
    pt = math.radians(pitch_deg)
    rl = math.radians(roll_deg)
    # forward unit vector in world
    fwd = np.array([math.sin(yb) * math.cos(pt), math.cos(yb) * math.cos(pt), math.sin(pt)])
    world_up = np.array([0.0, 0.0, 1.0])
    right0 = np.cross(fwd, world_up)
    right0 /= np.linalg.norm(right0)
    up0 = np.cross(right0, fwd)
    # apply roll around fwd
    c, s = math.cos(rl), math.sin(rl)
    right = c * right0 + s * up0
    up = -s * right0 + c * up0
    # Blender camera basis rows: [right; up; -fwd]
    return np.vstack([right, up, -fwd])


def project_points(pts_w, cam_pos, R_wc, f_mm, W=4032, H=3024):
    import numpy as np
    fx = f_mm * (W / 36.0)
    rel = pts_w - cam_pos[None, :]
    pc = rel @ R_wc.T  # camera coords: +X right, +Y up, -Z forward
    z = -pc[:, 2]
    u = W * 0.5 + fx * (pc[:, 0] / z)
    v = H * 0.5 - fx * (pc[:, 1] / z)
    return np.stack([u, v], axis=-1), z


def build_landmarks(V):
    """Named 3D landmarks derived purely from record + measured (3D BAG / AHN) dimensions."""
    import numpy as np
    fp = V['shed.footprint']
    dfp = V['drying_shed.footprint']
    brg = math.radians(V['shed.long_axis_bearing_deg'])
    ax = np.array([math.sin(brg), math.cos(brg)])
    nn = np.array([-ax[1], ax[0]])
    if nn[0] < 0:
        nn = -nn
    ro = V['shed.ridge_offset']
    ridge = V['shed.ridge_z']
    ew = V['shed.eaves_wsw_z']
    ee = V['shed.eaves_ene_z']
    dz_e = V['drying_shed.eaves_z']
    dz_r = V['drying_shed.ridge_z']
    z_st = V['octagon.stage_z']
    rot = math.radians(V['octagon.rotation_deg'])
    rc = V['stage.outer_corner_r']

    # South gable ridge peak: s = max s of shed footprint, o = ro
    s_hi = max(p[0] * ax[0] + p[1] * ax[1] for p in fp)
    s_lo = min(p[0] * ax[0] + p[1] * ax[1] for p in fp)
    sp_xy = ax * s_hi + nn * ro

    # Drying shed 4 corners & 2 gable peaks
    c4 = [np.array(dfp[0]), np.array(dfp[2]), np.array(dfp[3]), np.array(dfp[5])]
    # c4[0]=NW, c4[1]=NE, c4[2]=SE, c4[3]=SW
    gn = 0.5 * (c4[0] + c4[1])
    gs = 0.5 * (c4[2] + c4[3])

    # Stage 8 outer corners
    st_c = {}
    for i in range(8):
        a = rot + i * math.pi / 4 + math.pi / 8
        st_c[f'stage_c{i}'] = np.array([rc * math.cos(a), rc * math.sin(a), z_st])

    pts = {
        # Shed footprint corners (ground z=0 and eaves)
        'shed_NE_base': np.array([fp[0][0], fp[0][1], 0.0]),
        'shed_NE_eave': np.array([fp[0][0], fp[0][1], ee]),
        'shed_SE_base': np.array([fp[1][0], fp[1][1], 0.0]),
        'shed_SE_eave': np.array([fp[1][0], fp[1][1], ee]),
        'shed_SW_base': np.array([fp[4][0], fp[4][1], 0.0]),
        'shed_SW_eave': np.array([fp[4][0], fp[4][1], ew]),
        'shed_NW_base': np.array([fp[8][0], fp[8][1], 0.0]),
        'shed_NW_eave': np.array([fp[8][0], fp[8][1], ew]),
        'shed_S_peak': np.array([sp_xy[0], sp_xy[1], ridge]),
        # Drying shed
        'dry_NW_eave': np.array([c4[0][0], c4[0][1], dz_e]),
        'dry_NE_eave': np.array([c4[1][0], c4[1][1], dz_e]),
        'dry_SE_eave': np.array([c4[2][0], c4[2][1], dz_e]),
        'dry_SW_eave': np.array([c4[3][0], c4[3][1], dz_e]),
        'dry_N_peak': np.array([gn[0], gn[1], dz_r]),
        'dry_S_peak': np.array([gs[0], gs[1], dz_r]),
        # Cap top (AHN measured)
        'cap_top': np.array([0.0, 0.0, V['cap.top_z']]),
    }
    pts.update(st_c)
    return pts


def sail_points(V, cap_yaw_deg, sail_roll_deg):
    """3D positions of the sail hub and 4 stock tips (at span/2) for a given cap yaw & sail roll."""
    import numpy as np
    tau = math.radians(V['windshaft.tilt_deg'])
    d = np.array([math.cos(tau), 0.0, math.sin(tau)])
    nup = np.array([-math.sin(tau), 0.0, math.cos(tau)])
    left = np.cross(d, nup)  # Wait: in build_mill.py frame(H, d, (0,0,1)) -> X=nup, Y=cross(Z,X)=cross(d,nup), Z=d
    # Let's match build_mill.py exact frame(H, d, (0,0,1)):
    # geom.frame(origin, z_axis, x_hint): z = z_axis.normalized(); x = (x_hint - (x_hint.z)*z).normalized(); y = z.cross(x)
    x_ax = nup.copy()
    y_ax = np.cross(d, x_ax)  # = (0, 1, 0)
    A0 = np.array([0.0, 0.0, V['windshaft.z_at_axis']])
    s_hub = V['windshaft.hub_x'] / math.cos(tau)
    H_cap = A0 + d * s_hub
    R_span = V['sails.span'] / 2.0
    gap = V['sails.stock_gap']

    Rz = rot_z_mat(math.radians(cap_yaw_deg))
    roll = math.radians(sail_roll_deg)

    out = {'hub': Rz @ H_cap}
    for k in range(4):
        a = roll + k * math.pi / 2.0
        zs = -gap / 2.0 if k % 2 == 0 else gap / 2.0
        p_cap = H_cap + d * zs + (math.cos(a) * x_ax + math.sin(a) * y_ax) * R_span
        out[f'tip_{k}'] = Rz @ p_cap
    return out


# Photo observations: 2D pixel coords (u, v) in full-res 4032x3024 images.
# Only solid structural anchors are used to solve camera poses; model-check features are evaluated afterwards.
PHOTO_SPECS = {
    '2058': {
        'file': 'IMG_2058.jpeg',
        'init_pos': [21.3, 51.3, 1.8],
        'init_ypr': [202.5, 9.5, 0.0],
        'init_f': 48.0,
        'init_cap_yaw': -102.0,
        'init_sail_roll': -17.0,
        'obs': [
            ('shed_SE_eave', 100, 2545, 1.2),
            ('shed_SE_base', 100, 2770, 0.8),
            ('shed_NE_eave', 1620, 2510, 1.5),
            ('shed_NW_base', 2865, 2780, 1.2),
            ('shed_S_peak', 960, 2005, 1.5),
        ],
        'sail_obs': [
            ('tip_1', 2995, 760, 1.2),
            ('tip_3', 965, 1215, 1.2),
        ],
        'stage_v': [(0.0, 7.6, 7.10, 1965, 1.0)],
    },
    '2065': {
        'file': 'IMG_2065.jpeg',
        'init_pos': [14.0, -76.9, 1.5],
        'init_ypr': [349.7, 7.0, 0.0],
        'init_f': 48.0,
        'init_cap_yaw': -101.0,
        'init_sail_roll': 30.0,
        'obs': [
            ('shed_SE_eave', 2910, 2160, 1.5),
            ('shed_SE_base', 2910, 2360, 1.0),
            ('shed_SW_eave', 1545, 2075, 1.5),
            ('shed_S_peak', 2110, 1630, 2.0),
            ('dry_S_peak', 1140, 2015, 1.5),
            ('dry_SE_eave', 1365, 2190, 1.2),
            ('dry_SW_eave', 925, 2195, 1.2),
            ('dry_NW_eave', 815, 2190, 1.0),
        ],
        'sail_obs': [
            ('hub', 1625, 1020, 0.6),
            ('tip_0', 1305, 445, 1.5),
            ('tip_1', 925, 1445, 1.5),
            ('tip_2', 1965, 1615, 1.5),
            ('tip_3', 2270, 580, 1.5),
        ],
        'stage_v': [(-5.4, -5.8, 7.10, 1840, 1.0)],
    },
    '2068': {
        'file': 'IMG_2068.jpeg',
        'init_pos': [-52.9, -171.0, 1.8],
        'init_ypr': [17.2, 4.0, 0.0],
        'init_f': 120.0,
        'init_cap_yaw': -101.0,
        'init_sail_roll': 45.0,
        'obs': [
            ('shed_S_peak', 3650, 1580, 2.0),
            ('shed_SW_eave', 3235, 2005, 1.5),
            ('shed_NW_base', 2070, 2235, 1.2),
            ('dry_S_peak', 3080, 1975, 1.5),
            ('dry_N_peak', 2595, 1935, 1.5),
            ('dry_NW_eave', 2495, 2050, 1.2),
            ('dry_SW_eave', 2960, 2100, 1.2),
            ('dry_SE_eave', 3200, 2095, 1.2),
        ],
        'sail_obs': [
            ('hub', 2695, 815, 0.6),
            ('tip_0', 2040, 260, 1.5),
            ('tip_1', 2135, 1455, 1.5),
            ('tip_2', 3360, 1360, 1.5),
            ('tip_3', 3255, 195, 1.5),
        ],
        'stage_v': [(-5.4, -5.8, 7.10, 1685, 1.0)],
    },
}


def solve_one(key, V, verbose=True):
    import numpy as np
    from scipy.optimize import least_squares
    spec = PHOTO_SPECS[key]
    lm = build_landmarks(V)

    x0 = np.array(
        spec['init_pos'] + spec['init_ypr'] + [spec['init_f'], spec['init_cap_yaw'], spec['init_sail_roll']],
        dtype=float
    )
    lo = np.array([x0[0]-18, x0[1]-18, 1.0, x0[3]-25, -5, -2.5, x0[6]*0.85, -135, -180])
    hi = np.array([x0[0]+18, x0[1]+18, 2.4, x0[3]+25, 25,  2.5, x0[6]*1.15,  -75,  180])

    static_pts = np.array([lm[name] for name, _, _, _ in spec['obs']])
    static_uv = np.array([[u, v] for _, u, v, _ in spec['obs']])
    static_w = np.array([w for _, _, _, w in spec['obs']])

    sail_names = [name for name, _, _, _ in spec['sail_obs']]
    sail_uv = np.array([[u, v] for _, u, v, _ in spec['sail_obs']])
    sail_w = np.array([w for _, _, _, w in spec['sail_obs']])
    stage_v = spec.get('stage_v', [])

    def residuals(p):
        pos = p[0:3]
        R = cam_R_from_ypr(p[3], p[4], p[5])
        f_mm = p[6]
        cap_yaw, sail_roll = p[7], p[8]
        uv1, _ = project_points(static_pts, pos, R, f_mm)
        r1 = ((uv1 - static_uv) * static_w[:, None]).ravel()

        sp = sail_points(V, cap_yaw, sail_roll)
        spts = np.array([sp[n] for n in sail_names])
        uv2, _ = project_points(spts, pos, R, f_mm)
        r2 = ((uv2 - sail_uv) * sail_w[:, None]).ravel()
        r3 = [((project_points(np.array([[x, y, z]]), pos, R, f_mm)[0][0, 1] - vo) * w) for x, y, z, vo, w in stage_v]
        r_reg = np.array([(p[2] - spec['init_pos'][2]) * 25.0, (f_mm - spec['init_f']) * 2.0, p[5] * 20.0])
        return np.concatenate([r1, r2, r3, r_reg])

    res = least_squares(residuals, x0, bounds=(lo, hi), loss='soft_l1', f_scale=15.0, max_nfev=4000)
    p = res.x
    pos = p[0:3]
    R = cam_R_from_ypr(p[3], p[4], p[5])
    uv1, _ = project_points(static_pts, pos, R, p[6])
    sp = sail_points(V, p[7], p[8])
    uv2, _ = project_points(np.array([sp[n] for n in sail_names]), pos, R, p[6])

    e1 = np.linalg.norm(uv1 - static_uv, axis=1)
    e2 = np.linalg.norm(uv2 - sail_uv, axis=1)
    all_e = np.concatenate([e1, e2])

    if verbose:
        print(f"=== IMG_{key} ===")
        print(f"  pos=({pos[0]:+.2f}, {pos[1]:+.2f}, {pos[2]:+.2f}) m  "
              f"ypr=({p[3]:.2f}, {p[4]:.2f}, {p[5]:.2f}) deg  f={p[6]:.2f} mm (36mm H)")
        print(f"  cap_yaw={p[7]:.2f} deg (sails face {(90-p[7])%360:.1f} deg compass)  sail_roll={p[8]:.2f} deg")
        print(f"  RMS err = {math.sqrt(float(np.mean(all_e**2))):.1f} px, median = {float(np.median(all_e)):.1f} px, max = {float(np.max(all_e)):.1f} px")
        for (name, u, v, _), (pu, pv), err in zip(spec['obs'], uv1, e1):
            print(f"    {name:14s}: obs=({u:6.0f},{v:6.0f}) proj=({pu:6.1f},{pv:6.1f}) err={err:5.1f} px  du={pu-u:+5.1f} dv={pv-v:+5.1f}")
        for (name, u, v, _), (pu, pv), err in zip(spec['sail_obs'], uv2, e2):
            print(f"    {name:14s}: obs=({u:6.0f},{v:6.0f}) proj=({pu:6.1f},{pv:6.1f}) err={err:5.1f} px  du={pu-u:+5.1f} dv={pv-v:+5.1f}")

    return {
        'key': key,
        'file': spec['file'],
        'pos': [float(x) for x in pos],
        'ypr': [float(p[3]), float(p[4]), float(p[5])],
        'f_mm': float(p[6]),
        'cap_yaw_deg': float(p[7]),
        'sail_roll_deg': float(p[8]),
        'rms_px': float(math.sqrt(float(np.mean(all_e**2)))),
    }


def render_overlays_blender(glb_path, out_dir, cameras, only=None):
    import bpy
    from mathutils import Matrix

    os.makedirs(out_dir, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=glb_path)
    sc = bpy.context.scene
    sc.render.engine = 'BLENDER_WORKBENCH'
    sc.render.film_transparent = True
    sc.render.image_settings.file_format = 'PNG'
    sc.render.image_settings.color_mode = 'RGBA'
    sc.view_settings.view_transform = 'Standard'

    RW, RH = 2016, 1512
    sc.render.resolution_x, sc.render.resolution_y = RW, RH
    sc.render.resolution_percentage = 100

    HIDE = {'part:ground', 'part:water'}
    cap_obj = bpy.data.objects.get('part:cap')
    ws_obj = bpy.data.objects.get('part:windshaft')
    cap_rest = cap_obj.matrix_basis.copy()
    ws_rest = ws_obj.matrix_basis.copy()

    wire_mat_build = bpy.data.materials.new('wire_build')
    wire_mat_build.diffuse_color = (0.0, 1.0, 0.9, 1.0)  # cyan: shed, stage, base, drying shed
    wire_mat_mill = bpy.data.materials.new('wire_mill')
    wire_mat_mill.diffuse_color = (1.0, 0.2, 0.8, 1.0)   # magenta: cap, thatch, weeg, tail, winding wheel
    wire_mat_sail = bpy.data.materials.new('wire_sail')
    wire_mat_sail.diffuse_color = (1.0, 0.9, 0.0, 1.0)   # yellow: sails, windshaft

    sh = sc.display.shading
    sh.light = 'FLAT'
    sh.color_type = 'MATERIAL'

    EXT_KEEP = {
        'part:cap', 'part:tail', 'part:winding-wheel', 'part:windshaft',
        'part:sail-1', 'part:sail-2', 'part:sail-3', 'part:sail-4',
        'part:thatch', 'part:weeg', 'part:base', 'part:stage',
        'part:shed', 'part:drying-shed', 'part:quay', 'part:dock', 'part:crane', 'part:curb',
    }
    wire_mods = []
    for o in bpy.data.objects:
        if o.type != 'MESH':
            continue
        if o.name in HIDE or o.name not in EXT_KEEP:
            o.hide_render = True
            continue
        o.hide_render = False
        o.data.materials.clear()
        if o.name.startswith('part:sail') or o.name in ('part:windshaft',):
            o.data.materials.append(wire_mat_sail)
        elif o.name in ('part:cap', 'part:tail', 'part:winding-wheel', 'part:thatch', 'part:weeg', 'part:curb'):
            o.data.materials.append(wire_mat_mill)
        else:
            o.data.materials.append(wire_mat_build)
        m = o.modifiers.new('Wire', 'WIREFRAME')
        m.thickness = 0.045
        m.use_replace = True
        m.use_even_offset = False
        m.use_relative_offset = False
        wire_mods.append((o, m))

    cam_data = bpy.data.cameras.new('match_cam')
    cam_data.sensor_fit = 'HORIZONTAL'
    cam_data.sensor_width = 36.0
    cam_data.clip_start = 0.5
    cam_data.clip_end = 1000.0
    cam = bpy.data.objects.new('match_cam', cam_data)
    sc.collection.objects.link(cam)
    sc.camera = cam

    for key, c in cameras.items():
        if only and key not in only:
            continue
        dist = math.hypot(c['pos'][0], c['pos'][1])
        thick = max(0.03, 0.045 * (dist / 65.0) * (48.0 / c['f_mm']))
        for _, m in wire_mods:
            m.thickness = thick

        cap_obj.matrix_basis = cap_rest @ Matrix.Rotation(math.radians(c['cap_yaw_deg']), 4, 'Z')
        ws_obj.matrix_basis = ws_rest @ Matrix.Rotation(math.radians(c['sail_roll_deg']), 4, 'Z')

        R_wc = cam_R_from_ypr(*c['ypr'])
        R_cw = R_wc.T
        M_cam = Matrix((
            (R_cw[0, 0], R_cw[0, 1], R_cw[0, 2], c['pos'][0]),
            (R_cw[1, 0], R_cw[1, 1], R_cw[1, 2], c['pos'][1]),
            (R_cw[2, 0], R_cw[2, 1], R_cw[2, 2], c['pos'][2]),
            (0.0, 0.0, 0.0, 1.0),
        ))
        cam.matrix_world = M_cam
        cam_data.lens = c['f_mm']
        bpy.context.view_layer.update()

        tmp_png = os.path.join(out_dir, f'_wire_{key}.png')
        sc.render.filepath = tmp_png
        bpy.ops.render.render(write_still=True)
        print(f'WIRE {tmp_png} (thick={thick:.3f} m)')


def composite_overlays(out_dir, cameras, suffix='', only=None):
    import numpy as np
    from PIL import Image, ImageDraw
    RW, RH = 2016, 1512
    for key, c in cameras.items():
        if only and key not in only:
            continue
        tmp_png = os.path.join(out_dir, f'_wire_{key}.png')
        photo = Image.open(os.path.join(PHOTOS_DIR, c['file'])).convert('RGBA').resize((RW, RH), Image.LANCZOS)
        wire = Image.open(tmp_png).convert('RGBA')
        p_arr = np.asarray(photo, dtype=np.float32)
        p_arr[..., :3] *= 0.85
        w_arr = np.asarray(wire, dtype=np.float32)
        alpha = (w_arr[..., 3:4] / 255.0) * 0.92
        comp = p_arr[..., :3] * (1.0 - alpha) + w_arr[..., :3] * alpha
        im_out = Image.fromarray(np.clip(comp, 0, 255).astype(np.uint8))
        dr = ImageDraw.Draw(im_out)
        lbl = (f"IMG_{key}  pos=({c['pos'][0]:+.1f},{c['pos'][1]:+.1f},{c['pos'][2]:+.1f})m  "
               f"f={c['f_mm']:.1f}mm  cap_yaw={c['cap_yaw_deg']:.1f}deg  roll={c['sail_roll_deg']:.1f}deg  "
               f"RMS={c['rms_px']:.1f}px  [cyan:build magenta:mill yellow:sails]")
        dr.rectangle([10, 10, 1400, 36], fill=(0, 0, 0))
        dr.text((18, 16), lbl, fill=(255, 255, 255))
        out_path = os.path.join(out_dir, f'match-{key}{suffix}.png')
        im_out.save(out_path)
        os.remove(tmp_png)
        print(f'OVERLAY {out_path}')


def main():
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else sys.argv[1:]
    ap = argparse.ArgumentParser()
    ap.add_argument('--solve', action='store_true')
    ap.add_argument('--composite', action='store_true')
    ap.add_argument('--suffix', default='')
    ap.add_argument('--save-cameras', default=None)
    ap.add_argument('--cameras', default=None)
    ap.add_argument('--glb', default=None)
    ap.add_argument('--out-dir', default=None)
    ap.add_argument('--only', default=None)
    a = ap.parse_args(argv)
    only = set(a.only.split(',')) if a.only else None

    V = load_dims()
    if a.cameras:
        with open(a.cameras) as f:
            cams = json.load(f)
    else:
        cams = {}
        for k in ('2058', '2065', '2068'):
            if only and k not in only:
                continue
            cams[k] = solve_one(k, V, verbose=True)
        if a.save_cameras:
            os.makedirs(os.path.dirname(os.path.abspath(a.save_cameras)), exist_ok=True)
            with open(a.save_cameras, 'w') as f:
                json.dump(cams, f, indent=2)

    if a.glb:
        if not a.out_dir:
            sys.exit('--out-dir required with --glb')
        render_overlays_blender(a.glb, a.out_dir, cams, only=only)
    if a.composite:
        if not a.out_dir:
            sys.exit('--out-dir required with --composite')
        composite_overlays(a.out_dir, cams, suffix=a.suffix, only=only)


if __name__ == '__main__':
    main()

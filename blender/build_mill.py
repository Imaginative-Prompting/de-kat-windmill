"""Build De Kat's grey mill from blender/dimensions.json and export it as one GLB.

Run headless:
    blender -b --factory-startup -P blender/build_mill.py -- --out blender/out/mill-grey.glb

Writes the GLB, a .blend beside it (inspection only) and a JSON report (part list, triangle count, layout numbers).
Frame, names, pivots and extras follow docs/contract.md; the gear train follows spec/drive.json.
"""
import argparse
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import bpy  # noqa: E402
from mathutils import Matrix, Vector  # noqa: E402
from mathutils.geometry import intersect_ray_tri  # noqa: E402

from mill import drive_wall as DW, entry as ENT, gears as G, v4  # noqa: E402
from mill import walk2_ground as W2  # noqa: E402
from mill.shell import C8, MITRE_GAP, T8, Shell  # noqa: E402
from mill.geom import (MeshBuilder, TAU, convex_chord, corner_r, flat_r, frame, grain_uvs,  # noqa: E402
                       interval_subtract, materials, octagon, rot_z, signed_area, translate)
from props import hood_shape as HS, klem_shape as KS  # noqa: E402

ROOT = os.path.dirname(HERE)
DRIVE = os.path.join(ROOT, 'spec', 'drive.json')


# ---------------------------------------------------------------------------------------------- inputs

def parse_args():
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', required=True, help='the GLB to write; must be inside blender/out/')
    ap.add_argument('--dims', default=os.path.join(HERE, 'dimensions.json'))
    ap.add_argument('--materials', choices=('grey', 'pbr'), default='grey',
                    help='grey = flat grey-mill palette (default); pbr = the material library PBR library + box UVs')
    ap.add_argument('--tex-res', choices=('1k', '2k'), default='1k',
                    help='texture resolution for --materials pbr (default 1k)')
    ap.add_argument('--set', action='append', default=[], metavar='KEY=JSON',
                    help='override one dimension for an experiment (the output must then be under blender/out/exp/)')
    a = ap.parse_args(argv)
    out = os.path.abspath(a.out)
    if not out.startswith(os.path.join(HERE, 'out') + os.sep) or not out.endswith('.glb'):
        sys.exit(f'refusing to write {out}: --out must be a .glb inside blender/out/')
    if a.set and not out.startswith(os.path.join(HERE, 'out', 'exp') + os.sep):
        sys.exit('refusing: --set experiments must write under blender/out/exp/, never over the real export')
    a.out = out
    return a


def bvec(bearing_deg):
    """Horizontal unit vector for a compass bearing (0 = north = +Y, 90 = east = +X)."""
    r = math.radians(bearing_deg)
    return Vector((math.sin(r), math.cos(r), 0.0))


def lerp(a, b, t):
    return a + (b - a) * t


def point_in_polygon(p, poly):
    x, y = p[0], p[1]
    inside = False
    for i in range(len(poly)):
        (x0, y0), (x1, y1) = poly[i], poly[(i + 1) % len(poly)]
        if (y0 > y) != (y1 > y) and x < (x1 - x0) * (y - y0) / (y1 - y0) + x0:
            inside = not inside
    return inside


def profile_r(profile, z):
    """Corner radius of the thatch's outer surface at height z (linear between the profile's points)."""
    for (z0, r0), (z1, r1) in zip(profile, profile[1:]):
        if z0 <= z <= z1:
            return lerp(r0, r1, (z - z0) / (z1 - z0))
    return profile[0][1] if z < profile[0][0] else profile[-1][1]


# ---------------------------------------------------------------------------------------------- scene

PART_INFO = {
    # id: (Dutch, English, what it does)
    'cap': ('kap', 'cap', 'The thatched cap; it turns on the curb to face the sails into the wind and carries the windshaft.'),
    'windshaft': ('bovenas', 'windshaft', 'Cast-iron shaft (1909) that carries the sails and the brake wheel.'),
    'sails': ('gevlucht', 'sails', 'Four sails on two steel stocks, 21.80 m tip to tip.'),
    'sail-1': ('roede (binnenroede)', 'sail 1', 'Sail on the inner stock; at rest it points up.'),
    'sail-2': ('roede (buitenroede)', 'sail 2', 'Sail on the outer stock.'),
    'sail-3': ('roede (binnenroede)', 'sail 3', 'Sail on the inner stock.'),
    'sail-4': ('roede (buitenroede)', 'sail 4', 'Sail on the outer stock.'),
    'brake-wheel': ('bovenwiel', 'brake wheel', '65 cogs on its rear face drive the wallower; the brake grips its rim.'),
    'brake-blocks': ('vangstukken', 'brake blocks', 'Three wooden blocks round the brake wheel rim (strut brake).'),
    'brake-lever': ('vangbalk', 'brake lever', 'Its weight holds the brake on; lifting it by the rope releases the brake. Positive angle lifts it.'),
    'wallower': ('bovenbonkelaar', 'wallower', '32 cogs; turns the upright shaft from the brake wheel.'),
    'upright-shaft': ('koningsspil', 'upright shaft', 'Carries the drive from the cap down to the drive floor.'),
    'lantern': ('steenschijfloop', 'stone lantern pinion', '15 iron staves; drives both stone wheels.'),
    'lower-wallower': ('onderbonkelaar', 'lower wallower', '21 cogs pointing down; drives the cam wheel of the chopping tub.'),
    'stone-wheel-n': ('steenwiel (noord)', 'stone wheel, north pair', '80 cogs; turns the north pair\'s spindle.'),
    'stone-wheel-s': ('steenwiel (zuid)', 'stone wheel, south pair', '80 cogs; turns the south pair\'s spindle.'),
    'spindle-n': ('steenspil (noord)', 'stone spindle, north pair', '7.5 m vertical shaft that carries the north runners round their bed.'),
    'spindle-s': ('steenspil (zuid)', 'stone spindle, south pair', '7.5 m vertical shaft that carries the south runners round their bed.'),
    'runner-frame-n': ('steenoor (noord)', 'runner frame, north pair', 'Carries the north runners\' axle on the spindle.'),
    'runner-frame-s': ('steenoor (zuid)', 'runner frame, south pair', 'Carries the south runners\' axle on the spindle.'),
    'runner-n-1': ('kantsteen', 'edge runner, north 1', 'Rolls on the bed, crushing and shearing the material.'),
    'runner-n-2': ('kantsteen', 'edge runner, north 2', 'Rolls on the bed, crushing and shearing the material.'),
    'runner-s-1': ('kantsteen', 'edge runner, south 1', 'Rolls on the bed, crushing and shearing the material.'),
    'runner-s-2': ('kantsteen', 'edge runner, south 2', 'Rolls on the bed, crushing and shearing the material.'),
    'bed-n': ('legger (noord)', 'bed stone, north pair', 'The bed stone inside the Red Room enclosure, under the north ochre runners.'),
    'bed-s': ('legger (zuid)', 'bed stone, south pair', 'Open chalk hardstone bed, renewed 2018: 2.46 m across, 0.67 m thick, 9 t.'),
    'sweeps-n': ('strijkers (noord)', 'sweeps, north pair', 'Turn the material back under the runners.'),
    'sweeps-s': ('strijkers (zuid)', 'sweeps, south pair', 'Turn the material back under the runners.'),
    'cam-wheel': ('kamwiel', 'cam wheel', '47 cogs; turns the camshaft from the lower wallower.'),
    'camshaft': ('wentelas', 'camshaft', 'Its cams lift the chopping chisels and let them drop.'),
    'tub': ('kuip (kapperij)', 'chopping tub', 'Dyewood is chopped to chips in it by the falling chisels.'),
    'kapperij-frame': ('stampergestel', 'chisel frame', 'Guides the chisels as they rise and fall.'),
    'tail': ('staart', 'tail', 'Tail beam and struts: the lever the miller winds the cap with.'),
    'winding-wheel': ('kruirad', 'winding wheel', 'Winds the rope that pulls the tail round (renewed 2024). Positive = counter-clockwise seen from outside.'),
    'curb': ('kruivloer / overring', 'curb', 'The ring the cap turns on, with 24 greased blocks (neuten) under the cap.'),
    'base': ('onderbouw', 'base', 'The 1783 timber base under the octagon.'),
    'weeg': ('weeg', 'base wall at the stage', 'Boarded wall under the thatch at stage level, with three stage doors: open visitor door on flat 2 (WNW), closed door on flat 4 (SSW), and open east door on flat 6 (ESE).'),
    'thatch': ('achtkant (riet)', 'octagon, thatched', 'The thatched pine octagon (from De Duinjager, 1960).'),
    'stage': ('stelling', 'stage', 'The gallery at 7.10 m from where the miller sets the sails, brakes and winds.'),
    'stage-gate': ('stellinghek', 'stage safety gate', 'Hinged green wire-mesh safety gate across the stage at corner c3 (flat 2/3); swings flush onto flat 3 when the sails or winding wheel pass.'),
    'stage-gate-se': ('stellinghek (zuidoost)', 'southeast stage safety gate', 'Second hinged green wire-mesh safety gate across the SE stage at corner c6 (flat 5/6) beside the shed gable; swings flush onto flat 5 when the sails or winding wheel pass.'),
    'shed': ('schuur', 'shed', 'The shed round the base (store, shop, the Zaan room).'),
    'drying-shed': ('droogschuur', 'drying shed', 'Chalk dries here for about two months before grinding.'),
    'dock': ('kade', 'crane dock', 'Where boats delivered chalk.'),
    'crane': ('kraan', 'crane', 'Lifted loads from the boats.'),
    'ground': ('erf', 'ground', 'The yard and the Kalverringdijk.'),
    'water': ('Zaan', 'the Zaan', 'The river, west of the mill.'),
    'red-room': ('rode kamer', 'Red Room', 'Closed room round one runner pair for earth pigments and dyes.'),
    'spoorbalk': ('spoorbalk', 'foot-bearing beam', 'Carries the upright shaft\'s foot bearing.'),
    'spruit': ('spruit', 'top-bearing beam', 'Carries the upright shaft\'s top bearing, in the cap.'),
    'wervelbalk-n': ('wervelbalk (noord)', 'engaging beam, north pair', 'Hinged beam holding the north spindle top bearing, swung by a vertical lever and pulley tackle to engage or disengage the north stone wheel.'),
    'wervelbalk-s': ('wervelbalk (zuid)', 'engaging beam, south pair', 'Hinged beam holding the south spindle top bearing, swung by a vertical lever and pulley tackle to engage or disengage the south stone wheel.'),
    'tub-ratchet': ('ratelmechanisme (kapperij)', 'tub ratchet pawl', 'Pawl and lever arm that turns the chopping tub one sawtooth notch per chisel stroke so dyewood is cut evenly.'),
    'stamperpotten': ('stamperpotten', 'mortar and pestle bench', 'Two recessed mortar pots in a timber block beside the chopping tub, used to crush hard minerals like emery.'),
    'pestle-1': ('stamper 1', 'mortar pestle 1', 'Heavy wooden stamper with rounded iron crushing shoe over the inner mortar pot (stowed on lifting rope when idle).'),
    'pestle-2': ('stamper 2', 'mortar pestle 2', 'Heavy wooden stamper with rounded iron crushing shoe over the outer mortar pot (stowed on lifting rope when idle).'),
    'runner-plaque': ('informatiebord (kantstenen)', 'runner info post & plaque', 'Heavy chamfered oak support post beside the open chalk runners carrying the framed 3000 kg stone information plaque.'),
    'runner-barrier': ('afzetting (kantstenen)', 'runner rope barrier & sign', 'Wooden stanchions, draped hemp barrier rope, and hanging DANGER warning sign ringing the open chalk runner bed.'),
    'runner-lamps': ('hanglampen (begane grond)', 'ground-floor hanging lamps', 'An aged brass and frosted-glass hanging lantern, a small one on the south post and a string of bulbs lighting the ground-floor chalk runner hall.'),
    'mill-signage': ('borden en waarschuwingen', 'interior signage & boards', 'Historical factory boards, Zaanse panorama print, and visitor safety signs mounted across the ground, drive and stage floors.'),
    'reeds-south': ('rietkraag zuid', 'south bank reeds', 'Winter Phragmites reed bed lining the south-east Zaan bank beside the mill yard.'),
    'reeds-north': ('rietkraag noord', 'north bank reeds', 'Winter Phragmites reed bed lining the north-east Zaan bank past the mill.'),
    'skyline-backdrop': ('Zaanse horizon', 'distant skyline backdrop', 'Low alpha-feathered Zaanse Schans skyline showing neighbouring mill De Zoeker and misty trees.'),
}


class Mill:
    def __init__(self, V, meta, mat_mode='grey', tex_res='1k'):
        self.V, self.meta = V, meta
        self.mat_mode = mat_mode
        self.mats = materials(mode=mat_mode, tex_res=tex_res)
        self.world = {}
        self.objs = {}
        self.order = []
        self.tris = 0
        self.coll = bpy.context.scene.collection
        self.yaw = rot_z(math.radians(V['cap.rest_yaw_deg']))
        self.cap_parts = set()

    def conf(self, *keys):
        """The weakest confidence among the dimension keys a part depends on."""
        rank = {'record': 0, 'measured': 1, 'estimated': 2}
        worst = 'record'
        for k in keys:
            c = self.meta[k]['confidence']
            if rank[c] > rank[worst]:
                worst = c
        return worst

    def obj(self, pid, mb, F, parent=None, props=None, space='local', in_cap=False, prefix='part:'):
        """Create a node. F: the node's frame in cap space (= world at yaw 0). space='world': mb's vertices are in
        cap-space world coordinates (they are brought into F's local frame); 'local': already local to F."""
        name = prefix + pid
        if in_cap:
            self.cap_parts.add(name)
        Fw = (self.yaw @ F) if in_cap else F
        if mb is not None and not mb.empty:
            if space == 'world':
                inv = F.inverted()
                loc = MeshBuilder()
                loc.merge(mb, inv)
                mb = loc
            me = mb.to_mesh(pid, self.mats, make_uvs=True)
            ob = bpy.data.objects.new(name, me)
            self.tris += sum(len(p.vertices) - 2 for p in me.polygons)
        else:
            ob = bpy.data.objects.new(name, None)
            ob.empty_display_size = 0.25
        self.coll.objects.link(ob)
        if parent is not None:
            ob.parent = self.objs[parent]
            ob.matrix_parent_inverse = Matrix.Identity(4)
            ob.matrix_basis = self.world[parent].inverted() @ Fw
        else:
            ob.matrix_basis = Fw
        self.world[name] = Fw.copy()
        self.objs[name] = ob
        self.order.append(name)
        info = PART_INFO.get(pid)
        if info and prefix == 'part:':
            ob['nl'], ob['en'], ob['what'] = info
        for k, v in (props or {}).items():
            ob[k] = v
        return name

    def anchor(self, aid, pos, parent=None, in_cap=False, what=''):
        F = translate(pos)
        name = self.obj(aid, None, F, parent=parent, in_cap=in_cap, prefix='anchor:')
        if what:
            self.objs[name]['what'] = what
        return name


# ---------------------------------------------------------------------------------------------- the build

def build(V, meta, drive, mat_mode='grey', tex_res='1k'):
    M = Mill(V, meta, mat_mode=mat_mode, tex_res=tex_res)
    teeth = {k: w['teeth'] for k, w in drive['wheels'].items()}
    hf = V['gears.cog_height_frac']
    tr, tt = V['gears.cog_thickness_frac']
    rot = math.radians(V['octagon.rotation_deg'])
    z_stage = V['octagon.stage_z']
    floors_raw = V['floors.z']
    z0_fl = floors_raw['floor-0']
    rel_stage = V.get('floors.rel_stage')
    floors = dict(floors_raw)
    if rel_stage:
        for fl_k, dz_s in rel_stage.items():
            z_der = round(z_stage + dz_s, 4)
            if fl_k in floors_raw and abs(floors_raw[fl_k] - z_der) > 1e-3:
                raise SystemExit(f'floors.z[{fl_k!r}] ({floors_raw[fl_k]}) out of date vs stage_z + floors.rel_stage ({z_der:.4f})')
            floors[fl_k] = z_der
    layout = {}

    # ------------------------------------------------------------------ cap geometry (cap space, yaw 0)
    tau = math.radians(V['windshaft.tilt_deg'])
    d = Vector((math.cos(tau), 0.0, math.sin(tau)))
    nup = Vector((-math.sin(tau), 0.0, math.cos(tau)))
    A0 = Vector((0.0, 0.0, V['windshaft.z_at_axis']))
    curb_z = V['cap.curb_z']

    p_cap = V['gears.pitch_cap']
    tc = G.Tooth(p_cap, hf, tr, tt)
    Rb = G.pitch_radius(teeth['brake-wheel'], p_cap)
    Rw = G.pitch_radius(teeth['wallower'], p_cap)
    bw_depth, bw_thick = V['brake_wheel.rim']
    zr = bw_thick / 2
    Lc = tc.h + tc.c
    s_bw = (Rw + tc.h / 2 + tc.c - Rb * math.sin(tau)) / math.cos(tau) + zr
    C_b = A0 + d * s_bw
    P_bw = C_b - d * (zr + Lc / 2) - nup * Rb
    z_w = P_bw.z
    bw_top = (C_b + nup * (Rb + bw_depth / 2)).z

    F_ws = frame(A0, d, (0, 0, 1))
    F_bw = frame(C_b, d, (0, 0, 1))
    F_w, flipped = G.orient_driven(F_bw, frame((0, 0, z_w), (0, 0, 1), (1, 0, 0)), P_bw)
    if flipped:
        raise SystemExit('wallower would turn clockwise from above: check the sail direction / windshaft axis')
    ph_w = G.mesh_phase(F_bw, Rb, teeth['brake-wheel'], 0.0, F_w, Rw, teeth['wallower'], P_bw)
    s_hub = V['windshaft.hub_x'] / math.cos(tau)
    H = A0 + d * s_hub
    layout.update(brake_wheel_radius=Rb, wallower_radius=Rw, wallower_z=z_w, brake_wheel_top_z=bw_top,
                  brake_wheel_centre=list(C_b), hub=list(H))

    # cap node
    F_cap = translate((0, 0, curb_z))
    cap = M.obj('cap', cap_shell(V, M), F_cap, space='world', in_cap=True,
                props=dict(dims=f"curb {curb_z:.2f} m, top {V['cap.top_z']:.2f} m, radius {V['cap.radius']:.2f} m, ~15 t",
                           confidence=M.conf('cap.curb_z', 'cap.top_z', 'cap.radius'), axis_gltf=[0, 1, 0],
                           rotation='yaw about the octagon axis, counter-clockwise from above'))

    # windshaft + cast-iron neck journal + poll end (askop, Kon. Ned. Grofsmederij 1909)
    # Non-overlapping sequential segments along local Z so the cast-iron mesh stays clean & watertight
    mb = MeshBuilder()
    s_rear = V['windshaft.rear_x'] / math.cos(tau)
    pd, pl = V['windshaft.poll_end']
    ws_r = V['windshaft.diameter'] / 2
    s_bw0, s_bw1 = s_bw - zr - 0.14, s_bw + zr + 0.14
    s_neck = 2.15 / math.cos(tau)
    s_nk0, s_nk1 = s_neck - 0.24, s_neck + 0.24
    s_pe0, s_pe1 = s_hub - pl / 2, s_hub + pl / 2
    mb.cylinder(ws_r, s_rear, s_bw0 - 0.001, n=20, mat='cap-windshaft-iron')
    # Raised octagonal cast-iron collar where the brake wheel arms clamp on
    mb.cylinder(ws_r + 0.055, s_bw0, s_bw1, n=8, mat='cap-windshaft-iron', phase=math.pi / 8)
    mb.cylinder(ws_r, s_bw1 + 0.001, s_nk0 - 0.001, n=20, mat='cap-windshaft-iron')
    # Cast-iron neck journal collar (hals) at the front windpeluw bearing
    mb.cylinder(ws_r + 0.035, s_nk0, s_nk1, n=20, mat='cap-windshaft-iron')
    mb.cylinder(ws_r, s_nk1 + 0.001, s_pe0 - 0.001, n=20, mat='cap-windshaft-iron')
    # Cast-iron poll end (askop) with REAL mortise slots for inner stock (X, z=s_hub-gap/2) & outer stock (Y, z=s_hub+gap/2)
    sgap = V['sails.stock_gap']
    sh_w, sh_h = V['sails.stock_section_hub']
    slot_x_w, slot_h = sh_w + 0.016, sh_h + 0.016
    pe_w = pd * 0.84
    z_in_lo, z_in_hi = s_hub - sgap / 2 - slot_h / 2, s_hub - sgap / 2 + slot_h / 2
    z_out_lo, z_out_hi = s_hub + sgap / 2 - slot_h / 2, s_hub + sgap / 2 + slot_h / 2
    mb.cylinder(pd / 2, s_pe0, z_in_lo - 0.002, n=16, mat='cap-windshaft-iron')
    # Cheeks flanking inner stock mortise (stock runs along +-X, so cheeks sit at +-Y)
    c_t = 0.5 * (pe_w - slot_x_w)
    if c_t > 0.02:
        for sgn_c in (-1, 1):
            mb.box((pe_w, c_t, z_in_hi - z_in_lo), center=(0, sgn_c * (slot_x_w / 2 + c_t / 2), s_hub - sgap / 2), mat='cap-windshaft-iron')
    # Central divider web between inner & outer stock mortises
    if z_out_lo - z_in_hi > 0.006:
        mb.box((pe_w, pe_w, z_out_lo - z_in_hi - 0.004), center=(0, 0, 0.5 * (z_in_hi + z_out_lo)), mat='cap-windshaft-iron')
    # Cheeks flanking outer stock mortise (stock runs along +-Y, so cheeks sit at +-X)
    if c_t > 0.02:
        for sgn_c in (-1, 1):
            mb.box((c_t, pe_w, z_out_hi - z_out_lo), center=(sgn_c * (slot_x_w / 2 + c_t / 2), 0, s_hub + sgap / 2), mat='cap-windshaft-iron')
    mb.cylinder(pd * 0.44, z_out_hi + 0.002, s_pe1 + 0.12, n=16, mat='cap-windshaft-iron')
    ws = M.obj('windshaft', mb, F_ws, parent=cap, in_cap=True,
               props=dict(dims=f"tilt {V['windshaft.tilt_deg']:.0f} deg, {V['windshaft.z_at_axis']:.2f} m over the axis, d {V['windshaft.diameter']:.2f} m",
                          confidence=M.conf('windshaft.tilt_deg', 'windshaft.z_at_axis'), axis_gltf=[0, 1, 0]))

    # brake wheel (65 keyed wooden face cogs, segmental rim with washered splice plates, flush brake-track dowels,
    # true interlocking `#` kruisarmen & wrought-iron hub clamping bands — De Kat Commons bovenwiel_bovenbonkelaar.jpg)
    mb = MeshBuilder()
    mb.tube(Rb - bw_depth / 2, Rb + bw_depth / 2, -zr, zr, n=64, mat='cap-bw-rim')
    G.face_cogs(mb, teeth['brake-wheel'], Rb, tc, V['brake_wheel.face_width'], -zr, -1, phase=0.0,
                mat='drive-cogs', z_back=zr, key_mat='drive-cogs')
    # Heavy washered splice plates on outer back rim shoulder (cleanly outside cog shanks & pins)
    G.rim_splice_plates(mb, Rb + bw_depth * 0.40, zr, +1, count=8, plate_len=0.38, plate_w=0.054,
                        mat='drive-iron', washers=True)
    # 16 staggered flush-proud wooden rim dowels (nagels) along broad oiled outer brake track (+10 mm clear of brake-blocks)
    r_bw_out = Rb + bw_depth / 2
    for kd in range(16):
        ad = TAU * kd / 16
        ed_b = Vector((math.cos(ad), math.sin(ad), 0.0))
        zd_b = 0.052 if (kd % 2 == 0) else -0.052
        mb.cylinder(0.016, 0.0, 0.002, n=8,
                    m=frame(ed_b * (r_bw_out + 0.001) + Vector((0.0, 0.0, zd_b)), ed_b, (0, 0, 1)), mat='drive-cogs')
    # True interlocking `#` crossing arms (kruisarmen) framing the octagonal windshaft collar (r=0.265 -> inner 0.278 m, +13 mm clear!)
    G.arms(mb, 0.480, Rb - bw_depth / 2, -zr, zr, 0.195, 0.375, mat='cap-bw-rim', interlock=True)
    # Four authentic oak locking wedges (keggen) keyed between `#` arms and octagonal windshaft (5 mm clear of windshaft, 3 mm clear of arms -> 0 clash & <= 5 mm connectivity!)
    for sgn_wx in (-1, 1):
        mb.box((0.024, 0.34, 2.0 * zr - 0.02), center=(sgn_wx * 0.262, 0.0, 0.0), mat='cap-frame-oak')
    for sgn_wy in (-1, 1):
        mb.box((0.34, 0.024, 2.0 * zr - 0.02), center=(0.0, sgn_wy * 0.262, 0.0), mat='cap-frame-oak')
    # Wrought-iron hub tie-plates & clamping hex bolts seated 2 mm proud on front & back faces of `#` hub square (zero arm overlap!)
    for sgn_h in (-1, 1):
        z_p0 = sgn_h * (zr + 0.002)
        z_p1 = sgn_h * (zr + 0.016)
        mb.hollow_box((0.92, 0.92), (0.60, 0.60), min(z_p0, z_p1), max(z_p0, z_p1), mat='drive-iron')
        z_b0 = sgn_h * (zr + 0.018)
        z_b1 = sgn_h * (zr + 0.036)
        for sgn_x in (-1, 1):
            for sgn_y in (-1, 1):
                mb.cylinder(0.018, min(z_b0, z_b1), max(z_b0, z_b1), n=6,
                            m=translate((sgn_x * 0.375, sgn_y * 0.375, 0.0)), mat='drive-iron')
    M.obj('brake-wheel', mb, F_bw, parent=ws, in_cap=True,
          props=dict(teeth=teeth['brake-wheel'], dims=f"pitch d {2 * Rb:.2f} m, cog pitch {p_cap * 100:.0f} cm, 65 keyed face cogs, # kruisarmen",
                     confidence='estimated', axis_gltf=[0, 1, 0]))

    # sails (WP-20 detailed Oud-Hollands sails: stocks, hollow Zaans-green clamping collars, painted numerals,
    # 26 instanced tapered heklatten bars, windboards, removable leading boards, russet-brown sailcloth + zwichtlijnen)
    from sails.sails import build_sails, set_sail_setting  # noqa: E402
    sails = M.obj('sails', None, frame(H, d, (0, 0, 1)), parent=ws, in_cap=True,
                  props=dict(dims=f"span {V['sails.span']:.2f} m (2024 stocks)", confidence='record', axis_gltf=[0, 1, 0]))
    sail_mats = {
        'sail-stock': M.mats['cast-iron'],
        'sail-lattice': M.mats['sail-lattice'],
        'sail-board': M.mats['sail-lattice'],
        'sail-cloth': M.mats['sail'],
        'rope': M.mats['rope'],
        'iron': M.mats['iron'],
        'paint-light': M.mats['paint-light'],
        'paint': M.mats['paint'],
    }
    built_sails = build_sails(V, setting='vol', parent=M.objs[sails], mats=sail_mats, include_all_settings=True, lod=0, join_by_material=True)
    # Keep all 7 contract cloth:<setting> nodes unhidden in viewport so glTF exports all of them (hide_render keeps only vol in Blender renders)
    set_sail_setting(built_sails, 'vol', for_gltf_export=True)
    # Re-stamp our authoritative LIBRARY_MAP scale_m / extras.library onto M.mats
    from mill.geom import _stamp_library_extras  # noqa: E402
    for slot_k, mt_v in M.mats.items():
        _stamp_library_extras(mt_v, slot_k)
    for so in built_sails['sails']:
        M.order.append(so.name)
    M.tris += built_sails['stats'].get('active_tris_4_sails', 0)

    # brake blocks (vangstukken: 3 curved elm blocks with 12 mm running clearance, outer bolted iron reinforcement straps,
    # and forged iron clevis-pin hinge joints — De Kat Commons vangstukken.jpg & vangstukken_1.jpg)
    mb = MeshBuilder()
    bwid, bthk = V['brake.block_section']
    bthk_eff = min(bthk, 0.100)  # clears cap roof crown cleanly
    r_in = Rb + bw_depth / 2 + 0.012
    r_out_bb = r_in + bthk_eff
    for centre in (-60.0, 0.0, 60.0):
        segs = 6
        for i in range(segs):
            a0 = math.radians(centre - 21.5 + 43.0 * i / segs)
            a1 = math.radians(centre - 21.5 + 43.0 * (i + 1) / segs)
            cs = []
            for z in (-bwid / 2, bwid / 2):
                for r, a in ((r_in, a0), (r_out_bb, a0), (r_out_bb, a1), (r_in, a1)):
                    cs.append((r * math.cos(a), r * math.sin(a), z))
            mb.hexa(cs, F_bw, 'cap-brake-blocks')
            # Outer wrought-iron reinforcement strap hugging 2 mm outside elm block circumference
            cs_s = []
            for z in (-0.048, 0.048):
                for r, a in ((r_out_bb + 0.002, a0), (r_out_bb + 0.016, a0), (r_out_bb + 0.016, a1), (r_out_bb + 0.002, a1)):
                    cs_s.append((r * math.cos(a), r * math.sin(a), z))
            mb.hexa(cs_s, F_bw, 'drive-iron')
        # Forged hex bolt heads clamping iron strap onto each elm brake block
        for a_off in (-14.0, 0.0, 14.0):
            ab_h = math.radians(centre + a_off)
            eb_h = Vector((math.cos(ab_h), math.sin(ab_h), 0.0))
            mb.cylinder(0.018, 0.0, 0.018, n=6,
                        m=F_bw @ frame(eb_h * (r_out_bb + 0.018), eb_h, (0, 0, 1)), mat='drive-iron')
    # Forged iron clevis-pin hinge joints (scharnieren, vangstukken_1.jpg) in the gaps between the 3 blocks & ends
    for a_hg_deg in (-85.5, -30.0, 30.0, 85.5):
        ah = math.radians(a_hg_deg)
        r_pin_h = r_in + bthk_eff * 0.52
        px_h, py_h = r_pin_h * math.cos(ah), r_pin_h * math.sin(ah)
        # Twin wrought-iron strap cheek tongues flanking the hinge pin (clear of adjacent elm blocks!)
        if abs(a_hg_deg) < 50.0:
            a_ha, a_hb = math.radians(a_hg_deg - 7.0), math.radians(a_hg_deg + 7.0)
        else:
            sgn_hg = -1.0 if a_hg_deg < 0 else 1.0
            a_ha, a_hb = math.radians(a_hg_deg - sgn_hg * 3.0), math.radians(a_hg_deg + sgn_hg * 2.5)
            if a_ha > a_hb:
                a_ha, a_hb = a_hb, a_ha
        for z_ch0, z_ch1 in ((-0.155, -0.105), (0.105, 0.155)):
            cs_h = []
            for z in (z_ch0, z_ch1):
                for r, a in ((r_pin_h - 0.022, a_ha), (r_pin_h + 0.022, a_ha),
                             (r_pin_h + 0.022, a_hb), (r_pin_h - 0.022, a_hb)):
                    cs_h.append((r * math.cos(a), r * math.sin(a), z))
            mb.hexa(cs_h, F_bw, 'drive-iron')
        # Forged vertical iron hinge pin + proud cap head (vangstukken_1.jpg)
        m_pin = F_bw @ translate((px_h, py_h, 0.0))
        mb.cylinder(0.019, -0.225, 0.225, n=10, m=m_pin, mat='drive-iron')
        mb.cylinder(0.032, 0.228, 0.256, n=10, m=m_pin, mat='drive-iron')
    # Chunky elm heel block (vangblok) seated cleanly on +Y upper-side arc (-100..-90 deg, 2 curved 5-deg segments ->
    # strictly clear of brake-wheel, brake-lever on -Y, AND cap-frame!) clasped in a bolted iron stirrup (c-vangbalk, est.)
    r_hb_in = r_in + 0.018
    r_hb_out = r_out_bb + 0.045
    for seg_hb in range(2):
        a_hb0 = math.radians(-100.0 + 5.0 * seg_hb)
        a_hb1 = math.radians(-100.0 + 5.0 * (seg_hb + 1))
        cs_hb = []
        for z in (-bwid * 0.46, bwid * 0.46):
            for r, a in ((r_hb_in, a_hb0), (r_hb_out, a_hb0), (r_hb_out, a_hb1), (r_hb_in, a_hb1)):
                cs_hb.append((r * math.cos(a), r * math.sin(a), z))
        mb.hexa(cs_hb, F_bw, 'cap-brake-blocks')
    # Bolted wrought-iron stirrup clasping heel block (3 mm outside wood on outer + side faces)
    a_hm = math.radians(-95.0)
    for z_st in (-bwid * 0.46 - 0.016, bwid * 0.46 + 0.004):
        cs_st = []
        for z in (z_st, z_st + 0.012):
            for r, a in ((r_hb_in + 0.018, a_hm - 0.035), (r_hb_out + 0.016, a_hm - 0.035),
                         (r_hb_out + 0.016, a_hm + 0.035), (r_hb_in + 0.018, a_hm + 0.035)):
                cs_st.append((r * math.cos(a), r * math.sin(a), z))
        mb.hexa(cs_st, F_bw, 'drive-iron')
    cs_sto = []
    for z in (-bwid * 0.46 - 0.016, bwid * 0.46 + 0.016):
        for r, a in ((r_hb_out + 0.004, a_hm - 0.035), (r_hb_out + 0.018, a_hm - 0.035),
                     (r_hb_out + 0.018, a_hm + 0.035), (r_hb_out + 0.004, a_hm + 0.035)):
            cs_sto.append((r * math.cos(a), r * math.sin(a), z))
    mb.hexa(cs_sto, F_bw, 'drive-iron')
    # Forged iron anchor tie-rod anchoring the heel block stirrup cleanly down to the +Y voeghout (y=+1.60, z=curb_z+0.348, 8 mm clear!)
    p_hb_w = F_bw @ Vector(((r_hb_out + 0.036) * math.cos(a_hm), (r_hb_out + 0.036) * math.sin(a_hm), 0.0))
    p_vg_anc = Vector((p_hb_w.x, 1.60, curb_z + 0.348))
    mb.beam(p_hb_w, p_vg_anc, 0.036, 0.036, mat='drive-iron')
    M.obj('brake-blocks', mb, F_cap, parent=cap, space='world', in_cap=True,
          props=dict(dims=f"3 curved elm blocks ({bwid * 100:.0f} x {bthk * 100:.0f} cm) + vangblok heel block in bolted iron stirrup", confidence='estimated'))

    # brake lever (vangbalk): heavy chamfered oak lever emerging out the rear dormer (achterkeuvelens) with forged
    # iron pivot clevis, reinforcement band & coiled hemp brake-rope wrap (vangtouw — bovenwiel_bovenbonkelaar_vangbalk.jpg)
    hinge = Vector((C_b.x + 1.15, -1.94, curb_z + 1.12))
    end = Vector((-3.55, -1.15, curb_z + 1.00))
    bdir = (end - hinge).normalized()
    axis = bdir.cross(Vector((0, 0, 1))).normalized()
    b_up = axis.cross(bdir).normalized()
    L_bl = (end - hinge).length
    mb = MeshBuilder()
    # Heavy chamfered 8-sided oak vangbalk beam (0.18 x 0.22 m with 2.0 cm hand-hewn bevels — c-vangbalk!)
    F_bl = Matrix((
        (axis.x, b_up.x, bdir.x, hinge.x),
        (axis.y, b_up.y, bdir.y, hinge.y),
        (axis.z, b_up.z, bdir.z, hinge.z),
        (0.0,    0.0,    0.0,    1.0),
    ))
    hw_bl, hh_bl, ch_bl = 0.090, 0.110, 0.020
    prof_bl = [
        (-hw_bl + ch_bl, -hh_bl), (hw_bl - ch_bl, -hh_bl), (hw_bl, -hh_bl + ch_bl), (hw_bl, hh_bl - ch_bl),
        (hw_bl - ch_bl, hh_bl), (-hw_bl + ch_bl, hh_bl), (-hw_bl, hh_bl - ch_bl), (-hw_bl, -hh_bl + ch_bl),
    ]
    r0_bl = [(px, py, 0.0) for px, py in prof_bl]
    r1_bl = [(px, py, L_bl) for px, py in prof_bl]
    f_bl = [tuple(range(7, -1, -1)), tuple(range(8, 16))] + [(k_f, (k_f + 1) % 8, 8 + (k_f + 1) % 8, 8 + k_f) for k_f in range(8)]
    mb.add(r0_bl + r1_bl, f_bl, F_bl, 'cap-brake-lever')
    # Forged iron pivot collar & pin near hinge end + mid iron reinforcement band (4 mm outside beam faces)
    for s_band in (0.18, L_bl * 0.70):
        mb.hollow_box((0.214, 0.254), (0.186, 0.226), s_band - 0.032, s_band + 0.032, m=F_bl, mat='drive-iron')
    for sgn_pin in (-1, 1):
        p_a = 0.110 if sgn_pin > 0 else -0.155
        p_b = 0.155 if sgn_pin > 0 else -0.110
        mb.cylinder(0.022, p_a, p_b, n=8, m=F_bl @ translate((0.0, 0.0, 0.18)) @ Matrix.Rotation(math.pi / 2, 4, 'Y'), mat='drive-iron')
    # Coiled hemp brake-rope wrap (vangtouw, 4 tight coils strictly clear of timber & rear dormer opening)
    for k_rp in range(4):
        s_rp = L_bl * 0.74 + k_rp * 0.042
        mb.hollow_box((0.236, 0.276), (0.188, 0.228), s_rp - 0.016, s_rp + 0.016, m=F_bl, mat='rope')
    # Outer green-painted vangstok tail pole extending ~3.50 m past rear cap wall to x_cap=-6.35 m (overlay-measured on IMG_2058 & st-2041-brake!),
    # horizontal at dormer level (z=curb_z+0.86 m per IMG_2058!) with collinear white tip collar & hanging brake rope (vangtouw) cleanly clear across +-4 deg swing!
    p_vs0 = end + bdir * 0.018
    p_vs2 = Vector((-6.35, -1.42, curb_z + 0.86))
    vs_dir = (p_vs2 - p_vs0).normalized()
    p_vs1 = p_vs2 - vs_dir * 0.24
    mb.beam(p_vs0, p_vs1, 0.095, 0.115, up=(0, 0, 1), mat='paint')
    mb.beam(p_vs1 + vs_dir * 0.004, p_vs2, 0.088, 0.105, up=(0, 0, 1), mat='paint-light')
    # Hanging brake rope (vangtouw) angling cleanly from white tip collar down toward the tail beam at stage-pull height
    # (clear of tail & winding-wheel across +-4 deg swing!) with a turned wooden pull-toggle (klos) at the lower end!
    p_vr0 = Vector((p_vs2.x + 0.06, p_vs2.y, p_vs2.z - 0.056))
    p_vr1 = Vector((-5.86, -0.96, 9.75))
    vr_dir = (p_vr1 - p_vr0).normalized()
    mb.cylinder(0.011, 0.0, (p_vr1 - p_vr0).length, n=8, m=frame(p_vr0, vr_dir, (0, 0, 1)), mat='rope')
    mb.cylinder(0.026, 0.004, 0.134, n=10, m=frame(p_vr1, vr_dir, (0, 0, 1)), mat='cap-frame-oak')
    M.obj('brake-lever', mb, frame(hinge, axis, (0, 0, 1)), parent=cap, space='world', in_cap=True,
          props=dict(dims=f'about {L_bl + (p_vs2 - end).length:.1f} m, beam 0.18 x 0.22 m (chamfered oak vangbalk + green outer vangstok & vangtouw rope)',
                     length_m=round(L_bl + (p_vs2 - end).length, 2), swing_deg=4.0, confidence='measured', axis_gltf=[0, 1, 0]))

    # cap frame beams, bored bearings, pentegel thrust stone, neuten, bored spruit, curved wallower safety guard
    # (2011-03-26 Commons survey) & interior cap rafters (kapspanten) — all fixed in cap, zero self-overlap
    mb = MeshBuilder()
    neuten_r = flat_r(V['octagon.frame_top_corner_r']) - 0.005  # aligns directly over part:curb (r=1.92..2.26 m)
    # 24 greased curb blocks (neuten) seated 7.5 mm directly on top of part:curb, strictly inside cap collar
    for k in range(24):
        a = TAU * k / 24
        mb.box((0.26, 0.18, 0.145), center=(neuten_r - 0.17, 0.0, curb_z + 0.076), m=rot_z(a), mat='cap-frame-oak')
    # Voeghouten flank the brake wheel strictly ABOVE the neuten (8.5 mm clear!) and strictly inside Ring A collar (r <= 2.49 < 2.57 m!)
    for y in (-1.56, 1.56):
        mb.beam((-1.84, y, curb_z + 0.247), (1.84, y, curb_z + 0.247), 0.24, 0.18, mat='cap-frame-oak')
    # Front windpeluw (x=+1.92) and rear achterhar (x=-1.92) ABOVE voeghouten (5 mm clear!) and strictly BELOW tilted windshaft
    for x in (-1.92, 1.92):
        mb.beam((x, -1.68, curb_z + 0.419), (x, 1.68, curb_z + 0.419), 0.24, 0.16, mat='cap-frame-oak')
    neck = A0 + d * (1.92 / math.cos(tau))
    tailb = A0 + d * (-1.92 / math.cos(tau))
    for pnt, r_clear, is_tail in ((neck, ws_r + 0.004, False), (tailb, ws_r + 0.004, True)):
        z_bot = curb_z + 0.503
        # Account for 13-deg windshaft drop at the rear edge (dx = -0.22 m) of the 0.44 m bearing saddle
        z_top = pnt.z - 0.22 * math.tan(tau) - r_clear - 0.003
        if z_top > z_bot + 0.04:
            if is_tail and (z_top - z_bot) > 0.12:
                # Split rear saddle into lower timber bolster + shaped granite pentegel thrust block on top (pentegel_bovenas.jpg!)
                z_pen = z_top - 0.075
                mb.box((0.44, 0.54, z_pen - z_bot - 0.003), center=(pnt.x, 0, 0.5 * (z_bot + z_pen - 0.003)), mat='cap-frame-oak')
                mb.box((0.36, 0.36, z_top - z_pen), center=(pnt.x, 0, 0.5 * (z_pen + z_top)), mat='bed-stone')
            else:
                mb.box((0.44, 0.54, z_top - z_bot), center=(pnt.x, 0, (z_top + z_bot) / 2), mat='cap-frame-oak')
            # Forged wrought-iron bearing tie-straps & hex bolt heads flanking each bearing saddle (3 mm clear)
            for sgn_st in (-1, 1):
                mb.box((0.065, 0.016, z_top - z_bot), center=(pnt.x, sgn_st * 0.282, 0.5 * (z_bot + z_top)), mat='drive-iron')
                mb.cylinder(0.018, 0.0, 0.016, n=6,
                            m=translate((pnt.x, sgn_st * 0.292, 0.5 * (z_bot + z_top))) @ Matrix.Rotation(sgn_st * (-math.pi / 2), 4, 'X'),
                            mat='drive-iron')
    # Vertical oak pivot post + iron yoke cheek strictly on +Y side of brake-lever (y=-1.94 -> +0.205 clears +0.155 pin by 10 mm -> 0 static/motion clash!)
    p_piv_w = hinge + bdir * 0.18
    s_piv_y = 1.0 if axis.y >= 0.0 else -1.0
    p_piv_cheek = p_piv_w + axis * (s_piv_y * 0.178)
    p_vg_piv = Vector((p_piv_cheek.x, -1.56, curb_z + 0.338))
    p_piv_post_top = Vector((p_piv_cheek.x, p_piv_cheek.y, p_piv_cheek.z - 0.030))
    mb.beam(p_vg_piv, p_piv_post_top, 0.08, 0.08, mat='cap-frame-oak')
    mb.box((0.036, 0.024, 0.048), center=tuple(p_piv_cheek), mat='drive-iron')
    # Upright shaft top-bearing beam (spruit / ijzerbalk): hollow bearing ring with 8 mm running clearance round
    # the upright shaft + two beam halves meeting its outer rim + wrought-iron bearing collar straps
    us_cr_cap = corner_r(V['upright_shaft.section'] / 2)
    r_sp_in = us_cr_cap + 0.008
    r_sp_out = r_sp_in + 0.085
    mb.tube(r_sp_in, r_sp_out, z_w + 0.43, z_w + 0.67, n=16, mat='cap-frame-oak')
    for sgn_s in (-1, 1):
        mb.beam((0.0, sgn_s * (r_sp_out + 0.003), z_w + 0.55), (0.0, sgn_s * 1.95, z_w + 0.55), 0.24, 0.24, mat='cap-frame-oak')
        # Forged wrought-iron strap plates wrapping 3 mm outside Y-running spruit timber (zero beam interpenetration!)
        ys_st = sgn_s * (r_sp_out + 0.16)
        for sgn_sx in (-1, 1):
            mb.box((0.012, 0.052, 0.244), center=(sgn_sx * 0.129, ys_st, z_w + 0.55), mat='drive-iron')
        for sgn_sz in (-1, 1):
            mb.box((0.270, 0.052, 0.012), center=(0.0, ys_st, z_w + 0.55 + sgn_sz * 0.130), mat='drive-iron')
    # Curved perforated sheet-metal wallower safety guard (beschermkap — Rasbak 2011 Commons c-bovenwiel & c-vangbalk, est.):
    # Wraps 220 deg around non-meshing rear/flank arc (a in [72, 288] deg) +75 mm outside wallower cog tips with tighter
    # perforated slot grille, notched lower teeth, AND flat horizontal tangential top shelf tray sticking out at a=128 deg!
    r_g_in = (Rw + tc.h / 2) + 0.075
    r_g_out = r_g_in + 0.016
    z_g0, z_g1 = z_w - 0.150, z_w + 0.148
    n_gseg = 24
    a_g_lo, a_g_hi = math.radians(72.0), math.radians(288.0)
    for ks in range(n_gseg):
        ag0 = lerp(a_g_lo, a_g_hi, ks / n_gseg)
        ag1 = lerp(a_g_lo, a_g_hi, (ks + 1) / n_gseg)
        # Top, bottom & twin intermediate perforated stiffening bands
        for zr0, zr1, ro_f in ((z_g0, z_g0 + 0.020, r_g_out + 0.026),
                               (z_g1 - 0.020, z_g1, r_g_out + 0.026),
                               (z_w - 0.052, z_w - 0.036, r_g_out + 0.005),
                               (z_w + 0.036, z_w + 0.052, r_g_out + 0.005)):
            cs_g = []
            for zg in (zr0, zr1):
                for rg, ag in ((r_g_in, ag0), (ro_f, ag0), (ro_f, ag1), (r_g_in, ag1)):
                    cs_g.append((rg * math.cos(ag), rg * math.sin(ag), zg))
            mb.hexa(cs_g, None, 'prop-apron-grey')
        # Perforated vertical slot ribs across all 3 tiers + notched bottom rim tabs every other bay!
        am = 0.5 * (ag0 + ag1)
        for z_rib0, z_rib1 in ((z_g0 + 0.023, z_w - 0.055), (z_w - 0.033, z_w + 0.033), (z_w + 0.055, z_g1 - 0.023)):
            mb.box((0.014, 0.020, z_rib1 - z_rib0),
                   center=(r_g_in + 0.008, 0.0, 0.5 * (z_rib0 + z_rib1)), m=rot_z(am), mat='prop-apron-grey')
        if ks % 2 == 0:
            mb.box((0.022, 0.034, 0.026), center=(r_g_in + 0.012, 0.0, z_g0 - 0.016), m=rot_z(am), mat='prop-apron-grey')
    # Flat horizontal tangential perforated top shelf/tray sticking out cleanly from guard top rim (c-bovenwiel top-left!)
    a_sh = math.radians(128.0)
    r_sh = r_g_out + 0.032
    p_sh0 = Vector((r_sh * math.cos(a_sh), r_sh * math.sin(a_sh), z_g1 - 0.012))
    rad_sh = Vector((math.cos(a_sh), math.sin(a_sh), 0.0))
    tan_sh = Vector((-math.sin(a_sh), math.cos(a_sh), 0.0))
    F_sh = Matrix((
        (rad_sh.x, tan_sh.x, 0.0, p_sh0.x),
        (rad_sh.y, tan_sh.y, 0.0, p_sh0.y),
        (0.0,      0.0,      1.0, p_sh0.z),
        (0.0,      0.0,      0.0, 1.0),
    ))
    sh_w, sh_l = 0.24, 0.44
    # Outer rectangular tray frame + 6 transverse perforated grille slats (zero overlap!)
    mb.box((0.022, sh_l, 0.028), center=(0.011, sh_l * 0.5, 0.0), m=F_sh, mat='prop-apron-grey')
    mb.box((0.022, sh_l, 0.028), center=(sh_w - 0.011, sh_l * 0.5, 0.0), m=F_sh, mat='prop-apron-grey')
    mb.box((sh_w - 0.048, 0.022, 0.028), center=(sh_w * 0.5, 0.011, 0.0), m=F_sh, mat='prop-apron-grey')
    mb.box((sh_w - 0.048, 0.022, 0.028), center=(sh_w * 0.5, sh_l - 0.011, 0.0), m=F_sh, mat='prop-apron-grey')
    for k_sl in range(6):
        y_sl = lerp(0.056, sh_l - 0.056, k_sl / 5.0)
        mb.box((sh_w - 0.048, 0.024, 0.014), center=(sh_w * 0.5, y_sl, -0.004), m=F_sh, mat='prop-apron-grey')
    # Twin forged mounting brackets tying upper safety-guard rim cleanly up to the spruit beam (y = +/-0.84, x = 0)
    for sgn_gb in (-1, 1):
        mb.box((0.042, 0.018, (z_w + 0.422) - (z_g1 + 0.004)),
               center=(0.0, sgn_gb * (r_g_in + 0.026), 0.5 * ((z_g1 + 0.004) + (z_w + 0.422))), mat='drive-iron')
    # Interior-only round debarked timber stormbalk log high on the -Y flank outside brake-lever swing (y=-1.90, >6 cm clear of brake-lever!)
    # Supported at both ends by oak posts + short horizontal corbel blocks tying cleanly back into -Y voeghout (0 static/motion clash!)
    p_sb0 = Vector((-1.72, -1.90, curb_z + 1.58))
    p_sb1 = Vector((-0.30, -1.90, curb_z + 1.66))
    sb_dir = (p_sb1 - p_sb0).normalized()
    mb.cylinder(0.110, 0.0, (p_sb1 - p_sb0).length, n=12,
                m=frame(p_sb0, sb_dir, (0, 0, 1)), mat='cap-frame-oak')
    for p_sbe in (p_sb0 + sb_dir * 0.14, p_sb1 - sb_dir * 0.14):
        mb.beam((p_sbe.x, -1.90, curb_z + 0.342), (p_sbe.x, -1.90, p_sbe.z - 0.109), 0.08, 0.08, mat='cap-frame-oak')
        mb.beam((p_sbe.x, -1.684, curb_z + 0.285), (p_sbe.x, -1.94, curb_z + 0.285), 0.08, 0.10, up=(0, 0, 1), mat='cap-frame-oak')
    # Interior sloping cap rafters (kapspanten, 6 side meridians hugging inner cap thatch <= 8 mm clear, 0 clash!)
    # Run from eaves wall-plate foot (hf=0.02, anchored by foot post down to the 360-deg cap ring deck!) up to upper ridge purlin/collar!
    cap_a_r = V['cap.radius']
    cap_b_r = cap_a_r * 0.96
    cap_L_r = V['cap.ridge_half_length']
    cap_eaves_r = V['cap.eaves_z']
    cap_top_r = V['cap.top_z']
    cap_rear_r = V['cap.rear_top_z']
    rafter_prof = [(0.985, 0.07), (0.98, 0.24), (0.92, 0.50), (0.82, 0.72), (0.64, 0.89), (0.38, 0.965)]
    rafter_top_pts = {}
    for ang_deg in (45.0, 90.0, 135.0, 225.0, 270.0, 315.0):
        ang_r = math.radians(ang_deg)
        ca_r, sa_r = math.cos(ang_r), math.sin(ang_r)
        r_ev = (cap_a_r * cap_b_r) / math.hypot(cap_b_r * ca_r, cap_a_r * sa_r)
        ex_r, ey_r = r_ev * ca_r, r_ev * sa_r
        r_pts = []
        for ws_r, hf_r in rafter_prof:
            rx_r = max(-cap_L_r + 0.15, min(cap_L_r + 0.15, ex_r))
            t_fr_r = (rx_r - (-cap_L_r + 0.15)) / max(1e-4, 2.0 * cap_L_r)
            z_rd_r = lerp(cap_rear_r, cap_top_r, t_fr_r ** 0.28)
            px_r = rx_r + (ex_r - rx_r) * ws_r
            py_r = ey_r * ws_r
            pz_r = cap_eaves_r + (z_rd_r - cap_eaves_r) * hf_r
            # Inset 125 mm inward along roof normal so 70 mm rafter clears curved inner cap thatch everywhere (0 clash & <= 10 mm!)
            rin_dir = Vector((-ca_r, -sa_r, -0.60)).normalized()
            r_pts.append(Vector((px_r, py_r, pz_r)) + rin_dir * 0.125)
        rafter_top_pts[ang_deg] = r_pts[-1]
        for pa_rf, pb_rf in zip(r_pts, r_pts[1:]):
            dv_rf = (pb_rf - pa_rf).normalized()
            mb.beam(pa_rf + dv_rf * 0.004, pb_rf - dv_rf * 0.004, 0.070, 0.070, mat='cap-frame-oak')
        # Ground each rafter's bottom foot onto the 360-deg cap ring deck inside collar_xy (r=2.45 m, z=curb_z+0.090 -> 0 cap clash, 0 dangling feet!)
        p_rf_foot = Vector((2.45 * ca_r, 2.45 * sa_r, curb_z + 0.090))
        p_rf_knee = Vector((2.45 * ca_r, 2.45 * sa_r, r_pts[0].z))
        mb.beam(p_rf_foot, p_rf_knee - Vector((0, 0, 0.038)), 0.070, 0.070, mat='cap-frame-oak')
        dv_kn = (r_pts[0] - p_rf_knee).normalized()
        mb.beam(p_rf_knee, r_pts[0] - dv_kn * 0.042, 0.068, 0.068, up=(0, 0, 1), mat='cap-frame-oak')
        # Side-flank rafter purlin cleats (45, 90, 270 & 315 deg) anchoring rafters cleanly within <= 6 mm of inner cap thatch (0 clash!)
        if ang_deg in (45.0, 90.0, 270.0, 315.0):
            rin_cl = Vector((-ca_r, -sa_r, -0.60)).normalized()
            cl_len = 0.163 if ang_deg in (45.0, 315.0) else 0.088
            mb.beam(r_pts[2] - rin_cl * 0.037, r_pts[2] - rin_cl * cl_len, 0.060, 0.060, mat='cap-frame-oak')
        # Interior-only notched toothed roof-ladder rack mounted neatly on the inner face of rear-side rafter 225 deg (<= 5 mm clear!)
        if abs(ang_deg - 225.0) < 1.0:
            rin_225 = Vector((-ca_r, -sa_r, -0.60)).normalized()
            for pa_rf, pb_rf in zip(r_pts[1:-2], r_pts[2:-1]):
                dv_rf = (pb_rf - pa_rf).normalized()
                for k_nt in range(3):
                    p_nt = pa_rf.lerp(pb_rf, (k_nt + 0.5) / 3.0) + rin_225 * 0.056
                    mb.beam(p_nt - dv_rf * 0.045, p_nt + dv_rf * 0.045, 0.042, 0.036, up=tuple(rin_225), mat='cap-frame-oak')
    # Horizontal oak rear collar beam (hanebalk) tying the rear rafter pair (135 <-> 225 deg, x < -1.0 m, well behind brake-wheel!)
    p_cb_a, p_cb_b = rafter_top_pts[135.0], rafter_top_pts[225.0]
    dv_cb = (p_cb_b - p_cb_a).normalized()
    mb.beam(p_cb_a + dv_cb * 0.012, p_cb_b - dv_cb * 0.012, 0.068, 0.068, up=(0, 0, 1), mat='cap-frame-oak')
    M.obj('cap-frame', mb, F_cap, parent=cap, space='world', in_cap=True,
          props=dict(nl='kapzolder, neuten, spruit, pentegel, beschermkap, stormbalk', en='cap frame',
                     what='Cap beams, windshaft bearings & stone pentegel, 24 sliding neuten, spruit bearing, perforated wallower guard with tangential shelf, round stormbalk, interior notched rack (2011 Commons, estimated), and interior cap rafters.',
                     dims=f'24 neuten at r {neuten_r:.2f} m (record), pentegel + guard/shelf + stormbalk + rack (est.) + 6 rafters', confidence='estimated'))

    # tail, protruding spruiten (cross-beams), 4 struts (schoren), winding wheel (kruirad — RADIAL axle per 4K IMG_2058/2042/2045!)
    fx, fz = V['tail.foot']
    foot = Vector((fx, 0.0, fz))
    ls_half = V.get('tail.lange_spruit_span', 9.60) / 2.0
    ks_half = V.get('tail.korte_spruit_span', 5.40) / 2.0
    z_spr = V['cap.eaves_z'] - 0.06  # 16.49 m
    z_kspr = z_spr - 0.14            # 16.35 m (clears cap rear and 13-deg windshaft tail end)
    x_kspr = -3.058                  # 7 mm behind rear cap dormer (0 clash & <= 10 mm tail -> cap mount!)
    drum_r = V['winding_wheel.drum_radius']
    mb = MeshBuilder()
    tw, th = V['tail.section']  # tw = 0.30 (in-plane depth), th = 0.36 (tangential Y width)
    # Main tail beam (staartbalk): runs from behind korte spruit right through foot down to lower deck tip (z ~ 7.64 m),
    # cleanly split around the radial kruias drum bore (drum_r + 0.022 m clearance) so rotating drum NEVER clashes!
    tb_p0 = Vector((x_kspr - 0.115, 0.0, z_kspr - 0.12))
    tb_dir = (foot - tb_p0).normalized()
    tb_tip = foot + tb_dir * 1.12  # lower tailbeam foot (~0.54 m clear above stage deck z=7.10!)
    tb_up = Vector((0.0, 1.0, 0.0)).cross(tb_dir).normalized()
    if tb_up.z < 0:
        tb_up = -tb_up
    bore_clear = 0.250  # clears oblique horizontal drum (r=0.14 along X -> max |s|=0.196 along tilted tb_dir) by +54 mm!
    # Upper staartbalk segment stopping cleanly above the drum bore
    mb.beam(tb_p0, foot - tb_dir * bore_clear, tw, th, up=(0, 1, 0), mat='paint')
    # Lower staartbalk segment starting cleanly below the drum bore down to tailbeam foot
    mb.beam(foot + tb_dir * bore_clear, tb_tip, tw, th, up=(0, 1, 0), mat='paint')
    # Twin left & right (+/-Y) bearing cheek straps bridging the radial drum bore (10 mm radial running clearance -> <= 15 mm joint rule!)
    for sgn_y in (-1, 1):
        p_ca = foot - tb_dir * (bore_clear - 0.002) + Vector((0.0, sgn_y * (drum_r + 0.044), 0.0))
        p_cb = foot + tb_dir * (bore_clear - 0.002) + Vector((0.0, sgn_y * (drum_r + 0.044), 0.0))
        mb.beam(p_ca, p_cb, tw, 0.068, up=(0, 1, 0), mat='paint')
    F_tb = Matrix((
        (tb_dir.x, 0.0, tb_up.x, foot.x),
        (tb_dir.y, 1.0, tb_up.y, foot.y),
        (tb_dir.z, 0.0, tb_up.z, foot.z),
        (0.0,      0.0, 0.0,     1.0),
    ))
    # Authentic De Kat staartbalk hardware (4K IMG_2042 Panel 2 & IMG_2045):
    # - Small green wooden latch/hinge box with red iron turn-button on -Y/side face cleanly between struts (s=-0.92)
    mb.box((0.24, 0.055, 0.14), center=(-0.92, -(th * 0.5 + 0.030), 0.04), m=F_tb, mat='paint')
    mb.cylinder(0.030, 0.0, 0.024, n=12,
                m=F_tb @ translate((-0.92, -(th * 0.5 + 0.060), 0.04)) @ Matrix.Rotation(math.pi / 2, 4, 'X'),
                mat='paint-red')
    mb.box((0.15, 0.016, 0.020), center=(-0.92, -(th * 0.5 + 0.072), 0.04), m=F_tb, mat='paint-red')
    # - Bold red square washer plate + iron nut on -Y flank cleanly above korte schoor attachment (s=-1.95)
    mb.box((0.11, 0.018, 0.11), center=(-1.95, -(th * 0.5 + 0.012), 0.02), m=F_tb, mat='paint-red')
    mb.cylinder(0.020, 0.0, 0.022, n=6,
                m=F_tb @ translate((-1.95, -(th * 0.5 + 0.024), 0.02)) @ Matrix.Rotation(math.pi / 2, 4, 'X'),
                mat='iron')
    # - White-tipped horizontal mooring cleat (kikker) bolted across lower -Y flank + thick knotted hemp mooring rope wrap!
    # Mounted cleanly on -Y side (IMG_2042 Panel 2!), staying strictly inward of the spinning wheel disk at x=-6.86 m!
    mb.box((0.10, 0.056, 0.12), center=(+0.64, -(th * 0.5 + 0.032), 0.0), m=F_tb, mat='paint-light')
    mb.box((0.08, 0.056, 0.50), center=(+0.64, -(th * 0.5 + 0.092), 0.0), m=F_tb, mat='paint-light')
    for sgn_kt in (-1, 1):
        mb.box((0.082, 0.058, 0.030), center=(+0.64, -(th * 0.5 + 0.092), sgn_kt * 0.268), m=F_tb, mat='paint-red')
    # Knotted hemp mooring rope turns wrapped tightly 4 mm proud of the white kikker cleat (fixes 39.9 mm floater!)
    for sgn_kr in (-1, 1):
        mb.box((0.120, 0.040, 0.044), center=(+0.64, -(th * 0.5 + 0.144), sgn_kr * 0.125), m=F_tb, mat='rope')
    mb.cylinder(0.020, 0.0, 0.34, n=8,
                m=F_tb @ translate((+0.64, -(th * 0.5 + 0.188), -0.17)),
                mat='rope')
    # - Taut hemp winding rope (kruireep) leading cleanly from 6 mm below coiled drum down to bolted +Y lower tailbeam cleat
    #   (strictly outside +Y staartbalk face +0.180 and cleat +0.228 -> 0 clash, <= 6 mm connectivity!)
    p_rp_cleat = tb_tip - tb_dir * 0.14 + Vector((0.0, th * 0.5 + 0.026, 0.0))
    mb.box((0.16, 0.044, 0.070), center=(+0.98, +(th * 0.5 + 0.026), 0.0), m=F_tb, mat='iron')
    p_rp0 = foot + Vector((-0.34, +0.20, -drum_r - 0.056))
    p_rp1 = p_rp_cleat + Vector((0.0, +0.046, 0.0))
    mb.cylinder(0.017, 0.0, (p_rp1 - p_rp0).length, n=8, m=frame(p_rp0, (p_rp1 - p_rp0).normalized(), (0, 0, 1)), mat='rope')
    # White wooden pulley block (blok) mounted 4 mm above upper face of staartbalk (tb_up thickness is tw=0.30!)
    mb.box((0.28, 0.095, 0.115), center=(-2.45, 0.0, tw * 0.5 + 0.061), m=F_tb, mat='paint-light')
    # Lange spruit: two external protruding arms starting 5 mm outside thickened cap side eaves (<= 10 mm connectivity, 0 cap clash!)
    y_cap_side = V['cap.radius'] * 0.96 + 0.064
    for sgn_l in (-1, 1):
        mb.beam((-0.75, sgn_l * y_cap_side, z_spr), (-0.75, sgn_l * ls_half, z_spr), 0.22, 0.24, up=(0, 0, 1), mat='paint')
    # Korte spruit (rear horizontal cross-beam cleanly behind the cap rear)
    mb.beam((x_kspr, -ks_half, z_kspr), (x_kspr, ks_half, z_kspr), 0.20, 0.22, up=(0, 0, 1), mat='paint')
    # Decorative white-and-red-capped finial blocks seated 3 mm beyond the spruit tips (achterkeuvelens staart kap.jpg!)
    for (sx, sy, sz, sgn_y) in ((-0.75, -ls_half, z_spr, -1), (-0.75, ls_half, z_spr, 1),
                                (x_kspr, -ks_half, z_kspr, -1), (x_kspr, ks_half, z_kspr, 1)):
        mb.box((0.24, 0.22, 0.30), center=(sx, sy + sgn_y * 0.114, sz + 0.02), mat='paint-light')
        mb.box((0.26, 0.24, 0.044), center=(sx, sy + sgn_y * 0.114, sz + 0.194), mat='paint-red')
    # 4 struts (lange schoren & korte schoren): converge cleanly onto staartbalk flanks directly behind the winding wheel
    # (IMG_2058!), staying strictly inward (x >= -6.07 m) & clear of -Y latch (-0.92) and red washer (-1.95)!
    p_att_l = foot - tb_dir * 0.42
    p_att_k = foot - tb_dir * 1.55
    for (x, y, sz, p_att) in ((-0.75, ls_half - 0.22, z_spr - 0.125, p_att_l),
                              (-0.75, -(ls_half - 0.22), z_spr - 0.125, p_att_l),
                              (x_kspr, ks_half - 0.22, z_kspr - 0.115, p_att_k),
                              (x_kspr, -(ks_half - 0.22), z_kspr - 0.115, p_att_k)):
        mb.beam((x, y, sz), (p_att.x, math.copysign(th * 0.5 + 0.08, y), p_att.z), 0.15, 0.17, mat='paint')
    M.obj('tail', mb, F_cap, parent=cap, space='world', in_cap=True,
          props=dict(dims=f"tail beam to ({fx:.2f}, {fz:.2f}) m, split radial drum bore, lange spruit {2 * ls_half:.2f} m, korte spruit {2 * ks_half:.2f} m, 4 struts, kikker + rope + latch",
                     confidence=M.conf('tail.foot', 'tail.struts')))
    # Winding wheel (kruirad — verified on 4K IMG_2058 rim-ellipse RMS 4.9 vs 100.4 px, IMG_2042 f93 & IMG_2045):
    # RADIAL AXLE (-X_cap)! Local +Z = cap -X (radially outward toward stage railing), so wheel disk lies in the
    # tangential-vertical Y-Z plane (face-on in IMG_2058 & IMG_2045, edge-on in IMG_2042!), at z_wh = +0.64 m (x=-6.86 m).
    ww_r = V['winding_wheel.diameter'] / 2
    z_wh = 0.64  # wheel disk plane along local +Z (= cap -X), leaving room for coiled hemp rope drum outside staartbalk!
    mb = MeshBuilder()
    # Inner mill-side painted green wooden axle tail sticking cleanly out the +X_cap side of staartbalk (IMG_2042 Panel 2!)
    mb.cylinder(0.085, -0.44, -0.185, n=16, mat='paint')
    mb.cylinder(0.090, -0.465, -0.442, n=16, mat='paint-red')
    # Bare oak windlass drum (kruias) passing radially through the staartbalk bore out to the wheel hub (-0.18 .. +0.558)
    mb.cylinder(drum_r, -0.180, z_wh - 0.082, n=20, mat='wood')
    # Thick coiled hemp winding rope (kruireep, 7 coils) neatly wrapped on outer (-X_cap) drum strictly outside staartbalk!
    for k_kr in range(7):
        zk_r = 0.285 + k_kr * 0.036
        mb.tube(drum_r + 0.003, drum_r + 0.042, zk_r, zk_r + 0.028, n=20, mat='rope')
    # Green wooden circular hub plate + slim twin red hub reinforcement rings + 8-pie red/white Zaans center medallion (IMG_2045!)
    mb.tube(drum_r + 0.003, 0.244, z_wh - 0.076, z_wh + 0.076, n=24, mat='paint')
    for zr_h0, zr_h1 in ((z_wh - 0.080, z_wh - 0.052), (z_wh + 0.052, z_wh + 0.080)):
        mb.tube(0.248, 0.278, zr_h0, zr_h1, n=32, mat='paint-red')
    # Outer hub cap plate + Zaans octagonal painted hub medallion on outer (+Z_loc = -X_cap, facing IMG_2058/2045!)
    mb.cylinder(0.148, z_wh + 0.078, z_wh + 0.115, n=8, mat='paint')
    for k_pie in range(8):
        a0_p = TAU * k_pie / 8 + 0.030
        a1_p = TAU * (k_pie + 1) / 8 - 0.030
        p_mat = 'paint-red' if (k_pie % 2 == 0) else 'paint-light'
        ri_p, ro_p = 0.016, 0.125
        z_p0, z_p1 = z_wh + 0.118, z_wh + 0.128
        mb.hexa([
            (ri_p * math.cos(a0_p), ri_p * math.sin(a0_p), z_p0), (ro_p * math.cos(a0_p), ro_p * math.sin(a0_p), z_p0),
            (ro_p * math.cos(a1_p), ro_p * math.sin(a1_p), z_p0), (ri_p * math.cos(a1_p), ri_p * math.sin(a1_p), z_p0),
            (ri_p * math.cos(a0_p), ri_p * math.sin(a0_p), z_p1), (ro_p * math.cos(a0_p), ro_p * math.sin(a0_p), z_p1),
            (ro_p * math.cos(a1_p), ro_p * math.sin(a1_p), z_p1), (ri_p * math.cos(a1_p), ri_p * math.sin(a1_p), z_p1),
        ], None, p_mat)
    # Twin parallel slimmer dark-maroon outer rims straddling the 24 green spokes (4K IMG_2045 & IMG_2058)
    for zr_o0, zr_o1 in ((z_wh - 0.056, z_wh - 0.026), (z_wh + 0.026, z_wh + 0.056)):
        mb.tube(ww_r - 0.044, ww_r, zr_o0, zr_o1, n=48, mat='paint-red')
    nsp = V['winding_wheel.spokes']
    for k in range(nsp):
        a = TAU * k / nsp
        ca, sa = math.cos(a), math.sin(a)
        # Green spoke passes cleanly BETWEEN the twin parallel outer rims (z in [z_wh-0.019, z_wh+0.019] -> 7 mm clear!)
        mb.beam((0.248 * ca, 0.248 * sa, z_wh), ((ww_r - 0.003) * ca, (ww_r - 0.003) * sa, z_wh),
                0.038, 0.036, up=(0, 0, 1), mat='paint')
        # Small maroon rim-tie bolt heads on outer faces of twin rims at every spoke
        for sgn_rb in (-1, 1):
            mb.cylinder(0.009, z_wh + sgn_rb * 0.058, z_wh + sgn_rb * 0.066, n=6,
                        m=translate(((ww_r - 0.022) * ca, (ww_r - 0.022) * sa, 0.0)), mat='paint-red')
        if k % 2 == 0:
            # 12 alternating spokes carry white-painted protruding handle tips (spaken, 4K IMG_2045 & IMG_2058!)
            mb.beam(((ww_r + 0.004) * ca, (ww_r + 0.004) * sa, z_wh), ((ww_r + 0.165) * ca, (ww_r + 0.165) * sa, z_wh),
                    0.032, 0.032, up=(0, 0, 1), mat='paint-light')
    M.obj('winding-wheel', mb, frame(foot, (-1, 0, 0), (0, 0, 1)), parent=cap, in_cap=True,
          props=dict(dims=f"d {V['winding_wheel.diameter']:.2f} m, radial axle (-X_cap), slim twin maroon rims, drum r {drum_r:.2f} m + 7 kruireep coils, {nsp} spokes ({nsp // 2} white-tipped spaken), Zaans hub medallion",
                     confidence=M.conf('winding_wheel.diameter', 'winding_wheel.spokes', 'winding_wheel.drum_radius'), axis_gltf=[0, 1, 0]))

    # ------------------------------------------------------------------ upright shaft and its wheels
    if 'upright_shaft.foot_above_floor' in V:
        foot_z = floors['floor-1'] + V['upright_shaft.foot_above_floor']
        if abs(foot_z - V['upright_shaft.foot_z']) > 1e-3:
            raise SystemExit(f'upright_shaft.foot_z ({V["upright_shaft.foot_z"]}) out of date: it is {foot_z:.4f}')
    else:
        foot_z = V['upright_shaft.foot_z']
    us_top = z_w + 0.65
    F_us = frame((0, 0, foot_z), (0, 0, 1), (1, 0, 0))
    mb = MeshBuilder()
    sec = V['upright_shaft.section']
    us_cr = corner_r(sec / 2)
    mb.cylinder(us_cr, 0.003, us_top - foot_z, n=8, mat='drive-shaft', phase=math.pi / 8)
    # Wrought-iron clamping bands (ijzeren banden) + bolted tightening lugs wrapping 2 mm outside octagonal upright shaft
    for z_band in (0.12, 0.56, V['lantern.z'] - foot_z + 0.62, V['lantern.z'] - foot_z + 1.12, z_w - foot_z - 0.50):
        if 0.05 < z_band < (us_top - foot_z - 0.15):
            mb.tube(us_cr + 0.002, us_cr + 0.022, z_band - 0.034, z_band + 0.034, n=8, mat='drive-iron', phase=math.pi / 8)
            for sgn_l in (-1, 1):
                # Compact clamping lug ears + through-bolt proud of band face (max r=0.280 -> >=140 mm clear of shaft-up track!)
                mb.box((0.020, 0.038, 0.052), center=(sgn_l * (us_cr + 0.033), 0.0, z_band), mat='drive-iron')
                mb.cylinder(0.011, -0.034, 0.034, n=6,
                            m=translate((sgn_l * (us_cr + 0.034), 0.0, z_band)) @ Matrix.Rotation(math.pi / 2, 4, 'X'), mat='drive-iron')
    us = M.obj('upright-shaft', mb, F_us,
               props=dict(dims=f"{foot_z:.2f}-{us_top:.2f} m, {sec:.2f} m octagonal", confidence='estimated', axis_gltf=[0, 1, 0],
                          rotation='counter-clockwise from above; angle = 65/32 x windshaft (relative to the cap) + cap yaw'))

    # wallower (bovenbonkelaar — Molen De Kat, bovenwiel bovenbonkelaar[_1].jpg): 32 crown-chamfered radial cogs,
    # bored oak disc, underside interlocking `#` kruisarmen + square timber hub clamping cheeks + iron cotters,
    # projecting underside cog-tail tenons + pale horizontal cross locking pegs (spieën), iron rim hoops & wedges!
    wd, wt = V['wallower.disc']
    r_w_body = Rw - tc.h / 2 - tc.c
    us_bore = us_cr + 0.004
    mb = MeshBuilder()
    mb.tube(us_bore, r_w_body, -wt / 2, wt / 2, n=32, mat='cap-wallower-oak')
    # Twin wrought-iron rim reinforcement rings sitting 2 mm clear of top & bottom disc faces
    mb.tube(r_w_body - 0.062, r_w_body - 0.006, wt / 2 + 0.002, wt / 2 + 0.016, n=32, mat='drive-iron')
    mb.tube(r_w_body - 0.050, r_w_body - 0.006, -wt / 2 - 0.014, -wt / 2 - 0.002, n=32, mat='drive-iron')
    G.radial_cogs(mb, teeth['wallower'], Rw, tc, -V['brake_wheel.face_width'] / 2, V['brake_wheel.face_width'] / 2,
                  phase=ph_w, mat='drive-cogs', crown_chamfer=0.012)
    # Underside flush solid oak plank web disk (Commons c-bovenwiel, est.) + heavy `#` kruisarmen + clamping cheeks!
    z_wd0, z_wd1 = -wt / 2 - 0.036, -wt / 2 - 0.003
    mb.tube(us_bore + 0.004, r_w_body - 0.056, z_wd0, z_wd1, n=32, mat='cap-wallower-oak')
    G.arms(mb, 0.35, r_w_body - 0.060, z_wd0 - 0.096, z_wd0 - 0.003, 0.112, 0.305, mat='cap-wallower-oak', interlock=True)
    # Wrought-iron cotter tie-pins locking the `#` crossing arm intersections on underside (bovenwiel_bovenbonkelaar.jpg!)
    for sx_c in (-1, 1):
        for sy_c in (-1, 1):
            mb.box((0.076, 0.016, 0.020), center=(sx_c * 0.305, sy_c * 0.305, z_wd0 - 0.108), mat='drive-iron')
    # Dense ring of projecting downward cog-tail tenon pairs + pale horizontal wooden cross-wedges (spieën — c-bovenwiel!)
    r_wten = r_w_body - 0.108
    for k_wt in range(teeth['wallower']):
        aw = ph_w + TAU * k_wt / teeth['wallower']
        wx_t, wy_t = r_wten * math.cos(aw), r_wten * math.sin(aw)
        # Skip any tenon whose envelope would overlap the heavier `#` arms (|x| or |y| in [0.210, 0.405])
        if (0.210 < abs(wx_t) < 0.405) or (0.210 < abs(wy_t) < 0.405):
            continue
        mb.box((0.044, 0.040, 0.072), center=(r_wten, 0.0, z_wd0 - 0.040), m=rot_z(aw), mat='drive-cogs')
        for sgn_wp in (-1, 1):
            mb.box((0.018, 0.026, 0.022), center=(r_wten, sgn_wp * 0.036, z_wd0 - 0.052), m=rot_z(aw), mat='wood-dusted')
    # Underside heavy square timber clamping cheeks + pale oak packing strips gripping upright shaft (bovenwiel_bovenbonkelaar.jpg!)
    z_ck0, z_ck1 = z_wd0 - 0.232, z_wd0 - 0.100
    for sgn_ck in (-1, 1):
        # X-running cheek pair (|x|<=0.238 clear of Y-pair inner face 0.244!)
        mb.box((0.476, 0.074, z_ck1 - z_ck0), center=(0.0, sgn_ck * 0.282, 0.5 * (z_ck0 + z_ck1)), mat='cap-wallower-oak')
        mb.box((0.150, 0.016, 0.034), center=(0.0, sgn_ck * 0.329, z_ck0 + 0.042), mat='wood-dusted')
        # Y-running cheek pair
        mb.box((0.074, 0.476, z_ck1 - z_ck0), center=(sgn_ck * 0.282, 0.0, 0.5 * (z_ck0 + z_ck1)), mat='cap-wallower-oak')
        mb.box((0.016, 0.150, 0.034), center=(sgn_ck * 0.329, 0.0, z_ck0 + 0.042), mat='wood-dusted')
    # Upper bored octagonal hub collar + wooden locking wedges (wiggen) above & below
    mb.tube(us_bore, 0.32, wt / 2 + 0.002, 0.26, n=8, mat='cap-wallower-oak', phase=math.pi / 8)
    G.shaft_wedges(mb, us_cr, -0.435, z_ck0 - 0.004, count=8, mat='cap-wallower-oak', phase=math.pi / 8)
    G.shaft_wedges(mb, us_cr, 0.262, 0.40, count=8, mat='cap-wallower-oak', phase=math.pi / 8)
    M.obj('wallower', mb, F_w, parent=us,
          props=dict(teeth=teeth['wallower'], dims=f"pitch d {2 * Rw:.2f} m at {z_w:.2f} m, # kruisarmen, cog-tail spieën + hub cheeks",
                     confidence='estimated', axis_gltf=[0, 1, 0]))

    # lantern (15 collared staves, chamfered oak discs with slim flush iron tire hoops, 8 top locking wedges — IMG_2037 f246 4K)
    p_st = V['gears.pitch_stone']
    ts = G.Tooth(p_st, hf, tr, tt)
    Rl = G.pitch_radius(teeth['lantern'], p_st)
    Rs = G.pitch_radius(teeth['stone-wheel-n'], p_st)
    if 'lantern.above_floor' in V:
        z_l = floors['floor-1'] + V['lantern.above_floor']
        if abs(z_l - V['lantern.z']) > 1e-3:
            raise SystemExit(f'lantern.z ({V["lantern.z"]}) out of date: it is {z_l:.4f}')
    else:
        z_l = V['lantern.z']
    sd, sl = V['lantern.stave']
    dov, dth = V['lantern.disc']
    F_l = frame((0, 0, z_l), (0, 0, 1), (1, 0, 0))
    mb = MeshBuilder()
    G.staves(mb, teeth['lantern'], Rl, sd, -sl / 2, sl / 2, mat='drive-iron', sides=16, collar=True)
    r_ld = Rl + dov
    # Chamfered chalk-dusted oak lantern discs (core + recessed outer bevel rims, slim single flush iron tire hoop per disc)
    for z_d0, z_d1 in ((-sl / 2 - dth, -sl / 2), (sl / 2, sl / 2 + dth)):
        mb.tube(us_bore, r_ld - 0.012, z_d0, z_d1, n=36, mat='drive-oak-pale')
        mb.tube(r_ld - 0.010, r_ld, z_d0 + 0.012, z_d1 - 0.012, n=36, mat='drive-oak-pale')
        mb.tube(r_ld + 0.002, r_ld + 0.010, z_d0 + 0.018, z_d1 - 0.018, n=36, mat='drive-iron')
    # Low flush stave pin washers + compact nuts ringing outer oak disc face (4K IMG_2037 f246 — no oversized lugs!)
    r_pin_l = Rl + 0.068
    for k_st in range(teeth['lantern']):
        a_st = TAU * k_st / teeth['lantern']
        sx_p, sy_p = r_pin_l * math.cos(a_st), r_pin_l * math.sin(a_st)
        m_st = translate((sx_p, sy_p, 0.0))
        mb.cylinder(0.016, sl / 2 + dth + 0.002, sl / 2 + dth + 0.010, n=6, m=m_st, mat='drive-iron')
        mb.cylinder(0.016, -sl / 2 - dth - 0.010, -sl / 2 - dth - 0.002, n=6, m=m_st, mat='drive-iron')
    # 8 wooden locking wedges (wiggen) round upright shaft above top disc + compact banded oak neck below bottom disc!
    G.shaft_wedges(mb, us_cr, sl / 2 + dth, sl / 2 + dth + 0.22, count=8, mat='drive-oak-pale', phase=math.pi / 8)
    mb.tube(us_cr + 0.008, us_cr + 0.046, -sl / 2 - dth - 0.125, -sl / 2 - dth - 0.004, n=36, mat='drive-oak-pale')
    mb.tube(us_cr + 0.048, us_cr + 0.058, -sl / 2 - dth - 0.095, -sl / 2 - dth - 0.052, n=36, mat='drive-iron')
    M.obj('lantern', mb, F_l, parent=us,
          props=dict(teeth=teeth['lantern'], dims=f"pitch d {2 * Rl:.2f} m, 15 collared staves d {sd * 100:.1f} cm, chamfered flush-hooped oak discs", confidence='estimated', axis_gltf=[0, 1, 0]))
    layout.update(lantern_radius=Rl, stone_wheel_radius=Rs, lantern_z=z_l)

    # lower wallower (21 keyed downward face cogs + 21 upper cog-tail butts, stepped oak disc, smooth flush waist hoop — IMG_2037 f018/f246 4K!)
    p_k = V['gears.pitch_kap']
    tk = G.Tooth(p_k, hf, *V['gears.kap_cog_thickness_frac'])
    Rlw = G.pitch_radius(teeth['lower-wallower'], p_k)
    Rcw = G.pitch_radius(teeth['cam-wheel'], p_k)
    z_cam = floors['floor-1'] + V['camshaft.axis_above_floor']
    z_lw = z_cam + Rcw  # the cam wheel's top pitch point = the lower wallower's pitch plane
    if abs(z_lw - V['lower_wallower.z']) > 1e-3:
        raise SystemExit(f'lower_wallower.z in dimensions.json ({V["lower_wallower.z"]}) is out of date: it is {z_lw:.4f}')
    z_face = z_lw + tk.h / 2 + tk.c
    lwd, lwt = V['lower_wallower.disc']
    lw_breadth = V['lower_wallower.cog_breadth']
    lantern_bottom = z_l - sl / 2 - dth
    if lantern_bottom < z_face + lwt + 0.05:
        raise SystemExit(f'lantern ({lantern_bottom:.2f} m) would sit on the lower wallower ({z_face + lwt:.2f} m): raise lantern.z')
    if V['camshaft.length'][0] < us_cr + 0.05:
        raise SystemExit('the camshaft inner end would hit the upright shaft: increase camshaft.length[0]')
    F_lw = frame((0, 0, z_face), (0, 0, 1), (1, 0, 0))
    mb = MeshBuilder()
    r_lw_out = Rlw + lw_breadth / 2 + 0.020
    # Stepped chalk-dusted oak disc (chamfered upper/lower shoulders + single smooth flush iron waist hoop — NO 24 radial hex bolts!)
    mb.tube(us_bore, r_lw_out - 0.012, 0.0, lwt, n=36, mat='drive-oak-pale')
    mb.tube(r_lw_out - 0.010, r_lw_out, 0.018, lwt - 0.018, n=36, mat='drive-oak-pale')
    mb.tube(r_lw_out + 0.002, r_lw_out + 0.010, 0.044, lwt - 0.044, n=36, mat='drive-iron')
    # 21 prominent wooden cog-tail tenon butts projecting cleanly up out of the top rim face (IMG_2037 f018 & f246 4K!)
    for k_t in range(teeth['lower-wallower']):
        a_t = TAU * k_t / teeth['lower-wallower']
        mb.box((0.046, 0.042, 0.038), center=(Rlw, 0.0, lwt + 0.021), m=rot_z(a_t), mat='drive-cogs')
    G.face_cogs(mb, teeth['lower-wallower'], Rlw, tk, lw_breadth, 0.0, -1, phase=0.0, mat='drive-cogs', z_back=lwt, key_mat='drive-cogs')
    M.obj('lower-wallower', mb, F_lw, parent=us,
          props=dict(teeth=teeth['lower-wallower'], dims=f"pitch d {2 * Rlw:.2f} m, 21 keyed face cogs down + upper cog butts, smooth flush waist hoop, at {z_lw:.2f} m",
                     confidence='estimated', axis_gltf=[0, 1, 0]))

    # ------------------------------------------------------------------ the two runner pairs
    D = Rl + Rs
    bed_d, bed_t = V['beds.diameter'], V['beds.thickness']
    if 'beds.above_floor' in V:
        bed_top = floors['floor-0'] + V['beds.above_floor']
        if abs(bed_top - V['beds.top_z']) > 1e-3:
            raise SystemExit(f'beds.top_z ({V["beds.top_z"]}) out of date: it is {bed_top:.4f}')
    else:
        bed_top = V['beds.top_z']
    cth, chh = V['beds.curb']
    sw_fw = V['stone_wheel.face_width']
    sw_depth, sw_thick = V['stone_wheel.rim']
    z0s, z1s = V['spindles.z_range']
    if abs(z0s - (floors['floor-0'] + 0.01)) > 1e-3:      # the spindle feet stand on floor 0: never typed apart from its key
        raise SystemExit(f'spindles.z_range[0] ({z0s}) out of date: it is {floors["floor-0"] + 0.01:.4f} (floor-0 + 0.01)')
    spsec = V['spindles.section']
    sp_diag_r = spsec * math.sqrt(0.5)  # half-diagonal of rotating square spindle (~0.212 m)
    rf_h = V['runner_frame.height']
    sw_z_offs = V.get('stone_wheel.z_offset', {})
    spindle_pos = {}
    for side in ('n', 's'):
        bv = bvec(V['spindles.bearing_deg'][side])
        S = bv * D
        spindle_pos[side] = S
        z_sw = z_l + sw_z_offs.get(side, 0.0)
        P = bv * Rl + Vector((0, 0, z_sw))
        F_sw, _ = G.orient_driven(F_l, frame((S.x, S.y, z_sw), (0, 0, -1), bv), P)
        ph = G.mesh_phase(F_l, Rl, teeth['lantern'], 0.0, F_sw, Rs, teeth[f'stone-wheel-{side}'], P)
        down = (F_sw.to_3x3() @ Vector((0, 0, 1))).z < 0
        # spindle built in F_sw local frame so its square faces align cleanly with stone-wheel hub & runner-frame collar!
        # Note: F_sw origin is at (S.x, S.y, z_sw) and local +Z points DOWN when down=True
        mb = MeshBuilder()
        # The spindle's faces carry the hood, clamps and braces: face0 is the face (world angle) nearest the face 0, and
        # to_local takes points given on those faces (faces on X/Y, world heights) into the spindle's frame.
        x_axis = F_sw.to_3x3() @ Vector((1, 0, 0))
        face0 = math.radians(HS.face0_deg(HS.NORTH if side == 'n' else HS.SOUTH, math.degrees(math.atan2(x_axis.y, x_axis.x))))
        half = spsec * 0.5
        to_local = F_sw.inverted() @ translate((S.x, S.y, 0.0)) @ rot_z(face0)
        # What the footage shows on the spindle (blender/measured/spindle.json, raw v4; mill/v4.py converts). The north is
        # chamfered below its clamp, down through the floor opening; none is seen on the south.
        with open(os.path.join(HERE, 'measured', 'spindle.json')) as fh:
            filmed = json.load(fh)
        chamfer = [(v4.on_floor(z, floors['floor-1']), v4.length(c)) for z, c in filmed['chamfer'][side]]
        mb.chamfered_shaft(half, [(z0s, 0.0), *chamfer, (z1s, 0.0)], m=to_local, mat='drive-shaft')
        # Hollow wrought-iron clamping bands wrapping 2 mm outside the square spindle (aligned in F_sw -> zero clash)
        for z_hp in (z_sw - 0.30, z_sw + 0.28):
            zh_loc = (z_sw - z_hp) if down else (z_hp - z_sw)
            mb.hollow_box((spsec + 0.032, spsec + 0.032), (spsec + 0.004, spsec + 0.004),
                          zh_loc - 0.022, zh_loc + 0.022, mat='drive-iron')
        # The wooden clamps (klemmen) under the cloth hood, with their cleats, bolt ends and hooked irons: one on the
        # north spindle, two on the south (props/klem_shape.py, measured on IMG_2052). They turn with the spindle.
        k_verts, k_faces, k_mats = KS.build(side, half / v4.SCALE)      # measured in v4, so built there ...
        k_verts = v4.local_verts(k_verts, floors['floor-1'])             # ... and converted here
        # As filmed: the north clamp's wood is chalked pale (f1756), the south's two are dark (f1860, f1972).
        klem_mat = {'wood': 'wood-chalk' if side == 'n' else 'wood-dark', 'iron': 'drive-iron'}
        mb.add(k_verts, k_faces, to_local, [klem_mat[k] for k in k_mats], uvs=grain_uvs(k_verts, k_faces))
        sp = M.obj(f'spindle-{side}', mb, F_sw,
                   props=dict(dims=f"{z1s - z0s:.2f} m long ({z0s:.2f} to {z1s:.2f} m), {spsec:.2f} m square",
                              confidence=M.conf('spindles.z_range'), axis_gltf=[0, 1, 0],
                              rotation='clockwise from above (local axis points down); angle = 15/80 x upright shaft'))
        # stone wheel (80 chamfered keyed cogs, smooth laminated double-felloe oak rim w/ 40 radial wooden cog-tail
        # wedges (spieën), compact # arm-lap washers, deep # arms & flush-seated tapered oak schoren — IMG_2037 f246 4K!)
        mb = MeshBuilder()
        r_rim_out = Rs - ts.h / 2 - ts.c
        r_rim_in = r_rim_out - sw_depth
        sw_mat = 'drive-oak-warm'
        z_down = 1.0 if down else -1.0
        mb.tube(r_rim_in, r_rim_out, -sw_thick / 2, sw_thick / 2, n=64, mat=sw_mat)
        # Smooth laminated underside double-felloe ring strictly inside r_rim_out-0.130 (radially >30 mm clear of lantern disc!)
        r_step_in, r_step_out = r_rim_in + 0.010, r_rim_out - 0.130
        z_st0, z_st1 = z_down * (sw_thick / 2 + 0.003), z_down * (sw_thick / 2 + 0.038)
        mb.tube(r_step_in, r_step_out, min(z_st0, z_st1), max(z_st0, z_st1), n=64, mat=sw_mat)
        G.radial_cogs(mb, teeth[f'stone-wheel-{side}'], Rs, ts, -sw_fw / 2, sw_fw / 2, phase=ph,
                      mat='drive-cogs', r_rim_in=r_rim_in, key_mat='drive-cogs', crown_chamfer=0.009)
        # Ring of 40 chunky radial wooden cog-tail locking wedges (spieën) on underside inner rim (>150 mm clear of lantern!)
        r_pin_sw = r_rim_in + 0.052
        z_p0_sw, z_p1_sw = z_down * (sw_thick / 2 + 0.041), z_down * (sw_thick / 2 + 0.095)
        z_w0_sw, z_w1_sw = z_down * (sw_thick / 2 + 0.056), z_down * (sw_thick / 2 + 0.078)
        for k_p in range(40):
            a_p = TAU * k_p / 40 + 0.04
            mb.box((0.042, 0.026, abs(z_p1_sw - z_p0_sw)), center=(r_pin_sw, 0.0, 0.5 * (z_p0_sw + z_p1_sw)),
                   m=rot_z(a_p), mat='drive-cogs')
            # Transverse wooden locking wedge (spie) projecting cleanly on both tangential sides (2 mm clear of tenon!)
            for sg_t in (-1, 1):
                mb.box((0.018, 0.020, abs(z_w1_sw - z_w0_sw)), center=(r_pin_sw, sg_t * 0.025, 0.5 * (z_w0_sw + z_w1_sw)),
                       m=rot_z(a_p), mat=sw_mat)
        # 8 compact square wrought-iron washers & nuts on underside rim (NO large dark iron strap plates — 4K f246 & 2052 t34!)
        r_lap_sw = 0.5 * (r_step_in + r_step_out)
        for k_w in range(8):
            a_w = TAU * (k_w + 0.5) / 8
            zw0, zw1 = z_down * (sw_thick / 2 + 0.041), z_down * (sw_thick / 2 + 0.052)
            zn0, zn1 = z_down * (sw_thick / 2 + 0.054), z_down * (sw_thick / 2 + 0.072)
            mb.box((0.056, 0.056, abs(zw1 - zw0)), center=(r_lap_sw, 0.0, 0.5 * (zw0 + zw1)), m=rot_z(a_w), mat='drive-iron')
            mb.cylinder(0.018, min(zn0, zn1), max(zn0, zn1), n=6,
                        m=translate((r_lap_sw * math.cos(a_w), r_lap_sw * math.sin(a_w), 0.0)), mat='drive-iron')
        # Deeper interlocking # cross-arms (kruisarmen) visible cleanly beneath the rim (stop 64 mm inside r_rim_in!)
        za_lo = min(-sw_thick * 0.42, z_down * (sw_thick * 0.5 + 0.036))
        za_hi = max(sw_thick * 0.42, z_down * (sw_thick * 0.5 + 0.036))
        G.arms(mb, 0.36, r_rim_in, za_lo, za_hi, 0.22, 0.26, mat=sw_mat, rim_clear=0.064)
        # Heavy bored square hub collar + lower stepped corbel collar (6 mm clearance around F_sw-aligned square spindle)
        mb.hollow_box((0.74, 0.74), (spsec + 0.012, spsec + 0.012), -sw_thick / 2 - 0.05, sw_thick / 2 + 0.05, mat=sw_mat)
        z_cb0, z_cb1 = z_down * (sw_thick / 2 + 0.054), z_down * (sw_thick / 2 + 0.165)
        mb.hollow_box((0.50, 0.50), (spsec + 0.012, spsec + 0.012), min(z_cb0, z_cb1), max(z_cb0, z_cb1), mat=sw_mat)
        # 4 oak knee-braces (schoren) from under the # cross-arms down to a foot sawn level on each spindle face, just
        # over the cloth hood, with four bolt heads in it (measured/spindle.json). The top seat on the arms is unchanged.
        br = filmed['brace']
        z_toe = v4.on_floor(br['toe_z'][side], floors['floor-1'])
        z_top = z_sw - (sw_thick * 0.5 + 0.040)
        r_face, r_toe, r_in_top, r_out_top = half + 0.002, v4.length(br['r_toe']), 0.355, 0.495
        slope = (r_out_top - r_toe) / (z_top - z_toe)
        profile = [(r_face, z_toe), (r_toe, z_toe), (r_out_top, z_top), (r_in_top, z_top),
                   (r_face, z_top - (r_in_top - r_face) / slope)]
        w_foot, w_top = (v4.length(w) for w in br['half_w'])
        half_w = [w_foot + (w_top - w_foot) * (z - z_toe) / (z_top - z_toe) for _, z in profile]
        for k_b in range(4):
            on_face = F_sw.inverted() @ translate((S.x, S.y, 0.0)) @ rot_z(face0 + k_b * math.pi / 2)
            mb.solid([[(r, sg * w, z) for (r, z), w in zip(profile, half_w)] for sg in (-1, 1)], on_face, sw_mat)
            nrm = Vector((1.0, 0.0, -slope)).normalized()
            for bolt in br['bolts_t_dz']:
                t_bolt, dz = (v4.length(a) for a in bolt)
                seat = Vector((r_toe + slope * dz, t_bolt, z_toe + dz)) + nrm * 0.0004
                mb.cylinder(v4.length(br['bolt_r']), 0.0, 0.004, n=8, m=on_face @ frame(seat, nrm, (0, 1, 0)),
                            mat='drive-iron')
        M.obj(f'stone-wheel-{side}', mb, F_sw, parent=sp,
              props=dict(teeth=teeth[f'stone-wheel-{side}'], dims=f"pitch d {2 * Rs:.2f} m, 80 chamfered keyed cogs, 40 underside wood spieën & flush-seated tapered schoren, {D:.2f} m from upright shaft",
                         confidence='measured', axis_gltf=[0, 1, 0]))
        # runners & runner-frame (F_sw-aligned compact hollow collar + bored axle eyes + bed clearance)
        rv = V[f'runners.{side}']
        Rr, wr = rv['diameter'] / 2, rv['width']
        trs = rv['track_radii']
        axle_z = bed_top + Rr + 0.003  # 3 mm chalk-bed running clearance under runner stones
        e1 = (F_sw.to_3x3() @ Vector((1, 0, 0))).normalized()
        F_rf = F_sw @ translate((0, 0, (z_sw - axle_z) if down else (axle_z - z_sw)))
        perp = Vector((0, 0, 1)).cross(e1)
        mb = MeshBuilder()
        # Authentic De Kat runner carriage:
        # - North pair (side == 'n'): pixel-locked to IMG_2036 f57 & f273 (review/bake/overlay_2036_vertical_frame_solve.png):
        #   * Front horizontal yoke beams at z=1.94..2.14 m (z_mid=2.04 m, h=0.20 m, perp=-1.05..+1.05 m) crossing the
        #     upper third of the stone face so the 1.80 m stone crest rises cleanly behind to z=2.60 m!
        #   * Longitudinal outer tie beams (perp=+-0.916 m, z=1.94..2.16 m) + central cross-ties at e1=0 (z=1.94..2.14 m)
        #     tying both yokes to the central spindle collar (NO vertical cheek posts at perp=+-1.02 m blocking f57!).
        #   * Narrow red-painted wrought-iron U-stirrup hanging from yoke underside (z=1.936 m) to U-bottom at z=1.32 m.
        #   * SINGLE slim diagonal oak knee brace (~8x9.5 cm) on the trailing +perp_ccw side only: (+0.72, 1.925) -> (+0.142, 1.50).
        #   * Tall vertical 12x12 cm scraper post at R=1.05 m, -76.8 deg CW from runner-n-2 (+103.2 deg CW from n-1), z=0.88..2.25 m.
        r_col_half = 0.210
        ax_r = 0.068
        zb = axle_z + Rr + 0.22
        is_open = (V['pairs.room'][side] == 'open')
        brk_mat = 'paint-red' if is_open else 'iron'
        # Split iron axle shafts extending cleanly outside central collar and protruding through outer axle stirrups
        for sgn_a, tr_a in ((1, trs[0]), (-1, trs[1])):
            e_face = tr_a + wr / 2
            p_in = S + e1 * (sgn_a * (r_col_half + 0.005)) + Vector((0, 0, axle_z))
            p_out = S + e1 * (sgn_a * (e_face + 0.180)) + Vector((0, 0, axle_z))
            mb.cylinder(ax_r, 0.0, (p_out - p_in).length, n=16, m=frame(p_in, e1 * sgn_a, (0, 0, 1)), mat='iron')
            # Vertical iron linchpin outside the outer stirrup (6 mm clear of axle cylinder)
            p_pin = S + e1 * (sgn_a * (e_face + 0.154))
            for z_pa, z_pb in ((axle_z + ax_r + 0.006, axle_z + 0.138), (axle_z - 0.138, axle_z - ax_r - 0.006)):
                mb.beam(p_pin + Vector((0, 0, z_pa)), p_pin + Vector((0, 0, z_pb)), 0.022, 0.022, up=tuple(e1), mat='iron')
        F_col = Matrix((
            (e1.x, perp.x, 0.0, S.x),
            (e1.y, perp.y, 0.0, S.y),
            (0.0,  0.0,    1.0, 0.0),
            (0.0,  0.0,    0.0, 1.0),
        ))
        def _chamfer_beam(pa, pb, w_b, h_b, ch_b, up_v, mat_b):
            """Watertight 8-sided chamfered timber beam (beveled edges matching hand-hewn oak in IMG_2036 f57 & rr_t11.5)."""
            dv = pb - pa
            L_b = dv.length
            if L_b < 1e-5:
                return
            ez = dv / L_b
            u0 = Vector(up_v)
            ex = u0.cross(ez)
            if ex.length < 1e-5:
                ex = Vector((1, 0, 0)).cross(ez)
            ex.normalize()
            ey = ez.cross(ex).normalized()
            hw, hh = w_b * 0.5, h_b * 0.5
            c = min(ch_b, hw * 0.35, hh * 0.35)
            prof = [
                (-hw + c, -hh), (hw - c, -hh), (hw, -hh + c), (hw, hh - c),
                (hw - c, hh), (-hw + c, hh), (-hw, hh - c), (-hw, -hh + c),
            ]
            r0 = [tuple(pa + ex * px + ey * py) for px, py in prof]
            r1 = [tuple(pb + ex * px + ey * py) for px, py in prof]
            faces = [tuple(range(7, -1, -1)), tuple(range(8, 16))]
            for k_f in range(8):
                kn = (k_f + 1) % 8
                faces.append((k_f, kn, 8 + kn, 8 + k_f))
            mb.add(r0 + r1, faces, None, mat_b)

        if is_open:
            z_yoke, yoke_h, yoke_half = bed_top + 1.24, 0.176, 1.03  # slimmer chamfered pale-oak yoke (IMG_2036 f57!)
            # Bored wooden centre collar aligned with e1/perp (z = axle_z-0.36..bed_top+1.42 m)
            mb.hollow_box((2 * r_col_half, 2 * r_col_half), (spsec + 0.012, spsec + 0.012),
                          axle_z - 0.36, bed_top + 1.42, m=F_col, mat='wood-chalk')
            # Outer longitudinal side tie beams (slimmer chamfered 6.8 x 17.6 cm, cleanly clear of stone & scraper post)
            e_tie_neg = -(trs[1] + wr / 2 + 0.050)
            e_tie_pos = +(trs[0] + wr / 2 + 0.050)
            for sgn_t in (-1, 1):
                _chamfer_beam(S + perp * (0.916 * sgn_t) + e1 * e_tie_neg + Vector((0, 0, z_yoke)),
                              S + perp * (0.916 * sgn_t) + e1 * e_tie_pos + Vector((0, 0, z_yoke)),
                              0.068, yoke_h, 0.014, (0, 0, 1), 'wood-chalk')
            # Central transverse cross-tie beams at e1=0 linking central spindle collar to outer side beams
            for sgn_t in (-1, 1):
                _chamfer_beam(S + perp * (sgn_t * (r_col_half + 0.004)) + Vector((0, 0, z_yoke)),
                              S + perp * (sgn_t * 0.876) + Vector((0, 0, z_yoke)),
                              0.130, yoke_h, 0.016, (0, 0, 1), 'wood-chalk')
            for sgn_a, tr_a in ((1, trs[0]), (-1, trs[1])):
                e_face = tr_a + wr / 2
                e_rad = e1 * sgn_a
                perp_ccw = perp * sgn_a  # 90 deg CCW from e_rad (image-right facing stone from outside!)
                e_yoke = e_face + 0.120  # e_rad = e_face + 0.055..0.185 m (slimmer 13 cm deep chamfered yoke!)
                # Front horizontal chamfered pale-oak yoke beam
                _chamfer_beam(S + e_rad * e_yoke - perp_ccw * yoke_half + Vector((0, 0, z_yoke)),
                              S + e_rad * e_yoke + perp_ccw * yoke_half + Vector((0, 0, z_yoke)),
                              0.130, yoke_h, 0.018, (0, 0, 1), 'wood-chalk')
                # Wooden saddle/pendant block between yoke underside and axle top
                p_b = S + e_rad * (e_face + 0.105)
                mb.beam(p_b + Vector((0, 0, axle_z + 0.095)), p_b + Vector((0, 0, z_yoke - yoke_h * 0.5 - 0.004)),
                        0.160, 0.068, up=tuple(e_rad), mat='wood-chalk')
                # Narrow red-painted wooden/iron U-stirrup hanging from yoke underside to U-bottom
                for sgn_c in (-1, 1):
                    pc = p_b + perp_ccw * (0.108 * sgn_c)
                    mb.beam(pc + Vector((0, 0, bed_top + 0.556)), pc + Vector((0, 0, z_yoke - yoke_h * 0.5 - 0.004)),
                            0.034, 0.044, up=tuple(e_rad), mat=brk_mat)
                mb.beam(p_b - perp_ccw * 0.125 + Vector((0, 0, bed_top + 0.536)),
                        p_b + perp_ccw * 0.125 + Vector((0, 0, bed_top + 0.536)),
                        0.044, 0.032, up=(0, 0, 1), mat=brk_mat)
                # Wrought-iron axle-box retaining strap + clamping bolts hugging outer front face of red stirrup (IMG_2036 f57!)
                # Seated 6 mm proudly in front of stirrup (e_rad + 0.036, clear of linchpin at e_face+0.154 -> e_rad + 0.049!)
                p_st = p_b + e_rad * 0.033
                for sgn_c in (-1, 1):
                    ps_v = p_st + perp_ccw * (0.108 * sgn_c)
                    mb.beam(ps_v + Vector((0, 0, bed_top + 0.552)), ps_v + Vector((0, 0, z_yoke - yoke_h * 0.5 - 0.012)),
                            0.022, 0.012, up=tuple(e_rad), mat='iron')
                    # Forged iron bolt heads clamping strap to stirrup cheeks
                    for z_bt in (bed_top + 0.64, bed_top + 1.04):
                        mb.beam(ps_v + e_rad * 0.008 + Vector((0, 0, z_bt)),
                                ps_v + e_rad * 0.020 + Vector((0, 0, z_bt)),
                                0.020, 0.020, up=(0, 0, 1), mat='iron')
                mb.beam(p_st - perp_ccw * 0.120 + Vector((0, 0, bed_top + 0.536)),
                        p_st + perp_ccw * 0.120 + Vector((0, 0, bed_top + 0.536)),
                        0.012, 0.024, up=(0, 0, 1), mat='iron')
                # SINGLE slim chamfered diagonal oak knee brace on trailing +perp_ccw side ONLY (clear of stirrup & yoke!)
                p_br_top = S + e_rad * (e_face + 0.130) + perp_ccw * 0.72 + Vector((0, 0, bed_top + 1.118))
                p_br_bot = S + e_rad * (e_face + 0.130) + perp_ccw * 0.162 + Vector((0, 0, bed_top + 0.700))
                _chamfer_beam(p_br_top, p_br_bot, 0.066, 0.080, 0.012, tuple(e_rad), 'wood-chalk')
            # Slimmer chamfered vertical 9.2 x 9.2 cm scraper post (IMG_2036 f57: R=1.030 m -> 6 mm clear of side tie beam!)
            ang_sc = math.radians(-103.2)  # CCW angle from e1 (= -76.8 deg CW from runner-n-2 = +76.8 deg CCW from -e1!)
            p_sc = S + (e1 * math.cos(ang_sc) + perp * math.sin(ang_sc)) * 1.030
            _chamfer_beam(p_sc + Vector((0, 0, bed_top + 0.08)), p_sc + Vector((0, 0, bed_top + 1.42)), 0.092, 0.092, 0.014, tuple(e1), 'wood-chalk')
        else:
            # Red Room (ref_2053_redroom.png / rr_t11.5 solved overlay): lighter open chamfered pale-oak runner carriage
            # with structural red-painted diagonal oak brace anchored cleanly at BOTH ends (axle stirrup hub -> outer drop-post)!
            z_yoke, yoke_h, yoke_half = bed_top + 1.68, 0.176, 0.74
            col0, col1 = axle_z - 0.36, zb - 0.100
            mb.hollow_box((2 * r_col_half, 2 * r_col_half), (spsec + 0.012, spsec + 0.012),
                          col0, col1, m=F_col, mat='wood-dusted')
            e_neg = -(trs[1] + wr / 2 + 0.18)
            e_pos = +(trs[0] + wr / 2 + 0.18)
            for sgn in (-1, 1):
                _chamfer_beam(S + perp * (0.29 * sgn) + e1 * e_neg + Vector((0, 0, zb)),
                              S + perp * (0.29 * sgn) + e1 * e_pos + Vector((0, 0, zb)),
                              0.115, 0.165, 0.016, (0, 0, 1), 'wood-dusted')
            for e_arm in (trs[0], -trs[1]):
                _chamfer_beam(S + e1 * e_arm - perp * (yoke_half - 0.06) + Vector((0, 0, zb + 0.145)),
                              S + e1 * e_arm + perp * (yoke_half - 0.06) + Vector((0, 0, zb + 0.145)),
                              0.130, 0.115, 0.014, (0, 0, 1), 'wood-dusted')
            for sgn_a, tr_a in ((1, trs[0]), (-1, trs[1])):
                e_face = tr_a + wr / 2
                e_rad = e1 * sgn_a
                perp_ccw = perp * sgn_a
                e_yoke = e_face + 0.116
                _chamfer_beam(S + e_rad * e_yoke - perp_ccw * yoke_half + Vector((0, 0, z_yoke)),
                              S + e_rad * e_yoke + perp_ccw * yoke_half + Vector((0, 0, z_yoke)),
                              0.125, yoke_h, 0.016, (0, 0, 1), 'wood-dusted')
                for sgn_c in (-1, 1):
                    p_tp = S + e_rad * e_yoke + perp_ccw * (0.29 * sgn_c)
                    _chamfer_beam(p_tp + Vector((0, 0, z_yoke + yoke_h * 0.5 + 0.004)),
                                  p_tp + Vector((0, 0, zb - 0.090)),
                                  0.096, 0.096, 0.012, tuple(e_rad), 'wood-dusted')
                p_b = S + e_rad * (e_face + 0.095)
                _chamfer_beam(p_b + Vector((0, 0, axle_z + 0.122)),
                              p_b + Vector((0, 0, z_yoke - yoke_h * 0.5 - 0.004)),
                              0.190, 0.066, 0.012, tuple(e_rad), 'wood-dusted')
                for sgn_c in (-1, 1):
                    pc = p_b + perp_ccw * (0.104 * sgn_c)
                    mb.beam(pc + Vector((0, 0, axle_z - 0.128)), pc + Vector((0, 0, axle_z + 0.118)),
                            0.032, 0.044, up=tuple(e_rad), mat=brk_mat)
                mb.beam(p_b - perp_ccw * 0.122 + Vector((0, 0, axle_z - 0.148)),
                        p_b + perp_ccw * 0.122 + Vector((0, 0, axle_z - 0.148)),
                        0.044, 0.030, up=(0, 0, 1), mat=brk_mat)
                # Red Room runner-frame-s: clean open oak yoke + iron hub stirrups + upper trailing brace
                # (Protruding red bar removed: 4K ref_2053_redroom.png shows the red stripe is painted on the stone itself!)
                e_br = e_face + 0.176
                _chamfer_beam(S + e_rad * e_br + perp_ccw * (-0.54) + Vector((0, 0, z_yoke - yoke_h * 0.5 - 0.005)),
                              S + e_rad * e_br + perp_ccw * (-0.155) + Vector((0, 0, axle_z + 0.16)),
                              0.068, 0.056, 0.010, tuple(e_rad), 'wood-dusted')
        rf = M.obj(f'runner-frame-{side}', mb, F_rf, parent=sp, space='world',
                   props=dict(dims=(f"runners' axle at {axle_z:.2f} m, z 1.94-2.14 m yoke, red hub stirrups, single trailing brace & scraper post"
                                    if is_open else f"runners' axle at {axle_z:.2f} m, Red Room yoke & iron hub stirrups"),
                              confidence='measured' if is_open else 'estimated', axis_gltf=[0, 1, 0],
                              room=V['pairs.room'][side]))
        spin_axis = (F_sw.to_3x3() @ Vector((0, 0, 1))).normalized()
        for i, (sgn, track) in enumerate(((1, trs[0]), (-1, trs[1])), start=1):
            er = e1 * sgn
            centre = S + er * track + Vector((0, 0, axle_z))
            F_r = frame(centre, er, (0, 0, 1))
            contact = centre - Vector((0, 0, Rr))
            v = spin_axis.cross(contact - Vector((S.x, S.y, contact.z))) + (er * (track / Rr)).cross(contact - centre)
            if v.length > 1e-6:
                raise SystemExit(f'runner {side}-{i} rolls the wrong way ({v})')
            mb = MeshBuilder()
            # Real hollow granite runner eye (r_in = 0.120 m) + iron axle bushing (r_in = 0.074 m -> 6 mm running clearance!)
            if is_open:
                face_mat = 'runner-n-face' if i == 1 else 'runner-n-face-a'
                # Separate rim core & 6 mm circular face discs (2 mm clearance -> zero multi-material shared-edge clash!)
                mb.tube(0.120, Rr, -wr / 2 + 0.008, wr / 2 - 0.008, n=40, mat='runner-n-rim')
                mb.tube(0.120, Rr - 0.002, wr / 2 - 0.006, wr / 2, n=40, mat=face_mat, cap_mat=face_mat, planar_caps=True)
                mb.tube(0.120, Rr - 0.002, -wr / 2, -wr / 2 + 0.006, n=40, mat=face_mat, cap_mat=face_mat, planar_caps=True)
            else:
                mb.tube(0.120, Rr, -wr / 2, wr / 2, n=40, mat='red-runner')
            mb.tube(ax_r + 0.006, 0.116, -wr / 2 - 0.02, wr / 2 + 0.02, n=16, mat='iron')
            mass = 2.7 * math.pi * Rr * Rr * wr
            r_name = M.obj(f'runner-{side}-{i}', mb, F_r, parent=rf,
                           props=dict(track_radius_m=round(track, 4), runner_radius_m=round(Rr, 4),
                                      dims=f"d {2 * Rr:.2f} m x {wr:.2f} m, ~{mass:.1f} t granite, track r {track:.2f} m",
                                      confidence='estimated', axis_gltf=[0, 1, 0],
                                      rotation='rolls: spin = spindle rate x track_radius_m / runner_radius_m, positive about its own axis'))
            # Match blender/projection/runner_uv.py exact 0..1 projection chart on flat runner faces (0% degenerate!)
            # AND preserve pre-projection metric tileable UVs at TEXCOORD_2 (UVMap_Grain, uv2_scale_m=[1.0, 1.0])!
            if is_open:
                r_me = M.objs[r_name].data
                if r_me.uv_layers:
                    uv0_r = r_me.uv_layers[0].data
                    if len(r_me.uv_layers) < 2:
                        r_me.uv_layers.new(name='UVMap_Lightmap')
                    if len(r_me.uv_layers) < 3:
                        r_me.uv_layers.new(name='UVMap_Grain')
                    uv2_r = r_me.uv_layers[2].data
                    for li in range(len(uv0_r)):
                        uv2_r[li].uv = (uv0_r[li].uv[0], uv0_r[li].uv[1])
                    for poly in r_me.polygons:
                        mat_nm = r_me.materials[poly.material_index].name if poly.material_index < len(r_me.materials) else ''
                        if 'runner' in mat_nm and 'rim' not in mat_nm:
                            if abs(poly.normal.z) > 0.5:
                                for li in poly.loop_indices:
                                    vco = r_me.vertices[r_me.loops[li].vertex_index].co
                                    uv2_r[li].uv = (vco.x, vco.y)
                                    uv0_r[li].uv = (0.5 + 0.475 * vco.y / Rr, 0.5 + 0.475 * vco.x / Rr)
                    fm_ob = M.mats[face_mat]
                    if 'library' in fm_ob:
                        lib_d = dict(fm_ob['library'].to_dict())
                        lib_d['uv2_scale_m'] = [1.0, 1.0]
                        fm_ob['library'] = lib_d
                    r_me.update()
        # sweeps (turn with the frame, 20 mm clear above bed, vertical hanger posts + adjustment ropes)
        mb = MeshBuilder()
        sw_wood_mat = 'wood-chalk' if is_open else 'wood-dusted'
        z_sw_top = (bed_top + 1.146) if is_open else (zb + 0.080)
        if is_open:
            for sgn, (r0, r1) in ((1, (0.34, 0.80)), (-1, (0.68, bed_d / 2 - 0.10))):
                p0 = S + perp * sgn * r0 + e1 * 0.14 * sgn
                p1 = S + perp * sgn * r1 - e1 * 0.22 * sgn
                mb.beam(p0 + Vector((0, 0, bed_top + 0.19)), p1 + Vector((0, 0, bed_top + 0.19)), 0.06, 0.34, mat=sw_wood_mat)
                mid = (p0 + p1) / 2
                # Vertical hanger post in the e1-clear corridor between runners, stopping 6 mm below cross-tie beams (bed_top+1.152)
                post_xy = S + perp * (sgn * 0.56)
                mb.beam(post_xy + Vector((0, 0, bed_top + 0.38)), post_xy + Vector((0, 0, z_sw_top)),
                        0.075, 0.075, up=tuple(e1), mat=sw_wood_mat)
                # Diagonal strut from sweeper blade top to hanger post foot (5 mm clear of post & blade)
                mb.beam(mid + Vector((0, 0, bed_top + 0.37)), post_xy + Vector((0, 0, bed_top + 0.52)),
                        0.06, 0.06, mat=sw_wood_mat)
                # Sweeper lift/adjustment rope running cleanly beside the hanger post (55 mm offset along e1 -> <= 7 mm clear)
                rope_xy = post_xy + e1 * (sgn * 0.055)
                mb.cylinder(0.011, bed_top + 0.38, z_sw_top - 0.002, n=8, m=translate((rope_xy.x, rope_xy.y, 0.0)), mat='rope')
        else:
            # Red Room sweeps-n (rr_t11.5 4K): sculpted curved wooden outer plow (strijker) + outer rim-scraper +
            # twin-cheek slotted pegged vertical guide posts + horizontal runner-frame tie arms + braided hemp hoist rope!
            for sgn, is_outer in ((1, False), (-1, True)):
                post_xy = S + perp * (sgn * 0.62)
                # Slotted twin-cheek vertical guide post (22 mm open vertical slot + 3 horizontal wooden pegs / pinnen!)
                for sg_ck in (-1, 1):
                    ck_xy = post_xy + e1 * (sg_ck * 0.026)
                    mb.beam(ck_xy + Vector((0, 0, bed_top + 0.36)), ck_xy + Vector((0, 0, z_sw_top)),
                            0.026, 0.076, up=tuple(e1), mat=sw_wood_mat)
                # Horizontal top tie arm bridging slotted guide post (perp * +-0.62) cleanly to runner-frame-n beam (perp * +-0.29, 6 mm clear!)
                mb.beam(S + perp * (sgn * 0.354) + Vector((0, 0, zb)),
                        S + perp * (sgn * 0.580) + Vector((0, 0, zb)),
                        0.080, 0.080, up=(0, 0, 1), mat=sw_wood_mat)
                for z_pg in (bed_top + 0.68, bed_top + 1.04, bed_top + 1.40):
                    mb.beam(post_xy - e1 * 0.068 + Vector((0, 0, z_pg)),
                            post_xy + e1 * 0.068 + Vector((0, 0, z_pg)),
                            0.020, 0.022, up=(0, 0, 1), mat=sw_wood_mat)
                # Thicker braided hemp hoist rope (ophaaltouw) hanging cleanly clear of wooden pegs (+8 mm clear -> PASS!)
                rope_xy = post_xy + e1 * (sgn * 0.090)
                mb.cylinder(0.014, bed_top + 0.36, z_sw_top - 0.004, n=8, m=translate((rope_xy.x, rope_xy.y, 0.0)), mat='rope')
                mb.tube(0.016, 0.026, bed_top + 0.38, bed_top + 0.45, n=8, m=translate((rope_xy.x, rope_xy.y, 0.0)), mat='rope')
                if is_outer:
                    # Sculpted 4-segment curved oak outer plow (strijker) sweeping pigment cleanly along the inner curb
                    plow_pts = [
                        S + perp * (sgn * 0.64) + e1 * (sgn * 0.14),
                        S + perp * (sgn * 0.86) + e1 * (sgn * 0.06),
                        S + perp * (sgn * 1.04) - e1 * (sgn * 0.08),
                        S + perp * (sgn * 1.15) - e1 * (sgn * 0.25),
                    ]
                    for pa_p, pb_p in zip(plow_pts, plow_pts[1:]):
                        dv_p = (pb_p - pa_p).normalized()
                        mb.beam(pa_p + dv_p * 0.004 + Vector((0, 0, bed_top + 0.135)),
                                pb_p - dv_p * 0.004 + Vector((0, 0, bed_top + 0.135)),
                                0.054, 0.210, up=(0, 0, 1), mat=sw_wood_mat)
                    # Outer rim-scraper wooden blade skimming +15 mm clear above the low wide bed-s apron (r=1.25..1.345 < 1.385!)
                    p_rs0 = S + perp * (sgn * (bed_d / 2 + 0.022)) - e1 * (sgn * 0.14)
                    p_rs1 = S + perp * (sgn * (bed_d / 2 + 0.112)) - e1 * (sgn * 0.20)
                    mb.beam(p_rs0 + Vector((0, 0, bed_top + 0.205)), p_rs1 + Vector((0, 0, bed_top + 0.205)),
                            0.044, 0.105, up=(0, 0, 1), mat=sw_wood_mat)
                    # Strut tying curved outer plow & rim-scraper cleanly to slotted guide post foot
                    mb.beam(plow_pts[1] + Vector((0, 0, bed_top + 0.265)),
                            post_xy + Vector((0, 0, bed_top + 0.48)), 0.056, 0.056, mat=sw_wood_mat)
                    mb.beam(p_rs0 + Vector((0, 0, bed_top + 0.268)),
                            post_xy + Vector((0, 0, bed_top + 0.56)), 0.048, 0.048, mat=sw_wood_mat)
                else:
                    # Inner curved oak gathering sweep returning pigment from center bore toward runner track
                    p0 = S + perp * (sgn * 0.34) + e1 * (sgn * 0.14)
                    p1 = S + perp * (sgn * 0.80) - e1 * (sgn * 0.18)
                    mb.beam(p0 + Vector((0, 0, bed_top + 0.165)), p1 + Vector((0, 0, bed_top + 0.165)),
                            0.056, 0.28, up=(0, 0, 1), mat=sw_wood_mat)
                    mid = (p0 + p1) * 0.5
                    mb.beam(mid + Vector((0, 0, bed_top + 0.312)),
                            post_xy + Vector((0, 0, bed_top + 0.50)), 0.056, 0.056, mat=sw_wood_mat)
        M.obj(f'sweeps-{side}', mb, F_rf, parent=rf, space='world',
              props=dict(dims=('2 sweeps with vertical hanger posts & lift ropes' if is_open
                               else 'curved oak outer plow (strijker), outer rim-scraper, slotted pegged guide posts & hemp hoist rope'),
                         confidence='estimated'))
        # bed, pedestal and curb (fixed, real bored eye for rotating square spindle, non-overlapping curb & pedestal)
        mb = MeshBuilder()
        bed_eye_r = sp_diag_r + 0.015  # ~0.227 m bore gives 15 mm clearance around rotating square spindle corners
        ped_top = bed_top - bed_t
        if is_open:
            # IMG_2036 sculpted chalk bed: smooth pale-grey plastered cylindrical pedestal (chalk-bed-curb:curb, r=1.11 m,
            # matching the exact 1.11 m pedestal radius anchored in cameras_2036_director.json!), 8 angled oak knee-brace
            # legs supporting the overhanging bed rim, swept chalk top & pale chalk-whitened curb rim + flared top lip.
            r_ped = 1.11
            z_bed_bot = z0_fl + 0.722
            mb.tube(bed_eye_r, r_ped, z0_fl + 0.004, z_bed_bot - 0.004, n=40, mat='chalk-curb', m=translate((S.x, S.y, 0)))
            mb.tube(bed_eye_r, bed_d / 2, z_bed_bot, bed_top - 0.024, n=48, mat='chalk-curb', m=translate((S.x, S.y, 0)))
            mb.tube(bed_eye_r, bed_d / 2, bed_top - 0.022, bed_top, n=48, mat='chalk-bed', m=translate((S.x, S.y, 0)))
            # Sleek pale chalk-whitened curb band (21 cm tall) + crisp flared overhanging top lip + lower reveal collar
            mb.tube(bed_d / 2 + 0.003, bed_d / 2 + 0.085, z0_fl + 0.740, z0_fl + 0.954, n=48, mat='chalk-curb', m=translate((S.x, S.y, 0)))
            mb.tube(bed_d / 2 + 0.003, bed_d / 2 + 0.135, z0_fl + 0.958, z0_fl + 1.008, n=48, mat='chalk-curb', m=translate((S.x, S.y, 0)))
            mb.tube(bed_d / 2 + 0.003, bed_d / 2 + 0.105, z0_fl + 0.718, z0_fl + 0.736, n=48, mat='chalk-curb', m=translate((S.x, S.y, 0)))
            # 8 angled oak knee-brace legs with carpenter-cut flat horizontal feet (z=z0+0.005) and top shoulders (z=z_bed_bot-0.006)
            for k_leg in range(8):
                ang_l = math.pi / 8 + TAU * k_leg / 8
                rad = Vector((math.cos(ang_l), math.sin(ang_l), 0.0))
                tan_l = Vector((-math.sin(ang_l), math.cos(ang_l), 0.0))
                hw = 0.055
                # Bottom 4 CCW from above: inner-right, outer-right, outer-left, inner-left at z=z0+0.005
                b0, b1 = r_ped + 0.015, r_ped + 0.115
                t0, t1 = bed_d / 2 - 0.060, bed_d / 2 + 0.045
                c_leg = [
                    S + rad * b0 - tan_l * hw + Vector((0, 0, z0_fl + 0.005)),
                    S + rad * b1 - tan_l * hw + Vector((0, 0, z0_fl + 0.005)),
                    S + rad * b1 + tan_l * hw + Vector((0, 0, z0_fl + 0.005)),
                    S + rad * b0 + tan_l * hw + Vector((0, 0, z0_fl + 0.005)),
                    S + rad * t0 - tan_l * hw + Vector((0, 0, z_bed_bot - 0.006)),
                    S + rad * t1 - tan_l * hw + Vector((0, 0, z_bed_bot - 0.006)),
                    S + rad * t1 + tan_l * hw + Vector((0, 0, z_bed_bot - 0.006)),
                    S + rad * t0 + tan_l * hw + Vector((0, 0, z_bed_bot - 0.006)),
                ]
                mb.hexa([(p.x, p.y, p.z) for p in c_leg], None, 'wood-chalk')
        else:
            # Red Room bed-s (rr_t11.5 4K): lower flush wide red-dusted wooden apron curb (max r=1.372 < 1.385 red-room wall!)
            if ped_top > z0_fl + 0.01:
                mb.tube(bed_eye_r, bed_d / 2 - 0.12, z0_fl + 0.003, ped_top - 0.002, n=36, mat='wood-dusted', m=translate((S.x, S.y, 0)))
            mb.tube(bed_eye_r, bed_d / 2, ped_top, bed_top, n=48, mat='red-bed', m=translate((S.x, S.y, 0)))
            # Lower stepped curb skirt + broader flush beveled outer apron rim (z top = bed_top + 0.132 m vs old +0.22 m!)
            mb.tube(bed_d / 2 + 0.003, bed_d / 2 + 0.078, bed_top - 0.20, bed_top + 0.106, n=48, mat='red-bed', m=translate((S.x, S.y, 0)))
            mb.tube(bed_d / 2 + 0.081, bed_d / 2 + 0.142, bed_top - 0.04, bed_top + 0.106, n=48, mat='red-bed', m=translate((S.x, S.y, 0)))
            mb.tube(bed_d / 2 + 0.010, bed_d / 2 + 0.132, bed_top + 0.109, bed_top + 0.132, n=48, mat='red-bed', m=translate((S.x, S.y, 0)))
        bed_name = M.obj(f'bed-{side}', mb, Matrix.Identity(4), space='world',
                         props=dict(dims=f"d {bed_d:.2f} m x {bed_t:.2f} m, top at {bed_top:.2f} m",
                                    confidence=M.conf('beds.diameter', 'beds.top_z')))
        # Smooth cylindrical wall normals on open-pair plastered drum & chalk curb (sharp 90-deg cap rims & flat wood struts)
        if is_open:
            import bmesh as _bm_bed
            me_bed = M.objs[bed_name].data
            chalk_slots = {si for si, mt_b in enumerate(me_bed.materials)
                           if mt_b and (mt_b.get('library') or {}).get('material') == 'chalk-bed-curb'}
            for p_b in me_bed.polygons:
                p_b.use_smooth = (p_b.material_index in chalk_slots and abs(p_b.normal.z) < 0.5)
            bm_b = _bm_bed.new()
            bm_b.from_mesh(me_bed)
            for e_b in bm_b.edges:
                if len(e_b.link_faces) == 2:
                    f0_b, f1_b = e_b.link_faces
                    e_b.smooth = (f0_b.smooth and f1_b.smooth and f0_b.normal.angle(f1_b.normal) < math.radians(35.0))
            bm_b.to_mesh(me_bed)
            bm_b.free()
            me_bed.update()
        # wervelbalk on the stage floor: raised 4 mm above floor-2, slotted around the spindle top with full swing
        # clearance (+-4.5 deg around scharnierpunt), and separated wood/iron/rope sub-parts (zero internal clash)
        zf2 = floors['floor-2'] + 0.004
        hinge_wb = S - perp * 1.35 + Vector((0, 0, zf2 + 0.16))
        free_wb = S + perp * 1.35 + Vector((0, 0, zf2 + 0.16))
        # Spindle sweeps +-1.35*sin(4.5 deg) = +-0.106 m along bv relative to wervelbalk; build slotted yoke around S
        sp_half = sp_diag_r + 0.018
        slot_bv = sp_half + 0.125  # clears spindle even through full +-4.5 deg swing!
        mb = MeshBuilder()
        # Split wervelbalk main oak beam into hinge-side and free-side halves flanking the slotted yoke
        mb.beam(hinge_wb + perp * 0.08, S - perp * (sp_half + 0.02) + Vector((0, 0, zf2 + 0.16)), 0.30, 0.31, up=(0, 0, 1), mat='wood-dusted')
        mb.beam(S + perp * (sp_half + 0.02) + Vector((0, 0, zf2 + 0.16)), free_wb, 0.30, 0.31, up=(0, 0, 1), mat='wood-dusted')
        # Twin side cheek beams + front/rear yoke cross-headers bridging cleanly across the slotted bearing opening (strictly outside +-slot_bv!)
        for sgn_c in (-1, 1):
            yc = S + bv * (sgn_c * (slot_bv + 0.06)) + Vector((0, 0, zf2 + 0.16))
            mb.beam(yc - perp * (sp_half + 0.015), yc + perp * (sp_half + 0.015), 0.10, 0.31, up=(0, 0, 1), mat='wood-dusted')
            # Transverse yoke tie-arms connecting each cheek beam back to the main wervelbalk beam (<= 4 mm clear!)
            for sgn_p in (-1, 1):
                p_yk0 = S + perp * (sgn_p * (sp_half + 0.065)) + bv * (sgn_c * 0.154) + Vector((0, 0, zf2 + 0.16))
                p_yk1 = S + perp * (sgn_p * (sp_half + 0.065)) + bv * (sgn_c * (slot_bv + 0.105)) + Vector((0, 0, zf2 + 0.16))
                mb.beam(p_yk0, p_yk1, 0.085, 0.30, up=(0, 0, 1), mat='wood-dusted')
        # Hinge pin plate cleanly at scharnierpunt (2 mm clear of beam end & floor-2)
        mb.cylinder(0.055, zf2 + 0.002, zf2 + 0.36, n=12, m=translate((hinge_wb.x, hinge_wb.y, 0)), mat='iron')
        # Slotted iron bearing shoe sitting on top of the cheek beams, clearing spindle + swing
        for sgn_c in (-1, 1):
            yc = S + bv * (sgn_c * (slot_bv + 0.05)) + Vector((0, 0, zf2 + 0.35))
            mb.beam(yc - perp * (sp_half + 0.02), yc + perp * (sp_half + 0.02), 0.08, 0.06, up=(0, 0, 1), mat='iron')
        # Locking stop-block wedge (stopblok) resting 5 mm on floor-2 beside the free end (fixes 192 mm floater!)
        sb_pos = S + perp * 0.85 + bv * 0.24 + Vector((0, 0, zf2 + 0.068))
        mb.beam(sb_pos - perp * 0.26, sb_pos + perp * 0.20, 0.11, 0.13, up=(0, 0, 1), mat='wood-dusted')
        # Vertical pivoting lever arm (lichtboom) rising from top of free end (2 mm above beam top)
        lev_bot = S + perp * 1.15 + Vector((0, 0, zf2 + 0.32))
        lev_top = lev_bot - bv * 0.35 + Vector((0, 0, 1.98))
        mb.beam(lev_bot, lev_top, 0.11, 0.13, up=tuple(bv), mat='wood-dusted')
        # Guide posts + twin horizontal guide rails cleanly flanking the lever arm (zero overlap)
        for sgn_g, ph in ((-0.65, 1.25), (0.65, 2.25)):
            gp = S + perp * 1.25 + bv * sgn_g
            mb.beam(gp + Vector((0, 0, zf2 + 0.002)), gp + Vector((0, 0, zf2 + ph)), 0.11, 0.11, up=tuple(perp), mat='wood-dusted')
        for sgn_r in (-0.13, 0.13):
            rp = S + perp * (1.25 + sgn_r) + Vector((0, 0, zf2 + 0.92))
            mb.beam(rp - bv * 0.58, rp + bv * 0.58, 0.055, 0.13, up=(0, 0, 1), mat='wood-dusted')
            # Short horizontal standoff cleats bridging guide posts (+/-0.65) to flanking rails (<= 4 mm clear!)
            for sgn_g in (-0.65, 0.65):
                p_cl0 = S + perp * (1.25 + math.copysign(0.059, sgn_r)) + bv * (sgn_g - math.copysign(0.055, sgn_g)) + Vector((0, 0, zf2 + 0.92))
                p_cl1 = S + perp * (1.25 + math.copysign(0.098, sgn_r)) + bv * (sgn_g - math.copysign(0.055, sgn_g)) + Vector((0, 0, zf2 + 0.92))
                mb.beam(p_cl0, p_cl1, 0.045, 0.09, up=(0, 0, 1), mat='wood-dusted')
        # Upper wooden pulley block (takel) beside pulley post + operating ropes (<= 5 mm clear of post & wood, 0 clash!)
        pul = S + perp * 1.25 + bv * 0.532 + Vector((0, 0, zf2 + 2.02))
        mb.box((0.16, 0.12, 0.32), center=(pul.x, pul.y, pul.z), mat='wood-dusted')
        mb.beam(lev_top + bv * 0.08, pul - bv * 0.076, 0.022, 0.022, up=(0, 0, 1), mat='rope')
        mb.beam(pul - Vector((0, 0, 0.166)), S + perp * 1.25 + bv * 0.52 + Vector((0, 0, zf2 + 0.35)), 0.022, 0.022, up=(0, 0, 1), mat='rope')
        M.obj(f'wervelbalk-{side}', mb, frame(hinge_wb, (0, 0, 1), perp), space='world',
              props=dict(dims='hinged beam 2.7 m, lever 2.1 m + pulley tackle', confidence='estimated',
                         axis_gltf=[0, 1, 0], swing_deg=4.5,
                         rotation='pivots about scharnierpunt (local +Y in glTF); ~4.5 deg disengages stone wheel from lantern'))
        layout[f'spindle_{side}'] = [S.x, S.y]

    # ------------------------------------------------------------------ the chopping tub (kapperij)
    u = bvec(V['camshaft.bearing_deg'])
    K = u * Rlw + Vector((0, 0, z_cam))
    P_k = u * Rlw + Vector((0, 0, z_lw))
    F_cw, _ = G.orient_driven(F_lw, frame(K, u, (0, 0, 1)), P_k)
    ph_cw = G.mesh_phase(F_lw, Rlw, teeth['lower-wallower'], 0.0, F_cw, Rcw, teeth['cam-wheel'], P_k)
    cs_axis = (F_cw.to_3x3() @ Vector((0, 0, 1))).normalized()
    side_v = Vector((0, 0, 1)).cross(u)
    if cs_axis.cross(side_v).z < 0:
        side_v = -side_v  # the side where the cams rise
    c0, c1 = V['camshaft.length']
    csd = V['camshaft.diameter']
    cpr = V['kapperij.cams_per_rev']
    radials = V['kapperij.chisel_radial']
    nch = V['kapperij.chisels']
    off = V['kapperij.stamper_offset']
    lift = V['kapperij.lift']
    mb = MeshBuilder()
    Fi = F_cw.inverted()
    a_loc = Fi @ (u * c0 + Vector((0, 0, K.z)))
    b_loc = Fi @ (u * c1 + Vector((0, 0, K.z)))
    z_cs0, z_cs1 = min(a_loc.z, b_loc.z), max(a_loc.z, b_loc.z)
    # Octagonal chamfered oak camshaft (IMG_2037 f018/f093, circumradius <= csd/2 = 0.250 m -> preserves all clearances!)
    # Split cleanly around the cylindrical iron-banded bearing journal at r=1.18 m (length 0.24 m, r=0.212 m)!
    r_brg = 1.18
    zb_a = (Fi @ (u * (r_brg - 0.12) + Vector((0, 0, K.z)))).z
    zb_b = (Fi @ (u * (r_brg + 0.12) + Vector((0, 0, K.z)))).z
    zj0, zj1 = min(zb_a, zb_b), max(zb_a, zb_b)
    mb.cylinder(csd / 2, z_cs0, zj0 - 0.002, n=8, phase=math.pi / 8, mat='drive-oak-pale')
    mb.cylinder(0.212, zj0, zj1, n=20, mat='drive-iron')
    mb.cylinder(csd / 2, zj1 + 0.002, z_cs1, n=8, phase=math.pi / 8, mat='drive-oak-pale')
    # Wrought-iron reinforcement hoop bands + bearing shoulder collars wrapping 2 mm outside octagonal oak shaft!
    for r_band in (c0 + 0.04, r_brg - 0.155, r_brg + 0.155, 2.26, 3.60):
        zb = (Fi @ (u * r_band + Vector((0, 0, K.z)))).z
        mb.tube(csd / 2 + 0.002, csd / 2 + 0.016, zb - 0.025, zb + 0.025, n=8, phase=math.pi / 8, mat='drive-iron')
    tappet_dir = Fi.to_3x3() @ side_v
    psi_t = math.atan2(tappet_dir.y, tappet_dir.x)  # camshaft-local angle of the horizontal toward the stampers
    r_cam = V['kapperij.cam_radius']
    x_tap = math.sqrt(r_cam * r_cam - lift * lift)  # the tappet's inner end: the cam tip lets go here, at full lift
    window = math.acos(x_tap / r_cam)               # camshaft turn spent lifting
    period = TAU / cpr
    spacing = period / nch
    # Small positive start0 keeps chisel-1 clear at 0 deg AND chisel-4's upper cam (>=44.5 deg) clear under vertical lift
    start0 = 0.008
    lift_share = window / period
    if abs(lift_share - V['kapperij.lift_share']) > 5e-4:
        raise SystemExit(f'kapperij.lift_share in dimensions.json ({V["kapperij.lift_share"]}) != the cam geometry ({lift_share:.4f})')
    cam_phase = {}
    for i in range(nch):
        zc = (Fi @ (u * radials[i] + Vector((0, 0, K.z)))).z
        start = start0 + spacing * i       # camshaft angle (from rest) at which chisel i starts to rise
        base = psi_t - start
        cam_phase[i] = math.degrees(start)
        for k in range(cpr):
            a = base + TAU * k / cpr
            e = Vector((math.cos(a), math.sin(a), 0))
            t = Vector((-math.sin(a), math.cos(a), 0))
            cs = []
            # Exact octagonal shaft surface radius along angle a (n=8, phase=pi/8 -> flats at k*pi/4!)
            a_oct = ((a - math.pi / 8) % (math.pi / 4)) - math.pi / 8
            r_oct_a = (csd / 2) * math.cos(math.pi / 8) / max(0.92, math.cos(a_oct))
            for z in (zc - 0.04, zc + 0.04):
                zv = Vector((0, 0, z))
                # Leading root hugs octagon surface (+3 mm -> <= 5 mm connectivity!), trailing root clears octagon circumradius
                cs += [e * (csd / 2 + 0.002) - t * 0.14 + zv, e * r_cam - t * 0.018 + zv,
                       e * r_cam + zv, e * (r_oct_a + 0.003) + zv]
            mb.hexa(cs, None, 'drive-oak-pale')
    cshaft = M.obj('camshaft', mb, F_cw,
                   props=dict(dims=f"{c1 - c0:.2f} m, d {csd:.2f} m, axis {K.z:.2f} m, {cpr} cams per chisel, iron hoops",
                              confidence='estimated', axis_gltf=[0, 1, 0],
                              rotation='positive about its own axis; angle = 21/47 x upright shaft'))
    mb = MeshBuilder()
    cw_depth, cw_thick = V['cam_wheel.rim']
    r_rim_out = Rcw - tk.h / 2 - tk.c
    r_rim_in = r_rim_out - cw_depth
    r_cw_tip = Rcw + tk.h / 2  # 1.052 m — matches measured white west felloe rim outer radius (1.05 +- 0.03 m)
    # Republished IMG_2052 (d122ab2, +2.92 deg oct-yaw): stepped Dutch crown-felloe cam wheel matching measured s=0.511..0.709 m (mid 0.610 m)!
    # - East cog-bearing rim body: s=0.500..0.568 m, r=0.777..0.947 m, carrying 47 radial cogs on s=0.500..0.565 m (r=0.951..1.052 m)
    #   meshing cleanly with lower-wallower (Rlw=0.451 m, r_max=0.531 m) while eliminating the ENE strip toward the upright shaft!
    # - West solid white felloe rim: s=0.570..0.709 m (+39 mm WSW of lower-wallower!), full outer radius r=0.777..1.052 m!
    s_sign = 1.0 if cs_axis.dot(u) > 0 else -1.0
    dz_rim = s_sign * (0.610 - Rlw)
    ze_a, ze_b = s_sign * (0.500 - Rlw), s_sign * (0.568 - Rlw)
    zw_a, zw_b = s_sign * (0.570 - Rlw), s_sign * (0.709 - Rlw)
    zcog_a, zcog_b = s_sign * (0.500 - Rlw), s_sign * (0.565 - Rlw)
    zcog0, zcog1 = min(zcog_a, zcog_b), max(zcog_a, zcog_b)
    # East cog-bearing inner felloe + west full-radius crown felloe (2 mm axial gap -> zero internal clash!)
    mb.tube(r_rim_in, r_rim_out, min(ze_a, ze_b), max(ze_a, ze_b), n=56, mat='drive-oak-pale')
    mb.tube(r_rim_in, r_cw_tip, min(zw_a, zw_b), max(zw_a, zw_b), n=56, mat='drive-oak-pale')
    G.radial_cogs(mb, teeth['cam-wheel'], Rcw, tk, zcog0, zcog1, phase=ph_cw,
                  mat='drive-cogs', r_rim_in=r_rim_in, key_mat='drive-cogs', crown_chamfer=0.008)
    # Wooden cog-tail tenon cleats + cross-wedges on WEST rim face (+s_sign, s=0.711..0.731 m) ONLY (east face carries the cogs!)
    arm_off_cw = 0.325
    r_cw_mid = 0.5 * (r_rim_in + r_cw_tip)
    arm_angles_cw = []
    for sx_a in (-1, 1):
        for sy_a in (-1, 1):
            y_rim = math.sqrt(max(0.01, r_cw_mid * r_cw_mid - arm_off_cw * arm_off_cw))
            arm_angles_cw.append(math.atan2(sy_a * y_rim, sx_a * arm_off_cw))
            arm_angles_cw.append(math.atan2(sy_a * arm_off_cw, sx_a * y_rim))
    z_wface = s_sign * (0.709 - Rlw)
    for k_w in range(teeth['cam-wheel']):
        a_w = ph_cw + TAU * k_w / teeth['cam-wheel']
        if any(abs((a_w - aa + math.pi) % TAU - math.pi) < 0.14 for aa in arm_angles_cw):
            continue
        r_cl = 0.930
        zc_0 = z_wface + s_sign * 0.002
        zc_1 = z_wface + s_sign * 0.022
        mb.box((0.056, 0.034, abs(zc_1 - zc_0)), center=(r_cl, 0.0, 0.5 * (zc_0 + zc_1)),
               m=rot_z(a_w), mat='drive-cogs')
        z_pg = z_wface + s_sign * 0.014
        for sg_t in (-1, 1):
            mb.box((0.016, 0.018, 0.014), center=(r_cl, sg_t * 0.029, z_pg), m=rot_z(a_w), mat='drive-oak-pale')
    # Compact square iron washers + nuts at the 8 # arm-to-rim overlaps on west face
    zw_0, zw_1 = z_wface + s_sign * 0.002, z_wface + s_sign * 0.010
    zn_0, zn_1 = z_wface + s_sign * 0.012, z_wface + s_sign * 0.024
    for aa in arm_angles_cw:
        for dr_b in (-0.042, 0.042):
            rb_lap = r_cw_mid + dr_b
            mb.box((0.052, 0.052, abs(zw_1 - zw_0)), center=(rb_lap, 0.0, 0.5 * (zw_0 + zw_1)),
                   m=rot_z(aa), mat='drive-iron')
            mb.cylinder(0.017, min(zn_0, zn_1), max(zn_0, zn_1), n=6,
                        m=translate((rb_lap * math.cos(aa), rb_lap * math.sin(aa), 0.0)), mat='drive-iron')
    # Chunkier interlocking Dutch `#` crossing arms (kruisarmen, 0.175 m wide, centered in rim s=0.520..0.670 m!)
    arm_half_t = 0.075
    G.arms(mb, csd / 2 + 0.004, r_rim_in, dz_rim - arm_half_t, dz_rim + arm_half_t, 0.175, arm_off_cw,
           mat='drive-oak-pale', rim_clear=0.064, interlock=True)
    # 8 heavy arm-to-rim clamp washers & hex bolt heads at the `#` arm roots on both faces (tucked inside s=0.496..0.694 m!)
    for sgn_f in (-1, 1):
        za_w0 = dz_rim + sgn_f * (arm_half_t + 0.002)
        za_w1 = dz_rim + sgn_f * (arm_half_t + 0.010)
        za_n0 = dz_rim + sgn_f * (arm_half_t + 0.012)
        za_n1 = dz_rim + sgn_f * (arm_half_t + 0.024)
        for sx_a in (-1, 1):
            for sy_a in (-1, 1):
                bx_a, by_a = sx_a * arm_off_cw, sy_a * arm_off_cw
                mb.box((0.056, 0.056, abs(za_w1 - za_w0)), center=(bx_a, by_a, 0.5 * (za_w0 + za_w1)), mat='drive-iron')
                mb.cylinder(0.020, min(za_n0, za_n1), max(za_n0, za_n1), n=6, m=translate((bx_a, by_a, 0)), mat='drive-iron')
    M.obj('cam-wheel', mb, F_cw, parent=cshaft,
          props=dict(teeth=teeth['cam-wheel'], dims=f"pitch d {2 * Rcw:.2f} m, 47 chamfered keyed cogs, stepped oak felloe, continuous wood spieën & arm-lap square washers", confidence='estimated', axis_gltf=[0, 1, 0]))

    ss_w, ss_d = V['kapperij.stamper_section']
    tub_d, tub_h, tub_base_rel = V['kapperij.tub']
    tub_base = z0_fl + tub_base_rel
    tip_z = tub_base + 0.10
    frame_mb = MeshBuilder()
    F_cam_align = Matrix((
        (u.x, side_v.x, 0.0, 0.0),
        (u.y, side_v.y, 0.0, 0.0),
        (0.0, 0.0,      1.0, 0.0),
        (0.0, 0.0,      0.0, 1.0),
    ))
    for i in range(nch):
        cpos = u * radials[i] + side_v * off
        mb = MeshBuilder()
        st_top = K.z + 0.75
        # Plain rectangular oak stamper pole descending cleanly from guide breast (IMG_2053 f1629/f1634: plain timber poles
        # with slim straight forged-iron chisel shanks & flared beveled blades into the red-rimmed tub — no stacked blocks!)
        mb.box((ss_w, ss_d, st_top - (tip_z + 0.560)), center=(0, 0, (st_top + tip_z + 0.560) / 2),
               m=translate((cpos.x, cpos.y, 0.0)) @ F_cam_align, mat='kapperij-beam')
        c_u = side_v if i == nch - 1 else u
        c_v = -u if i == nch - 1 else side_v
        # Compact iron-banded socket neck + straight dark forged-iron chisel shank (tip_z + 0.184 .. 0.556 m, 2 mm clear!)
        mb.beam(Vector((cpos.x, cpos.y, tip_z + 0.500)), Vector((cpos.x, cpos.y, tip_z + 0.556)), 0.070, 0.088, up=tuple(c_u), mat='tub-iron')
        mb.beam(Vector((cpos.x, cpos.y, tip_z + 0.184)), Vector((cpos.x, cpos.y, tip_z + 0.496)), 0.046, 0.068, up=tuple(c_u), mat='tub-iron')
        # Flared beveled forged chisel blade edge at bottom (half_w=0.046 clears tapered tub inner wall by >=46 mm!)
        blade = []
        for z, half_w, half_t in ((tip_z, 0.046, 0.007), (tip_z + 0.180, 0.036, 0.024)):
            blade += [(cpos.x - half_w * c_u.x - half_t * c_v.x, cpos.y - half_w * c_u.y - half_t * c_v.y, z),
                      (cpos.x + half_w * c_u.x - half_t * c_v.x, cpos.y + half_w * c_u.y - half_t * c_v.y, z),
                      (cpos.x + half_w * c_u.x + half_t * c_v.x, cpos.y + half_w * c_u.y + half_t * c_v.y, z),
                      (cpos.x - half_w * c_u.x + half_t * c_v.x, cpos.y - half_w * c_u.y + half_t * c_v.y, z)]
        mb.hexa(blade, None, 'tub-iron')
        # Tappet starts 3 mm outside wooden stem
        tp0 = cpos - side_v * (ss_d / 2 + 0.003)
        tp1 = u * radials[i] + side_v * x_tap
        mb.beam(tp0 + Vector((0, 0, K.z + 0.081)), tp1 + Vector((0, 0, K.z + 0.081)), 0.09, 0.15, mat='kapperij-beam')
        M.obj(f'chisel-{i + 1}', mb, translate((cpos.x, cpos.y, tip_z)), space='world',
              props=dict(nl='stampermes', en=f'chopping chisel {i + 1}', what='Lifted by the cams and dropped into the tub; it moves straight up and down (local +Y in glTF).',
                         cams_per_rev=cpr, lift_m=lift, lift_share=round(lift_share, 4), cam_radius_m=r_cam,
                         cam_phase_deg=round(cam_phase[i], 2), mass_kg=V['kapperij.chisel_mass'],
                         lift_profile=('phi = (camshaft angle - cam_phase_deg) mod (360 / cams_per_rev), in degrees from rest; '
                                       'while phi < lift_share * 360 / cams_per_rev the chisel rides the cam: height = cam_radius_m * sin(phi); '
                                       'then it falls freely back to 0 (its rest position in this file)'),
                         dims=f"{ss_w:.2f} x {ss_d:.2f} m stamper, 400 kg", confidence='measured', axis_gltf=[0, 1, 0]))
    # Chopping tub + ratchet geometry constants (IMG_2053 f1226/f1239/f1485/f1521/f1629 + 2053/points.ply):
    # Tapered coopered staves (0.94 m base -> 1.02 m top rim, h=0.58 m above z=0.19 m -> rim top z=0.77 m) + 32-tooth ratchet ring (1.07 m outer dia)
    tc_r = (radials[0] + radials[-1]) / 2.0
    tc_xy = u * tc_r + side_v * off
    r_tub_top = tub_d / 2.0               # 0.510 m (1.02 m rim outer dia)
    r_tub_bot = tub_d / 2.0 - 0.040       # 0.470 m (0.94 m base outer dia)
    r_rin = r_tub_bot + 0.006             # 0.476 m (6 mm clear outside base staves!)
    r_rout = r_tub_bot + 0.065            # 0.535 m (1.07 m ratchet outer dia)
    # Guide frame (IMG_2053 f1226/f1485/f1629 + 2053/points.ply): heavy front-flanking oak cheek posts (r=2.34 & 3.74, s=0.42..0.66 m,
    # 55 mm clear of ratchet ring & 13 cm clear behind kapperij-rope-1) on stepped floor sill plinths + front guide breast plank (z=1.68..2.34 m)
    r_lo = tc_r - 0.70
    r_hi = tc_r + 0.70
    s_post = off - 0.16                   # 0.54 m (s = 0.42..0.66 m, matching real front-flanking cheek posts in 2053 cloud!)
    z_sill_top = z0_fl + 0.130
    f1_soff = floors['floor-1'] - V['floors.thickness'] - V['floors.beam_section'][1] - 0.006
    for rr, r_s0, r_s1 in ((r_lo, 2.20, 2.48), (r_hi, 3.60, 3.90)):
        # Stepped timber floor sill plinth cleanly beneath each cheek post (25 mm clear of tub ratchet & 10 mm clear of stamperpotten!)
        p_sill = u * (0.5 * (r_s0 + r_s1)) + side_v * (off - 0.24)
        frame_mb.box((r_s1 - r_s0, 0.40, z_sill_top - (z0_fl + 0.004)), center=(0, 0, 0.5 * (z_sill_top + z0_fl + 0.004)),
                     m=translate((p_sill.x, p_sill.y, 0.0)) @ F_cam_align, mat='kapperij-beam')
        pp = u * rr + side_v * s_post
        frame_mb.box((0.22, 0.24, f1_soff - (z_sill_top + 0.002)), center=(0, 0, 0.5 * (f1_soff + z_sill_top + 0.002)),
                     m=translate((pp.x, pp.y, 0.0)) @ F_cam_align, mat='kapperij-beam')
        # Wrought-iron post tie plates cleanly below/above front guide breast (z0+1.58 & z0+2.42, 2 mm proud of post front face)
        for z_tp in (z0_fl + 1.58, z0_fl + 2.42):
            frame_mb.box((0.228, 0.012, 0.065), center=(0, -0.128, z_tp),
                         m=translate((pp.x, pp.y, 0.0)) @ F_cam_align, mat='tub-iron')
    # Deep front & rear timber guide breast: front breast plank laps cleanly 5 mm in front of cheek posts (s=0.355..0.415, 6.5 cm clear of kapperij-rope-1),
    # backed by an inner front guide beam (s=0.43..0.57) and rear guide beam (s=0.808..0.898) spanning cleanly between cheek posts!
    r_span_rear0, r_span_rear1 = r_lo + 0.113, r_hi - 0.113
    r_span_front0, r_span_front1 = r_lo - 0.110, r_hi + 0.110
    s_front_plank = s_post - 0.120 - 0.035  # 0.385 m (thickness 0.060 -> s=0.355..0.415, 5 mm clear of post front s=0.420!)
    frame_mb.beam(u * r_span_front0 + side_v * s_front_plank + Vector((0, 0, z0_fl + 2.01)),
                  u * r_span_front1 + side_v * s_front_plank + Vector((0, 0, z0_fl + 2.01)), 0.060, 0.66, up=(0, 0, 1), mat='kapperij-beam')
    for s_g, w_g in ((off - 0.200, 0.140), (off + ss_d / 2 + 0.055, 0.090)):
        r_g0 = (r_lo + 0.076) if s_g > off else r_span_rear0
        r_g1 = (r_hi - 0.076) if s_g > off else r_span_rear1
        frame_mb.beam(u * r_g0 + side_v * s_g + Vector((0, 0, z0_fl + 2.01)),
                      u * r_g1 + side_v * s_g + Vector((0, 0, z0_fl + 2.01)), w_g, 0.66, up=(0, 0, 1), mat='kapperij-beam')
        # Upper stabilizer rail (z0+2.54 m) + lower wrought-iron guide collar bar (z0+1.52 m, strictly clear of breast & chisels!)
        frame_mb.beam(u * r_g0 + side_v * s_g + Vector((0, 0, z0_fl + 2.54)),
                      u * r_g1 + side_v * s_g + Vector((0, 0, z0_fl + 2.54)), 0.085, 0.14, up=(0, 0, 1), mat='kapperij-beam')
        frame_mb.beam(u * r_g0 + side_v * s_g + Vector((0, 0, z0_fl + 1.52)),
                      u * r_g1 + side_v * s_g + Vector((0, 0, z0_fl + 1.52)), 0.022, 0.044, up=(0, 0, 1), mat='tub-iron')
    # Side cheek tie-blocks anchoring the 3 rear guide rails cleanly back to the twin vertical cheek posts (<= 4 mm!)
    s_rear_g = off + ss_d / 2 + 0.055
    for r_tie in (r_lo + 0.076, r_hi - 0.076):
        for z_tb, h_tb, s_end, m_tb in (
            (z0_fl + 2.01, 0.60, s_rear_g - 0.050, 'kapperij-beam'),
            (z0_fl + 2.54, 0.14, s_rear_g - 0.046, 'kapperij-beam'),
            (z0_fl + 1.52, 0.040, s_rear_g - 0.015, 'tub-iron'),
        ):
            frame_mb.beam(u * r_tie + side_v * (s_post + 0.124) + Vector((0, 0, z_tb)),
                          u * r_tie + side_v * s_end + Vector((0, 0, z_tb)), 0.070, h_tb, up=(0, 0, 1), mat=m_tb)
    # 2 rows of 4 proud square wooden mortise-and-tenon through-pegs on front face of guide breast (s=0.342, >52 mm clear of kapperij-rope-1!)
    s_front_peg = s_front_plank - 0.030 - 0.013
    for z_peg in (z0_fl + 1.84, z0_fl + 2.18):
        for r_pg in radials:
            pp_g = u * r_pg + side_v * s_front_peg
            frame_mb.box((0.056, 0.022, 0.056), center=(0, 0, z_peg),
                         m=translate((pp_g.x, pp_g.y, 0.0)) @ F_cam_align, mat='kapperij-beam')
    # Drive floor (R13): the camshaft's low bearing block, then the chisel frame as IMG_2052 shows it
    # (mill/drive_kapperij.py).  The saddle and strut that stood here are not in the footage (f1876).
    z_f1 = floors['floor-1']
    p_brg = u * r_brg
    z_sill0, z_sill1 = z_f1 + 0.004, z_cam - 0.222
    frame_mb.box((0.20, 0.72, z_sill1 - z_sill0), center=(0.0, 0.0, 0.5 * (z_sill0 + z_sill1)),
                 m=translate((p_brg.x, p_brg.y, 0.0)) @ F_cam_align, mat='wood-dusted')
    from mill import drive_kapperij
    drive_kapperij.add_upper_frame(frame_mb, V, z_f1, dict(
        centres=[u * r_c + side_v * off for r_c in radials], section=(ss_w, ss_d), top=st_top, sweep=max(lift, r_cam),
        pestle_top=K.z + 0.55))
    M.obj('kapperij-frame', frame_mb, Matrix.Identity(4), space='world',
          props=dict(dims='heavy timber guide breast w/ scalloped apron, mortise pegs, iron guide bars; above floor 1 two posts and the iron-strapped guide', confidence='measured'))
    # Tapered coopered chopping tub (0.90 m bottom -> 0.98 m top rim, h=0.68 m, Commons 'kapperij.jpg' + IMG_2053 t67.1):
    # WP-21 staves, red-stained inner lining (3 mm inside staves -> zero shared-edge clash),
    # riveted iron hoops (2 mm outside tapered staves), raised timber plinth & compact 32-tooth ratchet ring (1.03 m outer dia!)
    mb = MeshBuilder()
    tr_tub = translate((tc_xy.x, tc_xy.y, 0))
    def _taper_tube(ri0, ro0, ri1, ro1, z0, z1, mat_name, n=32):
        vs = []
        for z, ri, ro in ((z0, ri0, ro0), (z1, ri1, ro1)):
            for r in (ri, ro):
                for k in range(n):
                    a = TAU * k / n
                    vs.append((r * math.cos(a), r * math.sin(a), z))
        def _ix(zi, ri_i, k):
            return zi * 2 * n + ri_i * n + (k % n)
        fs, uvs = [], []
        rm = 0.25 * (ri0 + ro0 + ri1 + ro1)
        for k in range(n):
            a0, a1 = TAU * k / n, TAU * (k + 1) / n
            so0, so1 = 0.5 * (ro0 + ro1) * a0, 0.5 * (ro0 + ro1) * a1
            si0, si1 = 0.5 * (ri0 + ri1) * a0, 0.5 * (ri0 + ri1) * a1
            sm0, sm1 = rm * a0, rm * a1
            fs.append((_ix(0, 1, k), _ix(0, 1, k + 1), _ix(1, 1, k + 1), _ix(1, 1, k)))
            uvs.append([(so0, z0), (so1, z0), (so1, z1), (so0, z1)])
            fs.append((_ix(0, 0, k + 1), _ix(0, 0, k), _ix(1, 0, k), _ix(1, 0, k + 1)))
            uvs.append([(si1, z0), (si0, z0), (si0, z1), (si1, z1)])
            fs.append((_ix(1, 0, k), _ix(1, 1, k), _ix(1, 1, k + 1), _ix(1, 0, k + 1)))
            uvs.append([(sm0, 0.0), (sm0, ro1 - ri1), (sm1, ro1 - ri1), (sm1, 0.0)])
            fs.append((_ix(0, 1, k), _ix(0, 0, k), _ix(0, 0, k + 1), _ix(0, 1, k + 1)))
            uvs.append([(sm0, 0.0), (sm0, ro0 - ri0), (sm1, ro0 - ri0), (sm1, 0.0)])
        mb.add(vs, fs, tr_tub, mat_name, uvs=uvs)
    _taper_tube(r_tub_bot - 0.030, r_tub_bot, r_tub_top - 0.030, r_tub_top, tub_base, tub_base + tub_h, 'tub-staves')
    _taper_tube(r_tub_bot - 0.048, r_tub_bot - 0.033, r_tub_top - 0.048, r_tub_top - 0.033, tub_base, tub_base + tub_h, 'tub-interior')
    mb.cylinder(r_tub_bot - 0.051, tub_base - 0.05, tub_base + 0.06, n=32, mat='tub-interior', m=tr_tub)
    for idx_h, zh in enumerate((tub_base + 0.09, tub_base + 0.27, tub_base + tub_h - 0.07)):
        r_h0 = lerp(r_tub_bot, r_tub_top, (zh - 0.02 - tub_base) / tub_h)
        r_h1 = lerp(r_tub_bot, r_tub_top, (zh + 0.02 - tub_base) / tub_h)
        r_hm = 0.5 * (r_h0 + r_h1)
        _taper_tube(r_h0 + 0.002, r_h0 + 0.016, r_h1 + 0.002, r_h1 + 0.016, zh - 0.02, zh + 0.02, 'tub-iron')
        # Riveted overlapping iron hoop lap joint standing 2 mm proud on front face
        a_lap = math.atan2(-side_v.y, -side_v.x) + (idx_h - 1) * 0.22
        mb.box((0.008, 0.075, 0.042), center=(r_hm + 0.021, 0.0, zh), m=tr_tub @ rot_z(a_lap), mat='tub-iron')
        for dz_rv in (-0.011, 0.011):
            mb.cylinder(0.006, 0.0, 0.008, n=6,
                        m=tr_tub @ rot_z(a_lap) @ translate((r_hm + 0.026, 0.0, zh + dz_rv)) @ Matrix.Rotation(math.pi / 2, 4, 'Y'),
                        mat='tub-iron')
    n_rat = V.get('kapperij.ratchet_teeth', 32)
    # Raised timber plinth ring cleanly beneath the 32-tooth ratchet ring (z0+0.004..0.017 m -> clear of ratchet & frame posts!)
    mb.tube(r_rin - 0.010, r_rout - 0.004, z0_fl + 0.004, z0_fl + 0.017, n=32, mat='kapperij-beam', m=tr_tub)
    mb.tube(r_rin, r_rout, z0_fl + 0.02, tub_base - 0.06, n=32, mat='tub-iron', m=tr_tub)
    for k in range(n_rat):
        a0 = TAU * k / n_rat
        a1 = TAU * (k + 0.85) / n_rat
        z_r0, z_r1 = tub_base - 0.058, tub_base + 0.05
        p_in0 = Vector((tc_xy.x + r_rin * math.cos(a0), tc_xy.y + r_rin * math.sin(a0), 0))
        p_out0 = Vector((tc_xy.x + r_rout * math.cos(a0), tc_xy.y + r_rout * math.sin(a0), 0))
        p_out1 = Vector((tc_xy.x + r_rout * math.cos(a1), tc_xy.y + r_rout * math.sin(a1), 0))
        p_in1 = Vector((tc_xy.x + r_rin * math.cos(a1), tc_xy.y + r_rin * math.sin(a1), 0))
        mb.hexa([
            p_in0 + Vector((0, 0, z_r0)), p_out0 + Vector((0, 0, z_r0)),
            p_out1 + Vector((0, 0, z_r0)), p_in1 + Vector((0, 0, z_r0)),
            p_in0 + Vector((0, 0, z_r1)), p_out0 + Vector((0, 0, z_r1)),
            p_out1 + Vector((0, 0, z_r0 + 0.02)), p_in1 + Vector((0, 0, z_r0 + 0.02)),
        ], None, 'tub-iron')
    M.obj('tub', mb, translate((tc_xy.x, tc_xy.y, z0_fl)), space='world',
          props=dict(dims=f"d {tub_d:.2f} m, {tub_h:.2f} m deep, {n_rat}-tooth ratchet ring",
                     ratchet_teeth=n_rat, confidence=M.conf('kapperij.ratchet_teeth'), axis_gltf=[0, 1, 0],
                     what='Dyewood is chopped to chips in it by the falling chisels; its 32-tooth ratchet ring advances one notch per stroke.'))
    # Ratchet pawl & driving lever arm tucked cleanly beside the rear-left (+side_v) frame post (keeps left walkway open as in IMG_2053!)
    mb = MeshBuilder()
    pawl_post = u * (r_hi - 0.06) + side_v * (off + 0.56)
    pawl_tip = tc_xy + u * (r_rout * 0.72) + side_v * (r_rout * 0.72) + Vector((0, 0, tub_base + 0.02))
    mb.beam(pawl_post + Vector((0, 0, z0_fl + 0.005)), pawl_post + Vector((0, 0, z0_fl + 1.38)), 0.055, 0.055, up=tuple(u), mat='kapperij-beam')
    mb.beam(pawl_post - side_v * 0.055 + Vector((0, 0, tub_base + 0.14)), pawl_tip, 0.042, 0.052, up=(0, 0, 1), mat='tub-iron')
    mb.beam(pawl_post - side_v * 0.045 + Vector((0, 0, z0_fl + 1.30)), pawl_post - side_v * 0.22 + Vector((0, 0, z0_fl + 1.36)), 0.042, 0.050, up=(0, 0, 1), mat='kapperij-beam')
    M.obj('tub-ratchet', mb, Matrix.Identity(4), space='world',
          props=dict(dims=f'pawl & lever arm tucked by rear-left post for {n_rat}-tooth ratchet ring', confidence='estimated'))

    # Stamperpotten (2 recessed bevel-lipped mortar pots + iron-strapped oak bench + front catch trough + 2 stowed pestle stampers)
    # Measured on IMG_2053 f1226/f1485/f1521/f1671 + 2053/points.ply: block shifted -0.08 m toward -side_v (s=0.38..0.86 m) with
    # mortar bowls kept directly beneath pestle-1/2 (s=off=0.70 m, local y=+0.08 m) and bak trough at s=0.19..0.36 m, z=z0+0.52..0.74 m!
    sp_rads = V.get('stamperpotten.radial', [1.80, 2.04])
    sp_len, sp_dep, sp_h = V.get('stamperpotten.bench', [0.54, 0.48, 0.78])
    sp_y_off = -0.08
    sp_mid = u * ((sp_rads[0] + sp_rads[-1]) / 2.0) + side_v * (off + sp_y_off)
    F_sp = Matrix((
        (u.x, side_v.x, 0.0, sp_mid.x),
        (u.y, side_v.y, 0.0, sp_mid.y),
        (0.0, 0.0,      1.0, z0_fl),
        (0.0, 0.0,      0.0, 1.0),
    ))
    mb = MeshBuilder()
    mb.box((sp_len, sp_dep, sp_h - 0.003), center=(0, 0, (sp_h + 0.003) / 2), m=F_sp, mat='kapperij-beam')
    # Wrought-iron perimeter reinforcement straps wrapping 2 mm outside mortar timber block (IMG_2053 frame-02220 right!)
    for z_sb in (0.22, sp_h - 0.09):
        mb.hollow_box((sp_len + 0.022, sp_dep + 0.022), (sp_len + 0.004, sp_dep + 0.004),
                      z_sb - 0.022, z_sb + 0.022, m=F_sp, mat='tub-iron')
    y_pot = -sp_y_off  # +0.08 m in F_sp -> exact world s = off = 0.70 m directly under pestle-1/2!
    for r_p in sp_rads:
        dr_p = r_p - (sp_rads[0] + sp_rads[-1]) / 2.0
        # Stepped bevel-lipped iron mortar bowl rim
        mb.tube(0.072, 0.108, sp_h + 0.003, sp_h + 0.022, n=20, m=F_sp @ translate((dr_p, y_pot, 0.0)), mat='tub-iron')
        mb.tube(0.080, 0.104, sp_h + 0.024, sp_h + 0.044, n=20, m=F_sp @ translate((dr_p, y_pot, 0.0)), mat='tub-iron')
    f1_soff_rel = f1_soff - z0_fl
    for sgn_c in (-1, 1):
        # Side cheek boards outside iron mortar pots (clears pots +-0.228 by 24 mm!)
        mb.box((0.018, sp_dep * 0.64, 1.05), center=(sgn_c * (sp_len / 2 - 0.009), y_pot, sp_h + 0.528), m=F_sp, mat='kapperij-beam')
        # Vertical guide posts standing atop front shoulder of mortar block (z_rel=sp_h+0.003..f1_soff_rel-0.004, strictly clear of pots & east cheek post!)
        mb.box((0.068, 0.10, f1_soff_rel - (sp_h + 0.007)), center=(sgn_c * (sp_len / 2 - 0.040), -0.17, 0.5 * (f1_soff_rel + sp_h + 0.003)), m=F_sp, mat='kapperij-beam')
    # Twin upper guide rails flanking F_cam_align pestle stems cleanly (y = y_pot +- 0.130 m -> 10 mm clearance, <= 15 mm joint rule!)
    for y_gr in (y_pot - 0.130, y_pot + 0.130):
        mb.box((sp_len - 0.04, 0.08, 0.26), center=(0, y_gr, sp_h + 1.24), m=F_sp, mat='kapperij-beam')
    # Hollow open-topped catch trough (bak) mounted 4 mm outside iron reinforcement straps (sp_dep/2 + 0.011 -> 0 clash!)
    y_tr_in = -(sp_dep / 2 + 0.015)
    y_tr_out = -(sp_dep / 2 + 0.187)
    z_tr_bot, z_tr_top = 0.52, 0.74
    mb.box((0.46, 0.172, 0.028), center=(0, 0.5 * (y_tr_in + y_tr_out), z_tr_bot + 0.014), m=F_sp, mat='kapperij-beam')
    mb.box((0.46, 0.026, z_tr_top - z_tr_bot - 0.032), center=(0, y_tr_out + 0.013, 0.5 * (z_tr_bot + 0.032 + z_tr_top)), m=F_sp, mat='kapperij-beam')
    for sgn_tc in (-1, 1):
        mb.box((0.026, 0.142, z_tr_top - z_tr_bot - 0.032), center=(sgn_tc * 0.217, 0.5 * (y_tr_in + y_tr_out + 0.026), 0.5 * (z_tr_bot + 0.032 + z_tr_top)), m=F_sp, mat='kapperij-beam')
    for bx in (-0.17, 0.17):
        mb.box((0.048, 0.152, 0.068), center=(bx, 0.5 * (y_tr_in + y_tr_out), z_tr_bot - 0.038), m=F_sp, mat='kapperij-beam')
    M.obj('stamperpotten', mb, Matrix.Identity(4), space='world',
          props=dict(dims=f'{len(sp_rads)} bevel-rimmed mortar pots in iron-strapped {sp_len:.2f} x {sp_dep:.2f} x {sp_h:.2f} m block + hollow bak trough',
                     confidence=M.conf('stamperpotten.pots', 'stamperpotten.bench')))
    # Two pestle stampers aligned in (u, side_v) frame with collared iron crushing shoes & oak shaft hoop bands
    for idx, r_p in enumerate(sp_rads, start=1):
        ppos = u * r_p + side_v * off
        p_bot = z0_fl + sp_h + 0.26
        p_top = K.z + 0.55
        mb = MeshBuilder()
        mb.box((0.14, 0.16, p_top - (p_bot + 0.483)), center=(0, 0, (p_top + p_bot + 0.483) / 2),
               m=translate((ppos.x, ppos.y, 0.0)) @ F_cam_align, mat='kapperij-beam')
        mb.hollow_box((0.162, 0.182), (0.144, 0.164), p_bot + 0.52, p_bot + 0.56,
                      m=translate((ppos.x, ppos.y, 0.0)) @ F_cam_align, mat='tub-iron')
        mb.cylinder(0.088, p_bot + 0.420, p_bot + 0.480, n=16, r1=0.098, m=translate((ppos.x, ppos.y, 0)), mat='tub-iron')
        mb.cylinder(0.085, p_bot + 0.082, p_bot + 0.416, n=16, r1=0.092, m=translate((ppos.x, ppos.y, 0)), mat='tub-iron')
        mb.cylinder(0.055, p_bot, p_bot + 0.080, n=16, r1=0.085, m=translate((ppos.x, ppos.y, 0)), mat='tub-iron')
        M.obj(f'pestle-{idx}', mb, translate((ppos.x, ppos.y, p_bot)), space='world',
              props=dict(dims='0.14 x 0.16 m stamper, iron-banded with collared iron shoe', confidence='estimated', axis_gltf=[0, 1, 0]))

    # foot-bearing beam: the spoorbalk lies on floor-1 with its top where it was filmed (blender/measured/drive-floor.json);
    # the iron step bearing fills what is left under the upright shaft's foot (the shaft's height is the gear group's)
    from mill import drive_floor
    mb = MeshBuilder()
    vv = Vector((0, 0, 1)).cross(u)
    z_beam_bot = floors['floor-1'] + 0.004
    z_beam_top = v4.on_floor(drive_floor.load()['spoorbalk']['top_z'], floors['floor-1'])
    z_plate_bot, z_plate_top = z_beam_top + 0.002, foot_z - 0.004
    beam_h_sb = z_beam_top - z_beam_bot
    mb.beam(-vv * 1.15 + Vector((0, 0, (z_beam_bot + z_beam_top) / 2)),
            vv * 1.15 + Vector((0, 0, (z_beam_bot + z_beam_top) / 2)), 0.30, beam_h_sb, mat='wood-dusted')
    mb.box((0.40, 0.40, z_plate_top - z_plate_bot), center=(0, 0, (z_plate_bot + z_plate_top) / 2), mat='iron')
    M.obj('spoorbalk', mb, Matrix.Identity(4), space='world', props=dict(dims=f"foot bearing at {foot_z:.2f} m", confidence='measured'))
    layout.update(camshaft_axis_z=K.z, cam_wheel_radius=Rcw, lower_wallower_radius=Rlw, camshaft_dir=list(u), cam_side=list(side_v))

    # ------------------------------------------------------------------ the building
    build_building(M, V, rot, floors, spindle_pos, u, side_v, Rlw, Rcw, layout)

    # ------------------------------------------------------------------ WP-24b camera-projected PBR (drive-floor & kapperij/red-room)
    # floor-1 is not projected: it keeps its board tile (drive-floor-boards, 1,024 texels/m, one direction, the boards').
    # The 8.6 m footage chart drew them at 240 texels/m, across the tile's, and left the triangles past its edge wearing
    # the whole chart once every 2 m.
    # Assign exact procedural UVMap_Footage charts onto TEXCOORD_0 for projected wood/stone/floor slots (omitting
    # uv_scale_m), keeping iron hardware & floor-1 underside joists on their tiled materials and preserving valid
    # non-degenerate UVs on unprojected underside polygons (groups == 0) so degenerateShare == 0%!
    bpy.context.view_layer.update()
    proj_dir = os.path.join(HERE, 'projection')
    if proj_dir not in sys.path:
        sys.path.insert(0, proj_dir)
    import wp24b_uv  # noqa: E402
    wp24b_targets = (
        ('stone-wheel-n', 'proj-stone-wheel-n'),
        ('stone-wheel-s', 'proj-stone-wheel-s'),
        ('lantern', 'proj-lantern'),
        ('lower-wallower', 'proj-lower-wallower'),
        ('cam-wheel', 'proj-cam-wheel'),
        ('upright-shaft', 'proj-upright-shaft'),
        ('tub', 'proj-tub'),
        ('kapperij-frame', 'proj-kapperij-frame'),
        ('stamperpotten', 'proj-stamperpotten'),
        ('runner-n-1', 'proj-runner-n-1'),
        ('runner-n-2', 'proj-runner-n-2'),
        ('bed-n', 'proj-bed-n'),
    )
    def _mat_uv_scale(mat_ob):
        if mat_ob is not None and 'library' in mat_ob:
            sc = mat_ob['library'].get('uv_scale_m')
            if sc is not None:
                if hasattr(sc, '__len__') and len(sc) >= 2:
                    return (float(sc[0]), float(sc[1]))
                return (float(sc), float(sc))
        return (1.0, 1.0)

    def _set_uv2_scale(proj_mat_ob, scale_uv):
        if proj_mat_ob is not None and 'library' in proj_mat_ob:
            lib_d = dict(proj_mat_ob['library'].to_dict())
            lib_d['uv2_scale_m'] = [round(float(scale_uv[0]), 4), round(float(scale_uv[1]), 4)]
            proj_mat_ob['library'] = lib_d

    def _ensure_grain_uv_layer(me_obj):
        # Contract (docs/contract.md): index 0 = UVMap (TEXCOORD_0), index 1 = UVMap_Lightmap (TEXCOORD_1),
        # index 2 = UVMap_Grain (TEXCOORD_2). Must keep exact 0/1/2 order!
        uv0_l = me_obj.uv_layers[0]
        if len(me_obj.uv_layers) < 2:
            me_obj.uv_layers.new(name='UVMap_Lightmap')
        if len(me_obj.uv_layers) < 3:
            gr_l = me_obj.uv_layers.new(name='UVMap_Grain')
            # Seed grain layer from pre-projection tileable UV0 on all polygons
            u0d, u2d = uv0_l.data, gr_l.data
            for li in range(len(u0d)):
                u2d[li].uv = (u0d[li].uv[0], u0d[li].uv[1])
        return me_obj.uv_layers[2].data

    for part_short, slot_key in wp24b_targets:
        ob_p = M.objs.get('part:' + part_short)
        if ob_p is None or ob_p.type != 'MESH':
            continue
        _, uv_proj, groups = wp24b_uv.assign(ob_p, part_short)
        me_p = ob_p.data
        proj_mat = M.mats[slot_key]
        proj_slot_indices = []
        for si, m_sl in enumerate(me_p.materials):
            if m_sl is None:
                continue
            mn = m_sl.name.lower()
            if 'iron' in mn:
                continue
            proj_slot_indices.append(si)
        # Remove temporary UVMap_Footage layer FIRST so index 1/2 stay UVMap_Lightmap & UVMap_Grain!
        ft_layer = me_p.uv_layers.get(wp24b_uv.LAYER)
        if ft_layer is not None and len(me_p.uv_layers) > 1:
            me_p.uv_layers.remove(ft_layer)
        if proj_slot_indices and me_p.uv_layers:
            uv0 = me_p.uv_layers[0].data
            uv2 = _ensure_grain_uv_layer(me_p)
            proj_set = set(proj_slot_indices)
            keep_si = proj_slot_indices[0]
            su_t, sv_t = _mat_uv_scale(me_p.materials[keep_si])
            slot_scales = {si: _mat_uv_scale(me_p.materials[si]) for si in proj_slot_indices}
            _set_uv2_scale(proj_mat, (su_t, sv_t))
            for poly in me_p.polygons:
                if poly.material_index in proj_set:
                    su_p, sv_p = slot_scales[poly.material_index]
                    ku, kv = su_p / su_t, sv_p / sv_t
                    for li in poly.loop_indices:
                        uv2[li].uv = (uv0[li].uv[0] * ku, uv0[li].uv[1] * kv)
                    if groups[poly.index] != 0:
                        for li in poly.loop_indices:
                            uv0[li].uv = (float(uv_proj[li][0]), float(uv_proj[li][1]))
                    poly.material_index = keep_si
            me_p.materials[keep_si] = proj_mat
            # Remove redundant merged slots from highest index down (Blender's materials.pop auto-shifts poly.material_index!)
            for rem_si in sorted(proj_slot_indices[1:], reverse=True):
                me_p.materials.pop(index=rem_si)
        me_p.update()

    # WP-24c exterior camera-projected PBR wiring (blender/projection/wp24c_uv.py, 627a4f8):
    # Order shed-roof (slot 1) BEFORE shed-walls (slots 2,4) so no slot index shifts before wp24c_uv.assign() reads it!
    import wp24c_uv  # noqa: E402
    wp24c_targets = (
        ('shed-roof', 'proj-ext-shed-roof'),
        ('shed-walls', 'proj-ext-shed-walls'),
        ('thatch-body', 'proj-ext-thatch-body'),
        ('stage-deck', 'proj-ext-stage-deck'),
        ('stage-skirt', 'proj-ext-stage-skirt'),
        ('drying-shed', 'proj-ext-drying-shed'),
    )
    for target_id, slot_key in wp24c_targets:
        obj_name, allow_slots = wp24c_uv.TARGET_SPEC[target_id]
        ob_p = M.objs.get(obj_name)
        if ob_p is None or ob_p.type != 'MESH':
            continue
        _, uv_proj, groups = wp24c_uv.assign(ob_p, target_id)
        me_p = ob_p.data
        proj_mat = M.mats[slot_key]
        proj_slot_indices = [si for si in allow_slots if si < len(me_p.materials) and me_p.materials[si] is not None]
        ft_layer = me_p.uv_layers.get(wp24c_uv.LAYER)
        if ft_layer is not None and len(me_p.uv_layers) > 1:
            me_p.uv_layers.remove(ft_layer)
        if proj_slot_indices and me_p.uv_layers:
            uv0 = me_p.uv_layers[0].data
            uv2 = _ensure_grain_uv_layer(me_p)
            proj_set = set(proj_slot_indices)
            keep_si = proj_slot_indices[0]
            su_t, sv_t = _mat_uv_scale(me_p.materials[keep_si])
            slot_scales = {si: _mat_uv_scale(me_p.materials[si]) for si in proj_slot_indices}
            _set_uv2_scale(proj_mat, (su_t, sv_t))
            for poly in me_p.polygons:
                if poly.material_index in proj_set:
                    su_p, sv_p = slot_scales[poly.material_index]
                    ku, kv = su_p / su_t, sv_p / sv_t
                    for li in poly.loop_indices:
                        uv2[li].uv = (uv0[li].uv[0] * ku, uv0[li].uv[1] * kv)
                    if groups[poly.index] != 0:
                        for li in poly.loop_indices:
                            uv0[li].uv = (float(uv_proj[li][0]), float(uv_proj[li][1]))
                    poly.material_index = keep_si
            me_p.materials[keep_si] = proj_mat
            # Blender's materials.pop automatically shifts poly.material_index down for slots > rem_si!
            for rem_si in sorted(proj_slot_indices[1:], reverse=True):
                me_p.materials.pop(index=rem_si)
        me_p.update()

    # ------------------------------------------------------------------ anchors
    w = bvec(V['stage.door_bearing_deg'])
    M.anchor('ground-floor', (0, 0, floors['floor-0']), what='ground floor, on the octagon axis')
    M.anchor('view-red-room-mouth', (1.870, 0.077, z0_fl + 1.564), what='canonical f596 look-in eye pose at east mouth of Red Room gap (yaw 259.05 deg, pitch -7.86 deg)')
    M.anchor('drive-floor', (0, 0, floors['floor-1']), what='drive floor, on the octagon axis')
    M.anchor('stage-floor', (0, 0, z_stage), what='stage deck elevation on the octagon axis (decoupled from floor-2 in R11 Datum A)')
    door_r = flat_r(V['octagon.weeg_corner_r']) + 0.35
    M.anchor('stage-door', (w.x * door_r, w.y * door_r, z_stage), what='outside the stage door, on the deck')
    M.anchor('cap-centre', (0, 0, (curb_z + V['cap.top_z']) / 2), parent=cap, in_cap=True, what='inside the cap, on the axis')
    for side in ('n', 's'):
        S = spindle_pos[side]
        M.anchor(f'runners-{side}', (S.x, S.y, bed_top), what=f'centre of the {side} bed, at its top')
    M.anchor('kapperij', (tc_xy.x, tc_xy.y, tub_base + tub_h), what='top of the chopping tub')
    M.anchor('winding-wheel', foot, parent=cap, in_cap=True, what='hub of the winding wheel')
    M.anchor('mesh-brake-wallower', P_bw, parent=cap, in_cap=True, what='where the brake wheel meets the wallower')
    M.anchor('mesh-lantern-stone', bvec(V['spindles.bearing_deg']['s']) * Rl + Vector((0, 0, z_l + sw_z_offs.get('s', 0.0))), what='where the lantern meets the south stone wheel')
    M.anchor('mesh-lower-wallower-cam', P_k, what='where the lower wallower meets the cam wheel')
    M.anchor('view-water', (-15.2, -2.0, 1.7), what='eye height on the water side (Zaan bank), looking at the mill from the west')
    M.anchor('view-dyke', (V['site.dyke_x'], 6.0, V['site.dyke_crest_z'] + 1.7), what='eye height on the Kalverringdijk')
    return M, layout


# ---------------------------------------------------------------------------------------------- pieces

def cap_shell(V, M):
    """The thatched Zaanse boat-shaped cap: curb collar, flared eaves, pointed-arch roof sloping gently
    from the front gable peak (cap.top_z) toward the rounded rear (cap.rear_top_z), plus front gable/beard."""
    curb, eaves, top = V['cap.curb_z'], V['cap.eaves_z'], V['cap.top_z']
    rear_top = V.get('cap.rear_top_z', top - 0.55)
    a = V['cap.radius']           # front-to-back eaves half-length (~3.05 m)
    b = V['cap.radius'] * 0.96    # crosswise eaves half-width (~2.93 m, IMG_2068 6.18 m / 2)
    L = V['cap.ridge_half_length']
    top_r = V['octagon.thatch_profile'][-1][1]
    n = 40
    # Plan outline: slightly pointed at front (+X), softly rounded at rear (-X)
    # Ring A curb collar hugs octagon rim at rc = 2.58 m (outer 2.635 m, +20 mm clear of cap-frame max_r 2.560 m,
    # +15 mm above thatch top), leaving ~0.35..0.55 m radial overhang for Ring B coffered blue/white/red cap soffit!
    rc_collar = 2.58
    eave_xy = []
    collar_xy = []
    for k in range(n):
        th = TAU * k / n
        c, s = math.cos(th), math.sin(th)
        # Mild oval (ex=2.0) with slight rear taper so the cap stays sleek like IMG_2058 & IMG_2068
        ax_eff = a * (1.06 if c > 0 else 0.96)
        r = 1.0 / math.hypot(c / ax_eff, s / b)
        eave_xy.append((r * c, r * s))
        collar_xy.append((rc_collar * c, rc_collar * s))

    rows_collar = [
        [(x, y, curb + 0.04) for x, y in collar_xy],
        [(x, y, eaves - 0.22) for x, y in collar_xy],
    ]
    # 2. Cap eaves overhang and Zaanse boat-hull roof (fuller front shoulder clearing brake blocks cleanly,
    # with an explicit brow ring at hf=0.12 so the rear dormer tucks snugly under the overhanging thatch brow!)
    profile = [
        (1.00, 0.00),
        (0.985, 0.23),
        (0.95, 0.38),
        (0.90, 0.54),
        (0.82, 0.72),
        (0.64, 0.89),
        (0.36, 0.97),
        (0.00, 1.00),
    ]
    rows_roof = [[(x, y, curb + 0.240) for x, y in collar_xy]]
    for idx_p, (ws, hf) in enumerate(profile):
        row = []
        for k, (x, y) in enumerate(eave_xy):
            c_th = math.cos(TAU * k / n)
            # Side & rear thatch eaves lip overhangs slightly lower (~12 cm) to hood the slim curb collar
            # cleanly on IMG_2065 while keeping front (+X) at full eaves height for the baard & windshaft!
            drop_side = 0.12 * max(0.0, min(1.0, (0.55 - c_th) / 1.10)) * ((1.0 - hf) ** 2.2)
            rx = max(-L + 0.15, min(L + 0.15, x))
            t_fr = (rx - (-L + 0.15)) / max(1e-4, 2.0 * L)
            z_ridge = lerp(rear_top, top, t_fr ** 0.28)
            px = rx + (x - rx) * ws
            py = y * ws
            pz = (eaves - drop_side) + (z_ridge - (eaves - drop_side)) * hf
            row.append((px, py, pz))
        rows_roof.append(row)

    mb = MeshBuilder()
    # Ring A — Inner curb collar band (verified on the 30 Nov 2026 IMG_2058.jpeg, IMG_2065.jpeg & cap-band-4k-audit.jpg):
    # Lower dark Zaans-green ring on top of the octagon thatch + lower white + bold 3.5 cm proud red pinstripe + upper white band,
    # directly below Ring B overhanging coffered blue/white/red soffit (3 mm gaps -> zero multi-mat overlap).
    z_c0, z_c1 = curb + 0.015, curb + 0.195  # 16.065 .. 16.245 m (18.0 cm total)
    collar_bands = [
        (z_c0,          curb + 0.072, 'paint',       0.055),  # 5.7 cm Zaans-green lower curb ring
        (curb + 0.075,  curb + 0.110, 'paint-light', 0.055),  # 3.5 cm lower white stripe
        (curb + 0.113,  curb + 0.148, 'paint-red',   0.068),  # 3.5 cm bold proud horizontal red pinstripe (+13 mm proud for stage visibility!)
        (curb + 0.151,  z_c1,         'paint-light', 0.055),  # 4.4 cm upper white stripe
    ]
    for zb0, zb1, cmat, thk_c in collar_bands:
        for c in range(n):
            c1 = (c + 1) % n
            p0 = Vector((collar_xy[c][0], collar_xy[c][1], zb0))
            p1 = Vector((collar_xy[c1][0], collar_xy[c1][1], zb0))
            p2 = Vector((collar_xy[c1][0], collar_xy[c1][1], zb1))
            p3 = Vector((collar_xy[c][0], collar_xy[c][1], zb1))
            n0 = Vector((p0.x, p0.y, 0)).normalized() * thk_c
            n1 = Vector((p1.x, p1.y, 0)).normalized() * thk_c
            mb.hexa([p0, p1, p2, p3, p0 + n0, p1 + n1, p2 + n1, p3 + n0], None, cmat)

    # Ring B — Overhanging cap soffit & coffered eave-normal rafter ribs (onderkant kapoverstek, docs/cap-soffit-spec.md 1044bb2!):
    # Verified on 4K forensic audit (cap-band-4k-audit.jpg, IMG_2051 t=8.1s/9.2s & IMG_2041 t=3.5s):
    # Solid teal-blue recessed soffit bays (paint-blue), wide ~12.5 cm continuous outer white eave fascia (paint-light),
    # 11 WIDE (~13.4 cm) SQUARE-TO-CURVE (exact outward eave-normal, equal arc-length bay spacing -> zero diagonal slant!)
    # white radial ribs (klossen) per flank, each with a bold ~7.8 cm red outer end-block + small ~2.8 x 3.4 cm red inboard
    # teardrop/peg accent on the rib underside (paint-red), plus front/rear heavy white terminal returns with red cheek blocks!
    def _eave_rz(th_rad):
        cs_e, sn_e = math.cos(th_rad), math.sin(th_rad)
        ax_e = a * (1.06 if cs_e > 0 else 0.96)
        r_e = 1.0 / math.hypot(cs_e / ax_e, sn_e / b)
        z_e = eaves - 0.12 * max(0.0, min(1.0, (0.55 - cs_e) / 1.10))
        return r_e, z_e

    def _eave_pt(th_rad):
        re_p, ze_p = _eave_rz(th_rad)
        return Vector((re_p * math.cos(th_rad), re_p * math.sin(th_rad), 0.0)), re_p, ze_p

    def _soffit_z_at(xy_v):
        """Exact height of the blue soffit bottom plane at arbitrary horizontal point xy_v."""
        th_v = math.atan2(xy_v.y, xy_v.x)
        re_v, ze_v = _eave_rz(th_v)
        ro_v, zo_v = re_v - 0.030, ze_v - 0.050
        r_v = math.hypot(xy_v.x, xy_v.y)
        fv = max(0.0, min(1.0, (r_v - r_b_in) / max(1e-4, ro_v - r_b_in)))
        return lerp(z_b_in, zo_v, fv)

    r_b_in = rc_collar + 0.035   # 2.615 m (overlaps 20 mm inside Ring A outer face 2.635, +55 mm clear of cap-frame!)
    z_b_in = curb + 0.199        # 4 mm strictly above Ring A top (curb + 0.195), 19 mm below rows_roof[0] (curb + 0.240)
    ang_b0, ang_b1 = 20.0, 156.0
    n_bseg = 28
    n_bays = 12                  # 12 equal-arc-length blue bays -> 11 wide square-to-curve white ribs per flank (22 total!)
    r_rib_start = rc_collar + 0.072  # 2.652 m (4 mm strictly outside Ring A's proud 2.648 m red pinstripe!)
    for sgn_fl in (1.0, -1.0):
        # 1. Closed recessed solid blue soffit ceiling (22 mm thick slab strictly below rows_roof[0]->rows_roof[1])
        #    + 2. Wide (~12.5 cm) continuous outer white eave fascia (vertical outer rim + wide horizontal soffit border!)
        for ks in range(n_bseg):
            a0 = math.radians(sgn_fl * lerp(ang_b0, ang_b1, ks / n_bseg))
            a1 = math.radians(sgn_fl * lerp(ang_b0, ang_b1, (ks + 1) / n_bseg))
            if sgn_fl < 0:
                a0, a1 = a1, a0
            re0, ze0 = _eave_rz(a0)
            re1, ze1 = _eave_rz(a1)
            ro0, ro1 = re0 - 0.030, re1 - 0.030
            zo0, zo1 = ze0 - 0.050, ze1 - 0.050
            c0, s0 = math.cos(a0), math.sin(a0)
            c1, s1 = math.cos(a1), math.sin(a1)
            q_bot = [
                (r_b_in * c0, r_b_in * s0, z_b_in),
                (ro0 * c0,    ro0 * s0,    zo0),
                (ro1 * c1,    ro1 * s1,    zo1),
                (r_b_in * c1, r_b_in * s1, z_b_in),
            ]
            q_top = [(px, py, pz + 0.022) for (px, py, pz) in q_bot]
            mb.hexa(q_bot + q_top, None, 'paint-blue')
            # 2a. Outer vertical white fascia rim (sits 6 mm outside blue soffit ro = re-0.030, tucks up into cap thatch eave)
            rf0_in, rf0_out = re0 - 0.024, re0 + 0.014
            rf1_in, rf1_out = re1 - 0.024, re1 + 0.014
            qf_bot = [
                (rf0_in * c0,  rf0_in * s0,  zo0 - 0.044),
                (rf0_out * c0, rf0_out * s0, zo0 - 0.044),
                (rf1_out * c1, rf1_out * s1, zo1 - 0.044),
                (rf1_in * c1,  rf1_in * s1,  zo1 - 0.044),
            ]
            qf_top = [
                (rf0_in * c0,  rf0_in * s0,  zo0 + 0.026),
                (rf0_out * c0, rf0_out * s0, zo0 + 0.026),
                (rf1_out * c1, rf1_out * s1, zo1 + 0.026),
                (rf1_in * c1,  rf1_in * s1,  zo1 + 0.026),
            ]
            mb.hexa(qf_bot + qf_top, None, 'paint-light')
            # 2b. Wide horizontal white soffit fascia border (~10.5 cm inside rim -> ~12.5 cm total outer white border!)
            #     Sits strictly 5 mm below the blue soffit plane and 2 mm clear inside the vertical rim (zero internal clash!)
            rw0_in, rw0_out = re0 - 0.130, re0 - 0.026
            rw1_in, rw1_out = re1 - 0.130, re1 - 0.026
            zw0_in = _soffit_z_at(Vector((rw0_in * c0, rw0_in * s0, 0.0)))
            zw1_in = _soffit_z_at(Vector((rw1_in * c1, rw1_in * s1, 0.0)))
            qw_bot = [
                (rw0_in * c0,  rw0_in * s0,  zw0_in - 0.044),
                (rw0_out * c0, rw0_out * s0, zo0 - 0.044),
                (rw1_out * c1, rw1_out * s1, zo1 - 0.044),
                (rw1_in * c1,  rw1_in * s1,  zw1_in - 0.044),
            ]
            qw_top = [
                (rw0_in * c0,  rw0_in * s0,  zw0_in - 0.005),
                (rw0_out * c0, rw0_out * s0, zo0 - 0.005),
                (rw1_out * c1, rw1_out * s1, zo1 - 0.005),
                (rw1_in * c1,  rw1_in * s1,  zw1_in - 0.005),
            ]
            mb.hexa(qw_bot + qw_top, None, 'paint-light')

        # Helper for exact EAVE-NORMAL (90 deg square-to-curve!) vertical-walled prisms along (-N_e) from outer eave P_e
        def _eave_normal_frame(ang_rad):
            pe, re_p, ze_p = _eave_pt(ang_rad)
            da = 0.004
            pm, _, _ = _eave_pt(ang_rad - da)
            pp, _, _ = _eave_pt(ang_rad + da)
            t_e = (pp - pm).normalized()
            n_e = Vector((t_e.y, -t_e.x, 0.0)).normalized()
            if n_e.dot(pe) < 0.0:
                n_e = -n_e
            # Intersect inward normal ray (pe - s * n_e) with circular Ring A clearance radius r_rib_start
            b_q = pe.dot(n_e)
            c_q = pe.length_squared - r_rib_start * r_rib_start
            disc = max(0.0, b_q * b_q - c_q)
            s_max = max(0.18, b_q - math.sqrt(disc))
            return pe, n_e, t_e, s_max

        def _add_normal_prism(pe, n_e, t_e, s_out, s_in, half_w, z_top_off, depth_z, mat_p):
            # s_out < s_in are inward distances from outer eave point pe along (-n_e)
            p_a = pe - n_e * s_in    # inner end (near Ring A)
            p_b = pe - n_e * s_out   # outer end (near fascia)
            za_hi = _soffit_z_at(p_a) - z_top_off
            zb_hi = _soffit_z_at(p_b) - z_top_off
            pa_l = p_a - t_e * half_w
            pa_r = p_a + t_e * half_w
            pb_r = p_b + t_e * half_w
            pb_l = p_b - t_e * half_w
            # Ensure CCW bottom quad from above regardless of flank sign
            if (pb_l - pa_l).cross(pa_r - pa_l).z < 0.0:
                pa_l, pa_r = pa_r, pa_l
                pb_l, pb_r = pb_r, pb_l
            q_lo = [
                (pa_l.x, pa_l.y, za_hi - depth_z),
                (pb_l.x, pb_l.y, zb_hi - depth_z),
                (pb_r.x, pb_r.y, zb_hi - depth_z),
                (pa_r.x, pa_r.y, za_hi - depth_z),
            ]
            q_hi = [
                (pa_l.x, pa_l.y, za_hi),
                (pb_l.x, pb_l.y, zb_hi),
                (pb_r.x, pb_r.y, zb_hi),
                (pa_r.x, pa_r.y, za_hi),
            ]
            mb.hexa(q_lo + q_hi, None, mat_p)

        # Compute exact uniform ARC-LENGTH rib angles along the curved outer eave so every blue bay has equal width!
        n_lut = 240
        lut_a = [math.radians(sgn_fl * lerp(ang_b0, ang_b1, i / n_lut)) for i in range(n_lut + 1)]
        lut_p = [_eave_pt(aa)[0] for aa in lut_a]
        lut_s = [0.0]
        for i in range(n_lut):
            lut_s.append(lut_s[-1] + (lut_p[i + 1] - lut_p[i]).length)
        tot_arc = lut_s[-1]

        def _ang_at_arc(s_target):
            for i in range(n_lut):
                if lut_s[i + 1] >= s_target:
                    f_i = (s_target - lut_s[i]) / max(1e-6, lut_s[i + 1] - lut_s[i])
                    return lerp(lut_a[i], lut_a[i + 1], f_i)
            return lut_a[-1]

        # 3 & 4. 11 wide (~13.4 cm) SQUARE-TO-CURVE white radial ribs (klossen) + bold 7.8 cm red outer end-blocks
        #        + small ~2.8 x 3.4 cm red inboard teardrop/peg accents per flank (0 internal clash!)
        for kb in range(1, n_bays):
            ang_k = _ang_at_arc(tot_arc * kb / n_bays)
            pe_k, ne_k, te_k, s_max_k = _eave_normal_frame(ang_k)
            # Keep rib strictly inside the 13.0 cm wide outer white fascia (s >= 0.138 m -> 8 mm clear even on curved chord!)
            s_rib_out = 0.138
            if s_max_k > s_rib_out + 0.08:
                # Wide white rib (13.4 cm wide x 3.9 cm deep, 5 mm strictly below blue soffit)
                _add_normal_prism(pe_k, ne_k, te_k, s_rib_out, s_max_k, 0.067, 0.005, 0.039, 'paint-light')
                # Small red inboard teardrop/peg accent (~2.8 x 3.4 cm, sitting proud 4..14 mm strictly below the white rib underside!)
                _add_normal_prism(pe_k, ne_k, te_k, s_rib_out + 0.018, s_rib_out + 0.052, 0.014, 0.048, 0.010, 'paint-red')
            # Bold red outer rib end-block (~7.8 cm radially x 13.6 cm wide, sitting proud 5..21 mm strictly below the wide white fascia!)
            _add_normal_prism(pe_k, ne_k, te_k, 0.046, 0.124, 0.068, 0.049, 0.016, 'paint-red')

        # 5. Front (ang=+-17.5 deg) & Rear (ang=+-158.5 deg) heavy white terminal return beams + bold red outer cheek blocks!
        for ang_t_deg in (17.5, 158.5):
            ang_t = math.radians(sgn_fl * ang_t_deg)
            pe_t, ne_t, te_t, s_max_t = _eave_normal_frame(ang_t)
            # Heavy white terminal return board (16 cm deep, 9.6 cm thick, strictly clear of Ring A & outer red cheek!)
            _add_normal_prism(pe_t, ne_t, te_t, 0.128, s_max_t, 0.048, 0.005, 0.160, 'paint-light')
            # Bold red outer cheek block (8.0 cm radially x 10.6 cm wide x 16.4 cm deep, strictly clear of white return & outer fascia!)
            _add_normal_prism(pe_t, ne_t, te_t, 0.042, 0.122, 0.053, 0.005, 0.164, 'paint-red')
    # Roof thatch (outer skin offset +8 cm outward, outward-wound with fall-line reed UVs)
    # + inner wooden cap lining (at rows_roof, inward-wound facing visitors inside the cap),
    # skipping real openings where windshaft (front), rear dormer (achterkeuvelens), and brake-lever (rear) emerge!
    tau_c = math.radians(V['windshaft.tilt_deg'])
    z_ws_front = V['windshaft.z_at_axis'] + (a * 1.06) * math.tan(tau_c)
    r_ws_open = V['windshaft.diameter'] / 2 + 0.08
    nr_r, nc_r = len(rows_roof), len(rows_roof[0])
    # Compute smooth outward offset surface (+0.08 m) for outer thatch
    rows_out = []
    for r in range(nr_r):
        row_o = []
        for c in range(nc_r):
            p = Vector(rows_roof[r][c])
            p_prev = Vector(rows_roof[r][(c - 1) % nc_r])
            p_next = Vector(rows_roof[r][(c + 1) % nc_r])
            p_dn = Vector(rows_roof[max(0, r - 1)][c])
            p_up = Vector(rows_roof[min(nr_r - 1, r + 1)][c])
            t_c = (p_next - p_prev)
            t_r = (p_up - p_dn)
            nrm = t_c.cross(t_r)
            if nrm.length < 1e-6:
                nrm = Vector((0.0, 0.0, 1.0))
            else:
                nrm.normalize()
            if r == 0 and nrm.z < 0.0:
                nrm = Vector((nrm.x, nrm.y, 0.0)).normalized()
            row_o.append(tuple(p + nrm * 0.08))
        rows_out.append(row_o)
    v_dist = [[0.0] * nc_r for _ in range(nr_r)]
    for r in range(1, nr_r):
        for c in range(nc_r):
            v_dist[r][c] = v_dist[r - 1][c] + (Vector(rows_out[r][c]) - Vector(rows_out[r - 1][c])).length
    w_row = [[(Vector(rows_out[r][(c + 1) % nc_r]) - Vector(rows_out[r][c])).length for c in range(nc_r)] for r in range(nr_r)]
    widest_r = max(range(nr_r), key=lambda rr: sum(w_row[rr]))
    u_mid = []
    acc = 0.0
    for c in range(nc_r):
        u_mid.append(acc + 0.5 * w_row[widest_r][c])
        acc += w_row[widest_r][c]
    kept_cap = set()
    for r in range(nr_r - 1):
        for c in range(nc_r):
            c1 = (c + 1) % nc_r
            pts_in = [rows_roof[r][c], rows_roof[r][c1], rows_roof[r + 1][c1], rows_roof[r + 1][c]]
            pts_out = [rows_out[r][c], rows_out[r][c1], rows_out[r + 1][c1], rows_out[r + 1][c]]
            cx_q = sum(p[0] for p in pts_in) / 4.0
            cy_q = sum(p[1] for p in pts_in) / 4.0
            cz_q = sum(p[2] for p in pts_in) / 4.0
            # Real windshaft exit opening at front (+X)
            if cx_q > 2.0 and math.hypot(cy_q, cz_q - z_ws_front) < r_ws_open + 0.25:
                continue
            # Real brake-lever exit slot at rear (-X, y ~ -1.22, z ~ curb+0.96, clear of +-4 deg lever swing!)
            if cx_q < -1.8 and abs(cy_q - (-1.22)) < 0.42 and abs(cz_q - (curb + 0.96)) < 0.44:
                continue
            # Real rear dormer recess (achterkeuvelens, IMG_2058.jpeg): open lower rear wall bays (r==1) tucked
            # strictly under the overhanging rear thatch brow at r==2 (z ~ 16.92 m), spanning c in 17..22 (|y| <= 1.28 m).
            # Keep r==0 CLOSED all 360 deg so the eaves soffit never opens a chasm down to the stage!
            if r == 1 and 17 <= c <= 22:
                continue
            # Keep r==0 outer thatch OFF on the curved flanks (where Ring B painted blue/white/red soffit sits directly below!)
            # and tuck r==0 at rear (c=17..22) strictly inside x=-2.95 so it never grazes korte spruit (-2.996)!
            kept_cap.add((r, c))
            um = u_mid[c]
            hb, ht = 0.5 * w_row[r][c], 0.5 * w_row[r + 1][c]
            # Outer thatch face: outward-wound (skip r==0 completely — Ring B closes both flanks & rear dormer/baard close ends!)
            if r >= 1:
                mb.add(pts_out, [(0, 1, 2, 3)], None, 'thatch', uvs=[[
                    (um - hb, v_dist[r][c]), (um + hb, v_dist[r][c1]),
                    (um + ht, v_dist[r + 1][c1]), (um - ht, v_dist[r + 1][c]),
                ]])
            # Inner cap reed-thatch & rafter lining (WP-21f): inward-wound with exact fall-line metric UVs!
            mb.add(pts_in, [(0, 3, 2, 1)], None, 'cap-interior-thatch', uvs=[[
                (um - hb, v_dist[r][c]), (um - ht, v_dist[r + 1][c]),
                (um + ht, v_dist[r + 1][c1]), (um + hb, v_dist[r][c1]),
            ]])
    # Close 8 cm cap thatch edge thickness along eaves (r==1 bottom!) & all real openings (inset 3 mm off inner thatch -> 0 multi-mat overlap!)
    def _cap_in_off(r_q, c_q):
        return tuple(Vector(rows_roof[r_q][c_q]).lerp(Vector(rows_out[r_q][c_q]), 0.04))

    for (r, c) in sorted(kept_cap):
        if r == 0:
            continue
        c1 = (c + 1) % nc_r
        if r == 1 or (r - 1, c) not in kept_cap:
            mb.add([_cap_in_off(r, c), _cap_in_off(r, c1), rows_out[r][c1], rows_out[r][c]], [(0, 1, 2, 3)], None, 'thatch')
        if r == nr_r - 2 or (r + 1, c) not in kept_cap:
            mb.add([rows_out[r + 1][c], rows_out[r + 1][c1], _cap_in_off(r + 1, c1), _cap_in_off(r + 1, c)], [(0, 1, 2, 3)], None, 'thatch')
        if (r, (c - 1) % nc_r) not in kept_cap:
            mb.add([rows_out[r][c], rows_out[r + 1][c], _cap_in_off(r + 1, c), _cap_in_off(r, c)], [(0, 1, 2, 3)], None, 'thatch')
        if (r, c1) not in kept_cap:
            mb.add([_cap_in_off(r, c1), _cap_in_off(r + 1, c1), rows_out[r + 1][c1], rows_out[r][c1]], [(0, 1, 2, 3)], None, 'thatch')
    # Front gable board (voorzoom) & ornamental Zaans-green beard (baard — Molen De Kat, baard.jpg):
    # All components structurally joined (<= 4 mm) to front cap thatch with closed top gable soffit (fixes the Case #1!).
    x_front_trim = a * 1.07 + 0.16
    # Scalloped/stepped white-bordered lower baard fascia + Zaans-green main beard field + frieze + 3 red/white corbels!
    mb.box((0.07, 1.98, 0.36), center=(x_front_trim, 0, eaves + 0.28), mat='paint')
    # Green backing frieze panel behind the 3 corbels tying lower baard up to vertical cheeks (4 mm clear)
    mb.box((0.07, 1.98, 0.272), center=(x_front_trim, 0, eaves + 0.600), mat='paint')
    # White scrolled/scalloped lower border trim strips along baard underside (4 mm clear below green panel)
    for y_sc, w_sc, z_sc in ((-0.74, 0.44, eaves + 0.068), (0.0, 0.56, eaves + 0.068), (0.74, 0.44, eaves + 0.068)):
        mb.box((0.074, w_sc, 0.056), center=(x_front_trim + 0.004, y_sc, z_sc), mat='paint-light')
    # 3 iconic red-and-white corbelled beam-end blocks projecting forward along the baard upper beam line (baard.jpg!)
    for y_cb in (-0.82, 0.0, 0.82):
        mb.box((0.105, 0.22, 0.042), center=(x_front_trim + 0.091, y_cb, eaves + 0.525), mat='paint-light')
        mb.box((0.108, 0.22, 0.128), center=(x_front_trim + 0.093, y_cb, eaves + 0.614), mat='paint-red')
        mb.box((0.105, 0.22, 0.042), center=(x_front_trim + 0.091, y_cb, eaves + 0.703), mat='paint-light')
    # Upper green gable cheeks flanking windshaft opening + crisp red/white center hatch below windshaft neck (baard.jpg!)
    mb.box((0.07, 0.48, 0.396), center=(x_front_trim, 0.0, eaves + 0.938), mat='paint-red')
    for sgn_hs in (-1, 1):
        mb.box((0.074, 0.044, 0.396), center=(x_front_trim + 0.004, sgn_hs * 0.266, eaves + 0.938), mat='paint-light')
    z_top_plank_bot = z_ws_front + r_ws_open + 0.08
    z_chk0 = eaves + 0.740
    z_chk1 = z_top_plank_bot - 0.004  # meets top horizontal green plank cleanly at 4 mm (closes the 70 mm floating gap!)
    for sgn_b in (-1, 1):
        mb.box((0.08, 0.42, z_chk1 - z_chk0), center=(x_front_trim, sgn_b * (r_ws_open + 0.24), 0.5 * (z_chk0 + z_chk1)), mat='paint')
    mb.box((0.08, 1.40, 0.28), center=(x_front_trim, 0.0, z_ws_front + r_ws_open + 0.22), mat='paint')
    # Closed Zaans-green top gable soffit/canopy & twin side return cheeks tying the front plank/baard back cleanly
    # to the sloping front cap thatch (<= 5 mm contact, zero floating gap from stage deck looking up — the Case #1!)
    mb.box((0.282, 1.36, 0.26), center=(x_front_trim - 0.185, 0.0, z_ws_front + r_ws_open + 0.22), mat='paint')
    for sgn_rc in (-1, 1):
        mb.box((0.185, 0.060, 0.72), center=(x_front_trim - 0.132, sgn_rc * 0.96, eaves + 0.46), mat='paint')
    # Rear dormer (achterkeuvelens — verified directly on the 30 Nov 2026 IMG_2058.jpeg overlay):
    # Trapezoidal 3-bay white-framed dormer tucked directly under the overhanging rear thatch brow (r==2, z~16.92 m),
    # seated cleanly above the closed r==0 eaves soffit with full side return cheeks closing the rear opening light-tight!
    x_rear_trim = -2.925  # front face at -2.951 m -> cleanly ahead of korte spruit (-3.096 m), 0 internal clash!
    z_d0, z_d1 = curb + 0.440, curb + 0.816  # 16.490 .. 16.866 m (sill bottom 16.444 > r==0 eaves 16.430; lintel flush under 16.92 m brow!)
    y_bot, y_top = 1.02, 0.86                # trapezoidal taper matching IMG_2058.jpeg (strictly inside |y|<=1.28 opening)
    # White horizontal lintel & sill spanning the 3-bay dormer
    mb.box((0.052, 2.0 * y_top + 0.14, 0.048), center=(x_rear_trim, 0.0, z_d1 + 0.026), mat='paint-light')
    mb.box((0.052, 2.0 * y_bot + 0.08, 0.044), center=(x_rear_trim, 0.0, z_d0 - 0.024), mat='paint-light')
    # 2 sloped white outer jambs + 2 vertical white interior mullions dividing the 3 dark bays
    for sgn_j in (-1, 1):
        mb.beam((x_rear_trim, sgn_j * y_bot, z_d0), (x_rear_trim, sgn_j * y_top, z_d1),
                0.050, 0.052, up=(1, 0, 0), mat='paint-light')
    for y_m in (-0.30, 0.30):
        mb.box((0.050, 0.052, z_d1 - z_d0 - 0.004), center=(x_rear_trim, y_m, 0.5 * (z_d0 + z_d1)), mat='paint-light')
    # Deep dark recessed shadow backing + top/bottom return soffits + light-tight side return cheeks sealing dormer sides to rear thatch!
    # Vertical span z = 16.434..16.931 m (4 mm strictly clear of r==0/1 eaves 16.430 and r==2 brow 16.935 -> 0 brow/sill slit & 0 multi-mat clash).
    x_back = -2.845  # back at -2.833 m (cleanly outside neuten), front at -2.857 m (3 mm behind top/bottom soffits)
    z_bk_lo, z_bk_hi = curb + 0.384, curb + 0.881  # 16.434 .. 16.931 m
    z_bk_mid, z_bk_h = 0.5 * (z_bk_lo + z_bk_hi), z_bk_hi - z_bk_lo
    mb.box((0.024, 2.0 * y_bot + 0.20, z_bk_h), center=(x_back, 0.0, z_bk_mid), mat='shed')
    # Interior horizontal brow & sill light-baffle lips inside rows_roof[1..2] (3 mm clear of backing/cheeks -> 0 brow/sill ray leak!)
    mb.box((0.210, 2.18, 0.024), center=(-2.725, 0.0, z_bk_hi - 0.012), mat='shed')
    mb.box((0.210, 2.18, 0.024), center=(-2.725, 0.0, z_bk_lo + 0.012), mat='shed')
    mb.box((0.036, 2.0 * y_top + 0.10, 0.024), center=(-2.878, 0.0, z_d1 + 0.024), mat='shed')
    mb.box((0.036, 2.0 * y_bot + 0.06, 0.024), center=(-2.878, 0.0, z_d0 - 0.024), mat='shed')
    # North (+Y) dormer cheek + interior light-baffle lap 11 cm inside c=16..17 inner thatch (18 mm radial clearance -> 0 ray leak, 0 multi-mat clash!)
    mb.beam((-2.830, 1.105, z_bk_mid), (-2.570, 1.292, z_bk_mid), 0.024, z_bk_h, up=(0, 0, 1), mat='shed')
    mb.beam((-2.570, 1.292, z_bk_mid), (-2.510, 1.390, z_bk_mid), 0.024, z_bk_h, up=(0, 0, 1), mat='shed')
    # South (-Y) dormer cheek + outer c=23..24 baffle + lower brake-slot sill strictly clear of brake-lever +-4 deg swing (y in [-1.45,-1.14], z >= 16.61)!
    mb.beam((-2.830, -1.105, z_bk_mid), (-2.580, -1.125, z_bk_mid), 0.024, z_bk_h, up=(0, 0, 1), mat='shed')
    mb.beam((-2.505, -1.485, z_bk_mid), (-2.275, -1.725, z_bk_mid), 0.024, z_bk_h, up=(0, 0, 1), mat='shed')
    z_bl_sill_hi = curb + 0.535  # 16.585 m (45 mm strictly below brake-lever -4 deg swing z_min=16.63 m!)
    mb.beam((-2.580, -1.125, 0.5 * (z_bk_lo + z_bl_sill_hi)), (-2.505, -1.485, 0.5 * (z_bk_lo + z_bl_sill_hi)),
            0.024, z_bl_sill_hi - z_bk_lo, up=(0, 0, 1), mat='shed')
    # Continuous interior curb-collar light-baffle ring sealing the slit between Ring A & inner cap thatch (rc_collar = 2.58 m!)
    mb.tube(rc_collar - 0.010, rc_collar - 0.004, curb + 0.020, curb + 0.242, n=40, mat='cap-interior-thatch')
    # Solid 360-deg wooden cap eaves overhang deck (overstek / kruivloer, verified on st-2051-cap.png!):
    # closes the annulus between part:curb (r_out=2.259) and Ring A (rc_collar=2.58) at z=curb+0.025..0.085
    # (25 mm above thatch, 46 mm outside neuten, 72 mm below voeghouten -> 0 static/yaw clash, 0 chasm down to stage!)
    mb.tube(2.265, rc_collar - 0.014, curb + 0.025, curb + 0.085, n=40, mat='cap-frame-oak')
    return mb


def sail_mesh(V, k):
    """One sail in the sails' local frame (Z = windshaft axis, X = up at rest). Zero-clash construction:
    stocks start 2 mm outside hub centre (passing cleanly through poll-end mortise slots), bars sit cleanly in front
    of the stock, rails sit 2 mm in front of bars, leading board sits 2 mm in front of leading bars."""
    span = V['sails.span']
    R = span / 2
    gap = V['sails.stock_gap']
    zs = -gap / 2 if k % 2 == 0 else gap / 2
    a = math.pi / 2 * k
    e = Vector((math.cos(a), math.sin(a), 0.0))
    t = Vector((-math.sin(a), math.cos(a), 0.0))
    z = Vector((0.0, 0.0, 1.0))
    o = z * zs
    mb = MeshBuilder()
    sh_w, sh_h = V['sails.stock_section_hub']
    st_w, st_h = V['sails.stock_section_tip']
    # Start 3 mm from centre so sail-1 & sail-3 (and sail-2 & sail-4) never clash at r=0!
    mb.tapered_beam(o + e * 0.003, o + e * R, (sh_w, sh_h), (st_w, st_h), up=(0, 0, 1), mat='cast-iron')
    r0, r1 = V['sails.lattice_start_r'], V['sails.lattice_end_r']
    lw, tw = V['sails.leading_width'], V['sails.trailing_width']
    b0, b1 = (math.radians(x) for x in V['sails.twist_deg'])
    pitch = V['sails.bar_pitch']
    nb = int(round((r1 - r0) / pitch)) + 1
    rails = {f: [] for f in (1.0 / 3.0, 2.0 / 3.0, 1.0)}
    board_rows = []
    # Bars sit cleanly on front face of stock (z offset = stock half-depth + bar half-depth + 6 mm)
    face = o + z * (sh_h * 0.5 + 0.036)
    r_lead0 = max(1.35, r0 - 0.55)
    for i in range(nb):
        r = lerp(r0, r1, i / (nb - 1))
        beta = lerp(b0, b1, (r - r0) / (r1 - r0))
        c = t * math.cos(beta) + z * math.sin(beta)
        n_b = -t * math.sin(beta) + z * math.cos(beta)
        p = face + e * r
        lead = p + c * lw
        trail = p - c * tw
        # Split each bar outside the stock cross-section (zero cast-iron x wood overlap even at 22 deg root twist!)
        w_loc = lerp(sh_w, st_w, r / R) * 0.5 + 0.025
        mb.beam(trail, p - c * w_loc, 0.042, 0.048, up=tuple(n_b), mat='wood')
        mb.beam(p + c * w_loc, lead, 0.042, 0.048, up=tuple(n_b), mat='wood')
        for f in rails:
            rails[f].append(p - c * (tw * f) + n_b * 0.056)
        board_rows.append([p + c * 0.18 + n_b * 0.040, lead + n_b * 0.040])
    c_in = t * math.cos(b0) + z * math.sin(b0)
    n_in = -t * math.sin(b0) + z * math.cos(b0)
    p_in = face + e * r_lead0
    board_rows.insert(0, [p_in + c_in * 0.18 + n_in * 0.040, p_in + c_in * lw + n_in * 0.040])
    for f, pts in rails.items():
        for p0, p1 in zip(pts, pts[1:]):
            mb.beam(p0, p1, 0.045, 0.048, up=tuple(z), mat='wood')
    # Solid 2 cm thick leading boards (extruded strictly forward along +z/+n_b, clearing bars -> 100% outward normals)
    for row_a, row_b in zip(board_rows, board_rows[1:]):
        a0, a1 = Vector(row_a[0]), Vector(row_a[1])
        b0, b1 = Vector(row_b[0]), Vector(row_b[1])
        nrm = (a1 - a0).cross(b0 - a0)
        if nrm.length > 1e-6:
            if nrm.dot(z) < 0:
                nrm = -nrm
            nrm = nrm.normalized() * 0.020
            mb.hexa([a0, a1, b1, b0, a0 + nrm, a1 + nrm, b1 + nrm, b0 + nrm], None, 'wood-dark')
    return mb


def build_building(M, V, rot, floors, spindle_pos, u, side_v, Rlw, Rcw, layout):
    z_stage = V['octagon.stage_z']
    z0 = floors['floor-0']
    z1_b = floors['floor-1']
    base_fr = V['octagon.base_flat_r']
    base_cr = corner_r(base_fr)
    w = bvec(V['stage.door_bearing_deg'])
    wperp = Vector((0, 0, 1)).cross(w)

    # base: from the drive floor up, the leaning octagon of the shell (mill/shell.py): posts in the corners, 2.4 cm boards
    # on their outer faces, up to 4 mm below the stage deck.  Below it the ground floor keeps its vertical walls (inside
    # face base_flat_r - 0.07: they wait, a scale question is open), except flats 2-4, which only show above the WSW shed
    # roof and move whole with the shell (their part below floor 1: confidence estimated).
    sh = Shell(V)
    z_split = z1_b - V['floors.thickness']                  # the drive floor's underside: ground below, shell above
    z_gnd_top = z_split - 0.002
    MOVED = (2, 3, 4)
    dthk = V['stage.deck_thickness']
    z_base_top = z_stage - dthk - 0.004
    mb = MeshBuilder()
    corners = octagon(base_cr, rot)
    fp = V['shed.footprint']
    # Precompute shed roof elevation helper so shed-opening octagon flats extend cleanly down past the shed roof
    # line (sealing the WSW exterior gap between the roof and the drive floor so neither part:stage nor daylight leaks into
    # the ground floor).
    _brg_b = math.radians(V['shed.long_axis_bearing_deg'])
    _ax_b = Vector((math.sin(_brg_b), math.cos(_brg_b), 0.0))
    _nn_b = Vector((-_ax_b.y, _ax_b.x, 0.0))
    if _nn_b.x < 0:
        _nn_b = -_nn_b
    _ridge_b, _ro_b = V['shed.ridge_z'], V['shed.ridge_offset']
    _ow_b = min(Vector((px, py, 0.0)).dot(_nn_b) for px, py in fp)
    _oe_b = max(Vector((px, py, 0.0)).dot(_nn_b) for px, py in fp)
    _ok_b = V.get('shed.east_knee_offset', 5.90)
    _zk_b = V.get('shed.east_knee_z', 3.80)
    _tw_b = (_ridge_b - V['shed.eaves_wsw_z']) / (_ro_b - _ow_b)
    _te1_b = (_ridge_b - _zk_b) / (_ok_b - _ro_b)
    _te2_b = (_zk_b - V['shed.eaves_ene_z']) / (_oe_b - _ok_b)
    _sm_b, _zl_b = V['shed.main_roof_start'], V['shed.under_stage_roof_z']

    def _roof_z_base(p_q):
        o_q = p_q.dot(_nn_b)
        s_q = p_q.dot(_ax_b)
        if o_q < _ro_b:
            zz_q = _ridge_b - (_ro_b - o_q) * _tw_b
        elif o_q <= _ok_b:
            zz_q = _ridge_b - (o_q - _ro_b) * _te1_b
        else:
            zz_q = _zk_b - (o_q - _ok_b) * _te2_b
        return zz_q if s_q >= _sm_b - 1e-4 else min(zz_q, _zl_b)

    # Flat lower ceiling height in S/SE/E/NE shed rooms outside octagon (read on IMG_2053 at 3.05..3.25 in walk 2's own metres)
    z_shed_ceil = round(W2.height(W2.shed_ceil(z0), z0), 4)
    # Precompute which of the 8 octagon flats open into the shed below floor-1 so we ONLY emit exterior
    # tarred corner weatherboards below floor-1 on actual exterior corners (fixes black pillar bug in IMG_2053!).
    # S/SE/E/NE shed-opening flats (0, 5, 6, 7) step up from the flat 3.16 m shed ceiling to floor-1;
    # WSW kapperij flats (2, 3, 4) seal cleanly down to the 40.7 deg sloped WSW shed roof (4.26..4.48 m).
    flat_opens_to_shed = []
    for i in range(8):
        (x0, y0), (x1, y1) = corners[i], corners[(i + 1) % 8]
        c_f = Vector(((x0 + x1) / 2, (y0 + y1) / 2, 0))
        flat_opens_to_shed.append(point_in_polygon(c_f + c_f.normalized() * 1.0, fp))
    flat_ceil_step_z = []
    for i in range(8):
        (x0, y0), (x1, y1) = corners[i], corners[(i + 1) % 8]
        c_f = Vector(((x0 + x1) / 2, (y0 + y1) / 2, 0))
        if not flat_opens_to_shed[i]:
            flat_ceil_step_z.append(z0 + 0.004)
        elif i in (0, 5, 6, 7):
            flat_ceil_step_z.append(z_shed_ceil + 0.01)
        else:
            rz_fmin = min(_roof_z_base(Vector((x0, y0, 0.0))), _roof_z_base(c_f), _roof_z_base(Vector((x1, y1, 0.0))))
            flat_ceil_step_z.append(min(z1_b + 0.004, rz_fmin - 0.12))
    for i in MOVED:                 # their boards reach down past the shed roof where it meets them now
        under = [sh.point(i, k * sh.half_width(4.8, sh.thickness), 4.8, sh.thickness) for k in (-1, 0, 1)]
        flat_ceil_step_z[i] = min(z1_b + 0.004, min(_roof_z_base(Vector((p[0], p[1], 0.0))) for p in under) - 0.12)
    for k_c, (x, y) in enumerate(corners):
        # ground floor: the 0.34 m square posts up to the drive floor; above it, the shell's corner posts stand on it
        mb.beam((x, y, z0 + 0.004), (x, y, z_gnd_top), 0.34, 0.34, up=(x, y, 0), mat='post-timber')
        mb.solid([sh.post_section_at(k_c, z1_b + 0.001), sh.post_section_at(k_c, z_base_top)], mat='post-timber')
        if k_c in (3, 4):           # between two moved flats: no ground-floor corner board
            continue
        # Exterior vertical corner weatherboard (ur = +0.173..+0.191, |ut| <= 0.191): clears corner post by 3 mm,
        # clears shed roof corner-post notch (hr = 0.195) by 4 mm, and seals the rabbeted wall seam to 0 leaking rays!
        # Corners 2 and 5 keep only the half on the unmoved flat's side.
        v_lo, v_hi = {2: (-0.191, 0.0), 5: (0.0, 0.191)}.get(k_c, (-0.191, 0.191))
        both_adj_open = flat_opens_to_shed[(k_c - 1) % 8] and flat_opens_to_shed[k_c]
        z_cb_lo = min(flat_ceil_step_z[(k_c - 1) % 8], flat_ceil_step_z[k_c]) if both_adj_open else (z0 + 0.004)
        ur_c = Vector((x, y, 0.0)).normalized()
        ut_c = Vector((-ur_c.y, ur_c.x, 0.0))
        F_cb = Matrix((
            (ur_c.x, ut_c.x, 0.0, x + ur_c.x * 0.182),
            (ur_c.y, ut_c.y, 0.0, y + ur_c.y * 0.182),
            (0.0,    0.0,    1.0, 0.5 * (z_cb_lo + z_gnd_top)),
            (0.0,    0.0,    0.0, 1.0),
        ))
        mb.box((0.018, v_hi - v_lo, z_gnd_top - z_cb_lo), center=(0.0, 0.5 * (v_lo + v_hi), 0.0), m=F_cb, mat='shed')
    for i in range(8):             # the ground floor's walls (flats 2-4 have none below the shell)
        if i in MOVED:
            continue
        (x0, y0), (x1, y1) = corners[i], corners[(i + 1) % 8]
        c = Vector(((x0 + x1) / 2, (y0 + y1) / 2, 0))
        nrm = c.normalized()
        L = math.hypot(x1 - x0, y1 - y0)
        tan = Vector((x1 - x0, y1 - y0, 0)).normalized()
        # Rabbeted wall insets (inner 0.218 m, outer 0.188 m) clear the 0.34 m corner posts by 4.5 mm (0 clash)
        # while overlapping 30 mm behind each other + the exterior corner weatherboard (100% light-tight, 0 sky slits!)
        a_ref = c - tan * (L / 2 - 0.24) - nrm * 0.07
        b_ref = c + tan * (L / 2 - 0.24) - nrm * 0.07
        opens_to_shed = flat_opens_to_shed[i]
        zlo = flat_ceil_step_z[i]
        # R11 Datum A: only Flat 1's ground-floor Red Room north window lives in part:base; the real drive-floor
        # upper windows (z=7.34..8.14 m) live in part:weeg (window-flat-0/3/5), eliminating R10's 4 phantom knee-height base windows!
        wall_len = (b_ref - a_ref).length
        layer_specs = ((0.000, 0.025, 0.218, 'wall-interior'), (0.072, 0.140, 0.188, 'shed'))
        base_win_spec = {
            1: (0.14, 0.38, z0 + 0.96, z0 + 2.02, 3, 4) if not opens_to_shed else None,
        }.get(i)
        if base_win_spec is not None:
            win_t0, win_t1, wz0, wz1, n_cols_w, n_rows_w = base_win_spec
            p_win0 = a_ref.lerp(b_ref, win_t0)
            p_win1 = a_ref.lerp(b_ref, win_t1)
            for d0, d1, ins_l, wmat in layer_specs:
                al = c - tan * (L / 2 - ins_l) - nrm * 0.07
                bl = c + tan * (L / 2 - ins_l) - nrm * 0.07
                sub_pts = [
                    (al,                   p_win0 - tan * 0.002, zlo, z_gnd_top),
                    (p_win1 + tan * 0.002, bl,                   zlo, z_gnd_top),
                    (p_win0 + tan * 0.002, p_win1 - tan * 0.002, zlo, wz0),
                    (p_win0 + tan * 0.002, p_win1 - tan * 0.002, wz1, z_gnd_top),
                ]
                for pa_s, pb_s, za_s, zb_s in sub_pts:
                    if zb_s <= za_s + 0.01:
                        continue
                    mb.hexa([pa_s + nrm * d0 + Vector((0, 0, za_s)), pb_s + nrm * d0 + Vector((0, 0, za_s)),
                             pb_s + nrm * d1 + Vector((0, 0, za_s)), pa_s + nrm * d1 + Vector((0, 0, za_s)),
                             pa_s + nrm * d0 + Vector((0, 0, zb_s)), pb_s + nrm * d0 + Vector((0, 0, zb_s)),
                             pb_s + nrm * d1 + Vector((0, 0, zb_s)), pa_s + nrm * d1 + Vector((0, 0, zb_s))], None, wmat)
            # Deeply recessed multi-pane white sash seated toward outer wall face (nrm * 0.106 -> 8 cm deep inner reveal!)
            wc_p = a_ref.lerp(b_ref, 0.5 * (win_t0 + win_t1)) + nrm * 0.106 + Vector((0, 0, 0.5 * (wz0 + wz1)))
            ww_b = (win_t1 - win_t0) * wall_len - 0.012
            wh_b = (wz1 - wz0) - 0.012
            F_bw = Matrix((
                (tan.x, nrm.x, 0.0, wc_p.x),
                (tan.y, nrm.y, 0.0, wc_p.y),
                (0.0,   0.0,   1.0, wc_p.z),
                (0.0,   0.0,   0.0, 1.0),
            ))
            ft_bw = 0.038
            for sz_f in (-1, 1):
                mb.box((ww_b, 0.048, ft_bw), center=(0, 0, sz_f * (wh_b * 0.5 - ft_bw * 0.5)), m=F_bw, mat='paint-light')
            for sx_f in (-1, 1):
                mb.box((ft_bw, 0.048, wh_b - 2.0 * ft_bw - 0.008), center=(sx_f * (ww_b * 0.5 - ft_bw * 0.5), 0, 0), m=F_bw, mat='paint-light')
            inner_wb = ww_b - 2.0 * ft_bw
            inner_hb = wh_b - 2.0 * ft_bw
            bar_b = 0.020
            v_xbs = [-inner_wb * 0.5 + inner_wb * (k_c / float(n_cols_w)) for k_c in range(1, n_cols_w)]
            for vx in v_xbs:
                mb.box((bar_b, 0.026, inner_hb - 0.010), center=(vx, 0.0, 0.0), m=F_bw, mat='paint-light')
            x_eb = [-inner_wb * 0.5 + 0.004] + v_xbs + [inner_wb * 0.5 - 0.004]
            for r_i in range(1, n_rows_w):
                hz = -inner_hb * 0.5 + inner_hb * (r_i / float(n_rows_w))
                for c_i in range(n_cols_w):
                    xa_s = x_eb[c_i] + (bar_b * 0.5 + 0.004 if c_i > 0 else 0.0)
                    xb_s = x_eb[c_i + 1] - (bar_b * 0.5 + 0.004 if c_i < n_cols_w - 1 else 0.0)
                    if xb_s > xa_s + 0.015:
                        mb.box((xb_s - xa_s, 0.026, bar_b), center=(0.5 * (xa_s + xb_s), 0.0, hz), m=F_bw, mat='paint-light')
        else:
            # Split into non-overlapping inner warm timber boards (0..68 mm) + outer tarred cladding (72..140 mm)
            for d0, d1, ins_l, wmat in layer_specs:
                al = c - tan * (L / 2 - ins_l) - nrm * 0.07
                bl = c + tan * (L / 2 - ins_l) - nrm * 0.07
                if i == 6:
                    # stairwell headroom: flat 6 has no wall below the floor on its first half, where stair-0-1-up enters
                    al = c - tan * 0.20 - nrm * 0.07 + tan * 0.002
                mb.hexa([al + nrm * d0 + Vector((0, 0, zlo)), bl + nrm * d0 + Vector((0, 0, zlo)),
                         bl + nrm * d1 + Vector((0, 0, zlo)), al + nrm * d1 + Vector((0, 0, zlo)),
                         al + nrm * d0 + Vector((0, 0, z_gnd_top)), bl + nrm * d0 + Vector((0, 0, z_gnd_top)),
                         bl + nrm * d1 + Vector((0, 0, z_gnd_top)), al + nrm * d1 + Vector((0, 0, z_gnd_top))], None, wmat)

    # The shell's wall: lining and tarred boards on the posts' outer faces, mitred at the corners (flat 6 keeps the
    # stairwell headroom below the floor on its first half)
    wall_lo = [flat_ceil_step_z[i] if i in MOVED else z_split for i in range(8)]
    for i in range(8):
        parts = ((None, -0.201, z1_b), (-0.199, None, wall_lo[i])) if i == 6 else ((None, None, wall_lo[i]),)
        for d0, d1, wmat in ((0.0, 0.011, 'wall-interior'), (0.013, sh.thickness, 'shed')):
            for sa, sb, za in parts:
                mb.hexa(sh.slab(i, sa, sb, za, z_base_top, d0, d1), None, wmat)
    for k in range(8):             # corner cover boards, L-shaped over the outside mitres
        rings = []
        for z in (min(wall_lo[(k - 1) % 8], wall_lo[k]), z_base_top + 0.002):      # 2 mm under the stage deck
            tip_in, tip_out, side = (sh.r_out(z) + 0.002) / C8, (sh.r_out(z) + 0.017) / C8, 0.05 * T8
            rings.append([sh.radial(k, u, v, z) for u, v in
                          ((tip_in - side, -0.05), (tip_in, 0.0), (tip_in - side, 0.05),
                           (tip_out - side, 0.05), (tip_out, 0.0), (tip_out - side, -0.05))])
        mb.solid(rings, mat='shed')
    for i in range(8):             # a lap over the 4 mm joint to the stage-level wall, between the corner boards
        e = sh.half_width(z_base_top + 0.004, sh.thickness + 0.002) - 0.056
        mb.hexa(sh.slab(i, -e, e, z_base_top - 0.046, z_base_top + 0.002, sh.thickness + 0.002, sh.thickness + 0.006),
                None, 'shed')
    for k, i in ((2, 2), (5, 4)):  # the step between a ground wall and the moved flat beside it
        rings = []
        for z in (wall_lo[i], z_gnd_top):
            u1 = sh.r_in(z) / C8 - 0.012 * T8 - 0.002
            rings.append([sh.radial(k, u, v, z) for u, v in ((4.4576, -0.012), (u1, -0.012), (u1, 0.012), (4.4576, 0.012))])
        mb.solid(rings, mat='shed')
    # flat 1: the soffit between the ground wall's outer face and the shell's boards above it
    mb.hexa(sh.slab(1, -1.45, 1.45, z_split - 0.018, z_gnd_top, 4.012 - sh.r_in(z_split), sh.thickness), None, 'shed')
    # Drive-floor wall timber.  Flats 0, 5 and 7 are measured (mill/drive_wall.py); flats 2, 3, 4 and 6 keep their knee
    # braces (clear of the windows, now reaching the posts) and flat 6 its rail, until they are surveyed.
    for i in (2, 3, 4, 6):
        for side in (-1, 1):
            if (i == 2 and side > 0) or (i == 4 and side < 0):
                continue                                    # a window
            if i == 6 and side > 0:                         # flat 6's north brace is the one behind the east stair, below
                continue
            if i == 6:                                      # the brace that leans away from its post (IMG_2037)
                mb.beam(sh.point(6, -0.25, z_base_top - 0.58, -0.068), sh.point(6, -0.85, z_base_top - 0.08, -0.068),
                        0.11, 0.13, up=tuple(-v for v in sh.normal(6)), mat='post-timber')
            else:
                DW.add_knee_brace(mb, sh, i, side, 0.752, z_base_top - 0.58, z_base_top - 0.08, 1.352)
    # Flat 6, behind the east stair: from the east post up to the opening, through the rail (IMG_2052 f1201/f1354/f1204;
    # its line is (s 0.96, z 6.18) to (s 0.58, z 6.38) there).
    east = DW.add_knee_brace(mb, sh, 6, 1, 0.10, 6.18, 6.633, 0.96, width=0.13, room_d=(0.003, 0.09))
    DW.add_rail(mb, sh, 6, z1_b + 0.98, 0.085, (0.0025, 0.0775), past=east)
    DW.add_timber(mb, sh, z1_b, V['octagon.weeg_top_z'] - 0.004)
    # TWO warm hanging brass/glass drive-floor lanterns, where the walk measures them (mill/entry.py): lantern 1 over the
    # east stair on a rod to the floor-2 planks, lantern 2 under the girder over the stair head (H12)
    f2_soff_b = floors['floor-2'] - V['floors.thickness'] - 0.006
    base_objs = []
    _ent_g = ENT.load_geom()
    for dl_idx, (dl_key, dl_top) in enumerate((('lantern1', f2_soff_b), ('lantern2', _ent_g['beams']['bb']['z0'])), 1):
        mb_dl, c_dl = ENT.lantern(_ent_g[dl_key], dl_top)
        base_objs.append((f'lantern-drive-{dl_idx}', mb_dl, translate((c_dl.x, c_dl.y, dl_top))))

    # Sticks on part:base holding the unmeasured wall props that stand proud of the wall: straight back from the item's
    # back (where it stood on the old wall, moved with it: drive-wall.json) to whatever of the wall is behind it.
    def _wall_peg(item, back, flat, d_start, d_end=0.004, w=0.016):
        _peg_from(Vector(back) + Vector(DW.shift(sh, item, z1_b)), flat, d_start, d_end, w)

    def _peg_from(o, flat, d_start, d_end, w):
        n = Vector(sh.normal(flat))
        hits = []
        for f in mb.faces:
            a = Vector(mb.verts[f[0]])
            for j in range(1, len(f) - 1):
                h = intersect_ray_tri(a, Vector(mb.verts[f[j]]), Vector(mb.verts[f[j + 1]]), n, o, True)
                if h is not None and (h - o).dot(n) > 0:
                    hits.append((h - o).dot(n))
        reach = min(hits)
        if reach > d_start + d_end + 0.008:
            mb.beam(tuple(o + n * d_start), tuple(o + n * (reach - d_end)), w, w, up=(0, 0, 1), mat='post-timber')

    _out0_r11 = Vector((math.cos(math.radians(22.5)), math.sin(math.radians(22.5)), 0.0))
    _t0_r11 = Vector((-_out0_r11.y, _out0_r11.x, 0.0))
    _out7_r11 = Vector((math.cos(math.radians(-22.5)), math.sin(math.radians(-22.5)), 0.0))
    _t7_r11 = Vector((-_out7_r11.y, _out7_r11.x, 0.0))

    # drive-se-wall-notice-1 (its cards on flat 6)
    _sen_p = _out7_r11 * 3.66 + _t7_r11 * (-0.42) + Vector((0.0, 0.0, z1_b + 1.16))
    _wall_peg('drive-se-wall-notice-1', _sen_p + _t7_r11 * 0.34 + Vector((0.0, 0.0, 0.14)) + _out7_r11 * 0.004, 6,
              0.001, w=0.012)
    # The camshaft shelf (props/displays.py): a cleat between the board's back and the leaning boards.  (The NW hanging
    # shelf carries its own nail: mill/drive_floor.py.)
    out_sh = Vector(sh.normal(3))
    _wall_peg('drive-camshaft-shelf-1', out_sh * 3.864 + Vector((-out_sh.y, out_sh.x, 0.0)) * -0.06 + Vector((0.0, 0.0, z1_b + 0.95)),
              3, 0.001, 0.001)

    M.obj('base', mb, Matrix.Identity(4), space='world',
          props=dict(dims=f"octagon, {base_fr:.2f} m to the flats, 0-{z_stage:.2f} m", confidence=M.conf('octagon.base_flat_r')))
    for cid, cmb, cF in base_objs:
        M.obj(cid, cmb, cF, parent='part:base', space='world', prefix='obj:')

    # weeg (stage-level wall): starts 4 mm above stage deck, stops 4 mm below thatch bottom lip.  The shell's leaning
    # boards, here as clapboards whose lower edges stand 8 mm proud of the boards (mill/shell.py lip()).
    prof = V['octagon.thatch_profile']
    ftop = V['octagon.frame_top_corner_r']
    wcr_deck = V['octagon.weeg_corner_r']          # the clapboards' corner at deck height: the stage's inner edge
    if abs(corner_r(sh.lip(z_stage)) - wcr_deck) > 0.002:
        raise SystemExit(f'octagon.weeg_corner_r {wcr_deck} is not the shell lip corner at the deck '
                         f'({corner_r(sh.lip(z_stage)):.4f}): update it with the shell keys')
    wtop = V['octagon.weeg_top_z']
    curb_z = V['cap.curb_z']
    # what hangs on this wall is built against one plumb face (the lip at 7.65) and then moved onto the leaning face
    wcr = corner_r(sh.lip(7.65))

    def frame_by_thickness(z):
        r_lin = lerp(corner_r(sh.r_in(wtop)), ftop, (z - wtop) / (curb_z - wtop))
        t_thk = lerp(0.165, 0.28, min(1.0, max(0.0, (z - wtop) / 2.4)))
        return min(r_lin, profile_r(prof, z) - t_thk)

    # The tower's timber frame is straight between these heights (profile knots): straight posts and braces fit inside
    # the thatch everywhere, and the reed's thickness (16.5 cm or more) makes the thatch's curve.
    frame_line = [(z, frame_by_thickness(z)) for z in (9.2, 11.8, curb_z)]

    def frame_r(z):
        """Corner radius of the timber octagon (the thatch's inner skin).  Up to 9.2 m: the boards' inside face at wtop
        with ~16 cm of reed at the eave; above, straight from knot to knot up to the curb."""
        return frame_by_thickness(z) if z <= frame_line[0][0] else profile_r(frame_line, z)
    door_w, door_top = 0.95, z_stage + 1.95
    # Flat 2 is the visitor's stage door, rebuilt from the walk IMG_2052 (mill/entry.py, inventory E01): its wall boards,
    # thatch opening and joinery are measured there. The generic casing below is for flats 4 and 6.
    f2 = _ent_g['door']
    D2 = ENT.Door(_ent_g, V['stage.door_bearing_deg'], f2['r_ref'])
    door_ang = math.atan2(w.y, w.x)
    mb = MeshBuilder()
    weeg_objs = []
    wc = octagon(wcr, rot)
    door_flat = None
    for i in range(8):
        (x0, y0), (x1, y1) = wc[i], wc[(i + 1) % 8]
        mid = math.atan2((y0 + y1) / 2, (x0 + x1) / 2)
        diff = math.atan2(math.sin(mid - door_ang), math.cos(mid - door_ang))
        if abs(diff) < math.pi / 8:
            door_flat = i
    # Second (closed) stage door on SSW flat 4 (200.4 deg, IMG_2065/2068) and third (open) stage door on ESE flat 6
    # directly opposite flat 2 beside stage-gate-se (st-2040-deck-e & ext-2068 right edge!).
    door2_flat = (door_flat + 2) % 8
    door3_flat = (door_flat + 4) % 8
    door_flats = (door_flat, door2_flat, door3_flat)
    for i in range(8):
        (x0, y0), (x1, y1) = wc[i], wc[(i + 1) % 8]
        p0, p1 = Vector((x0, y0, 0)), Vector((x1, y1, 0))
        nrm = ((p0 + p1) / 2).normalized()
        ed_w = (p1 - p0).normalized()
        mid_w = (p0 + p1) / 2
        segs = [(None, None)]        # (s0, s1) along the flat from its middle (+ towards p1); None = the corner mitre
        if i == door_flat:
            segs = []                                   # its members end on the measured doorway: below
        elif i in door_flats:
            # Tight 2.5 mm joinery clearance to 55 mm deep door jambs (dw/2 + 0.0555) on the other two stage doors
            half_door = door_w / 2 + 0.058
            segs = [(None, -half_door), (half_door, None)]
        # Stage-level weeg (measured across 2052-t25, st-2052-door-f2, i2051_f0195, i2042_f0093, st-2046-thatch):
        # 16 cm dark tarred plinth (7.10..7.264 m) + overlapping beveled horizontal light-Zaans-green clapboard courses
        # (seams at 7.498 / 7.712 / 7.960 / 8.162 m, below the thatch lip at wtop) + 3x3 daylight windows!
        z_w0, z_w1 = z_stage + 0.004, wtop - 0.004
        z_pl_top = z_stage + 0.164
        has_win = (i in (0, 3, 5) and i not in door_flats)
        if has_win:                  # flat 0's sill above the plinth, flats 3 and 5's on the first seam
            s_win = ({0: 0.425, 3: 0.515, 5: 0.59}[i] - 0.5) * 3.2604        # where they stood along the flat
            z_wb = (z_pl_top + 0.08) if i == 0 else 7.500
            z_wt = min(z_wb + (0.74 if i == 0 else 0.672), wtop - 0.024)
            z_wb_cut, z_wt_cut = z_wb + 0.025, z_wt - 0.025
            s_wa, s_wb = s_win - 0.37, s_win + 0.37
        h_flat = sh.half_width(7.65, 0.02)

        def _wide(sa, sb):
            return (h_flat if sb is None else sb) - (-h_flat if sa is None else sa) > 0.02

        for s0, s1 in segs:
            # Slot 0 FIRST (wp24c stage-skirt): the clapboard courses, from 13 mm out of the inside face (over the
            # lining) to the lip at their lower edge, bevelled back 16 mm at the top (4 mm on the top strip)
            cl_edges = (z_pl_top + 0.002, 7.498, 7.712, 7.960, 8.162, z_w1)
            n_cl = len(cl_edges) - 1
            for kc in range(n_cl):
                zc0 = cl_edges[kc] + 0.001
                zc1 = cl_edges[kc + 1] - 0.001
                inset = 0.004 if kc == n_cl - 1 else 0.016
                # Split around window cutouts ONLY within [z_wb_cut, z_wt_cut] so courses crossing the sill/lintel stay solid below/above!
                if has_win and zc1 > z_wb_cut and zc0 < z_wt_cut:
                    z_bands_cl = []
                    if zc0 < z_wb_cut - 0.004:
                        z_bands_cl.append((zc0, z_wb_cut - 0.001, ((s0, s1),)))
                    zb_mid0 = max(zc0, z_wb_cut + 0.001)
                    zb_mid1 = min(zc1, z_wt_cut - 0.001)
                    if zb_mid1 > zb_mid0 + 0.004:
                        z_bands_cl.append((zb_mid0, zb_mid1, ((s0, s_wa), (s_wb, s1))))
                    if zc1 > z_wt_cut + 0.004:
                        z_bands_cl.append((z_wt_cut + 0.001, zc1, ((s0, s1),)))
                else:
                    z_bands_cl = [(zc0, zc1, ((s0, s1),))]
                for za_cl, zb_cl, cl_spans in z_bands_cl:
                    d_a, d_b = (sh.thickness + 0.008 - lerp(0.0, inset, (z - zc0) / max(1e-5, zc1 - zc0))
                                for z in (za_cl, zb_cl))
                    for sa, sb in cl_spans:
                        if _wide(sa, sb):
                            mb.hexa(sh.slab(i, sa, sb, za_cl, zb_cl, 0.013, d_a, d_b), None, 'paint-weeg')
            # Inner warm timber lining, from z_base_top + 0.004 = 7.000 m (it meets the drive floor's wall there)
            z_win_lo = z_base_top + 0.004
            if has_win:
                in_rects = [(s0, s_wa, z_win_lo, z_w1), (s_wb, s1, z_win_lo, z_w1),
                            (s_wa + 0.002, s_wb - 0.002, z_win_lo, z_wb_cut), (s_wa + 0.002, s_wb - 0.002, z_wt_cut, z_w1)]
            else:
                in_rects = [(s0, s1, z_win_lo, z_w1)]
            for sa, sb, za_r, zb_r in in_rects:
                if _wide(sa, sb) and zb_r > za_r + 0.01:
                    mb.hexa(sh.slab(i, sa, sb, za_r, zb_r, 0.0, 0.012), None, 'wall-interior')
            # Outer 16 cm dark-tarred plinth: 12 cm kickboard, 4 mm proud of the boards, and a 4 cm sloped flashing lip
            z_pl_mid = z_pl_top - 0.040
            mb.hexa(sh.slab(i, s0, s1, z_w0, z_pl_mid, 0.013, sh.thickness + 0.004), None, 'shed')
            mb.hexa(sh.slab(i, s0, s1, z_pl_mid + 0.001, z_pl_top, 0.013, sh.thickness + 0.007, sh.thickness - 0.006),
                    None, 'shed')
        if i == door_flat:
            wg = f2['weeg']

            def f2_member(za, zb, plain, door, mat):
                """The two runs of one flat-2 wall member, corner to doorway.  plain(z) -> its (front, back) as on the
                other flats, held past the corner post; door(side, z) -> the same where it meets the jamb, which the walk
                measures (depths: outwards from the shell boards' inside face).  Between post and jamb the faces twist, so
                they are stepped finely enough (15 cm by a quarter of the run) that neighbours 1 mm apart never cross."""
                breaks = [za] + [z for z in (wg['cut_below_z'], wg['cheek_split_z']) if za + 0.004 < z < zb - 0.004] + [zb]
                for side in (-1, 1):
                    for z0_, z1_ in zip(breaks, breaks[1:]):
                        n_z = max(1, math.ceil((z1_ - z0_) / 0.15))
                        rings = []
                        for k in range(n_z + 1):
                            z = lerp(z0_, z1_, k / n_z)
                            z_rule = min(max(z, z0_ + 1e-4), z1_ - 1e-4)
                            (pf, pb), (df, db) = plain(z), door(side, z)
                            s_post = side * (sh.post_face_s(z) - 0.012)
                            cor = [(side * (sh.half_width(z, d) - MITRE_GAP), d) for d in (pf, pb)]
                            end = [(D2.lat(D2.board_edge(side, z_rule, sh.r_in(z) + d - D2.face)), d) for d in (df, db)]
                            run_f, run_b = ([(lerp(s_post, e[0], j / 4), lerp(d_p, e[1], j / 4)) for j in range(5)]
                                            for d_p, e in ((pf, end[0]), (pb, end[1])))
                            ring = [cor[0], *run_f, *run_b[::-1], cor[1]]
                            rings.append([sh.point(i, s, z, d) for s, d in ring])
                        mb.solid(rings, mat=mat)

            def off(side, z):
                """How far the doorway's face stands from the shell's there (no further down than the jambs' foot)."""
                return D2.set_back(side, max(z, f2['jamb']['front']['z']), sh)

            z_pl_mid = z_pl_top - 0.040
            cl_edges = [z_pl_top + 0.002] + [z for z in wg['courses'] if z < z_w1 - 0.01] + [z_w1]
            for kc in range(len(cl_edges) - 1):
                za, zb = cl_edges[kc] + 0.001, cl_edges[kc + 1] - 0.001
                bev = 0.004 if kc == len(cl_edges) - 2 else 0.016

                def front(z, za=za, zb=zb, bev=bev):
                    return sh.thickness + 0.008 - lerp(0.0, bev, (z - za) / (zb - za))

                f2_member(za, zb, lambda z: (front(z), 0.013),
                          lambda side, z: (front(z) + off(side, z), 0.013 + off(side, z)), 'paint-weeg')
            f2_member(z_base_top + 0.004, z_w1, lambda z: (0.012, 0.0),
                      lambda side, z: (0.012 + off(side, z), off(side, z)), 'wall-interior')
            # the plinth stands proud of the boards beside the door, its lip running back to the first board (measured)
            f2_member(z_w0, z_pl_mid, lambda z: (sh.thickness + 0.004, 0.013),
                      lambda side, z: (sh.thickness + 0.008 + wg['plinth_dr'] + off(side, z), 0.013 + off(side, z)), 'shed')

            def lip_k(z):
                return (z - z_pl_mid - 0.001) / (z_pl_top - z_pl_mid - 0.001)

            f2_member(z_pl_mid + 0.001, z_pl_top,
                      lambda z: (lerp(sh.thickness + 0.007, sh.thickness - 0.006, lip_k(z)), 0.013),
                      lambda side, z: (sh.thickness + 0.008 + lerp(wg['lip'][0], wg['lip'][1], lip_k(z)) + off(side, z),
                                       0.013 + off(side, z)), 'shed')
        # The open east stage door on flat 6, opposite the visitor's door beside stage-gate-se (148 deg outward,
        # st-2040-deck-e & ext-2068): dark tarred threshold sill + two-faced leaf (dark Zaans-green exterior, pale
        # sky-blue/grey ledged interior). Its sill is the one the inside east landing serves (the walk, inventory X04).
        if i == door3_flat:
            d_mid = mid_w
            # dark tarred threshold sill across the bottom of the open doorway (2 mm clear of the jambs)
            mb.hexa(sh.slab(i, -(door_w * 0.5 - 0.002), door_w * 0.5 - 0.002, z_w0, _ent_g['flat6']['sill_top'], 0.013,
                            sh.thickness + 0.007), None, 'shed')
            th_open = math.radians(148.0)
            d_leaf = ed_w * math.cos(th_open) + nrm * math.sin(th_open)
            n_leaf = ed_w * math.sin(th_open) - nrm * math.cos(th_open)  # originally-inner ledged blue-grey face
            p_lh = d_mid - ed_w * (door_w * 0.5 + 0.015) + nrm * 0.101
            F_leaf = Matrix((
                (d_leaf.x, n_leaf.x, 0.0, p_lh.x),
                (d_leaf.y, n_leaf.y, 0.0, p_lh.y),
                (0.0,      0.0,      1.0, z_stage),
                (0.0,      0.0,      0.0, 1.0),
            ))
            mb_df = MeshBuilder()
            # Two-faced door panel (6 mm core separation -> zero internal multi-mat clash!), 0.90 m wide, its foot just
            # over the 7.32 sill
            lw_d, cx_d = 0.90, 0.014 + 0.45
            lh_d, cz_d = 1.70, 1.065
            ledges_d, hinges_d = (0.30, 0.96, 1.66), (0.34, 1.56)
            # +Y = pale sky-blue/grey ledged interior face; -Y = dark Zaans-green exterior face (IMG_2046 t5.5s & ext-2068!)
            mb_df.box((lw_d, 0.016, lh_d), center=(cx_d, +0.011, cz_d), m=F_leaf, mat='stage-door-blue')
            mb_df.box((lw_d, 0.016, lh_d), center=(cx_d, -0.011, cz_d), m=F_leaf, mat='paint')
            # Three horizontal interior bracing ledges on the pale blue-grey +Y face (IMG_2052 t25 & st-2040-deck-e!)
            for zl_d in ledges_d:
                mb_df.box((lw_d - 0.04, 0.020, 0.125), center=(cx_d, +0.032, zl_d), m=F_leaf, mat='stage-door-blue')
            # Red horizontal latch handle on Flat-6 open interior face near free edge (st-2040-deck-e!)
            mb_df.box((0.22, 0.024, 0.032), center=(0.79, +0.035, 0.80), m=F_leaf, mat='paint-red')
            # Two iron hinge barrels seated cleanly between jamb and door edge (zero internal overlap)
            for zh_d in hinges_d:
                mb_df.cylinder(0.011, zh_d - 0.045, zh_d + 0.045, n=10, m=F_leaf @ translate((-0.004, 0.0, 0.0)), mat='iron')
            mb_df.warp(sh.on_face(i, flat_r(wcr)))
            F_leaf.translation = sh.on_face(i, flat_r(wcr))((p_lh.x, p_lh.y, z_stage + 0.85))[:2] + (z_stage,)
            weeg_objs.append((f'door-flat-{i}', mb_df, F_leaf))
        # Flat 4 closed second stage door (IMG_2065, IMG_2068 & Commons (2)): recessed dark Zaans-green plank leaf + iron hardware -> obj:door-flat-4
        if i == door2_flat:
            d2_mid = (p0 + p1) * 0.5
            # Right-handed frame (det = +1): local +X = -ed_w, local +Y = +nrm (outward), local +Z = +Z -> outward face normals!
            F_d2 = Matrix((
                (-ed_w.x, nrm.x, 0.0, d2_mid.x),
                (-ed_w.y, nrm.y, 0.0, d2_mid.y),
                (0.0,     0.0,   1.0, z_stage),
                (0.0,     0.0,   0.0, 1.0),
            ))
            mb_df4 = MeshBuilder()
            dh_4 = door_top - z_stage
            # Outer Zaans-green leaf + inner weathered-timber backing sized to 4 mm joinery clearance inside deep frame
            mb_df4.box((door_w - 0.008, 0.020, dh_4 - 0.008), center=(0.0, -0.026, 0.5 * dh_4), m=F_d2, mat='paint')
            mb_df4.box((door_w - 0.008, 0.018, dh_4 - 0.008), center=(0.0, -0.047, 0.5 * dh_4), m=F_d2, mat='wall-interior')
            # Thin threshold draft-stop bead tucked inside bottom clearance (strictly inside |x|<=door_w/2-0.004 -> 0 clash!)
            mb_df4.box((door_w - 0.008, 0.016, 0.024), center=(0.0, 0.012, 0.016), m=F_d2, mat='paint')
            for zh_d2 in (0.36, 1.52):
                mb_df4.box((0.36, 0.008, 0.034), center=(+0.24, -0.008, zh_d2), m=F_d2, mat='iron')
            mb_df4.box((0.12, 0.016, 0.024), center=(-0.34, -0.004, 0.96), m=F_d2, mat='iron')
            mb_df4.warp(sh.on_face(i, flat_r(wcr)))
            F_d2.translation = sh.on_face(i, flat_r(wcr))((d2_mid.x, d2_mid.y, z_stage + 0.85))[:2] + (z_stage,)
            weeg_objs.append((f'door-flat-{i}', mb_df4, F_d2))
        # Corner c3 (Flat 3 start, beside stage-gate hinge): red square wall mount plate + U-pintle + hanging hemp tie rope -> obj:stage-gate-bracket
        if i == (door_flat + 1) % 8:
            p_rb = p0 + ed_w * 0.165
            F_rb = Matrix((
                (ed_w.x, nrm.x, 0.0, p_rb.x),
                (ed_w.y, nrm.y, 0.0, p_rb.y),
                (0.0,    0.0,   1.0, z_stage),
                (0.0,    0.0,   0.0, 1.0),
            ))
            mb_rb = MeshBuilder()
            mb_rb.box((0.23, 0.028, 0.24), center=(0.0, 0.022, 0.92), m=F_rb, mat='paint-red')
            mb_rb.box((0.056, 0.028, 0.024), center=(-0.03, 0.052, 0.85), m=F_rb, mat='paint-red')
            # Plumb vertical hemp tie rope knotted 6 mm below the red wall plate down to the skirting plinth (st-2052-door-f2.jpg px 495, 220..340!)
            mb_rb.beam(p_rb + ed_w * (-0.03) + nrm * 0.024 + Vector((0, 0, z_stage + 0.794)),
                       p_rb + ed_w * (-0.03) + nrm * 0.024 + Vector((0, 0, z_stage + 0.060)),
                       0.011, 0.011, up=tuple(nrm), mat='rope')
            mb_rb.warp(sh.on_face(i, flat_r(wcr)))
            weeg_objs.append(('stage-gate-bracket', mb_rb, F_rb @ translate((0.0, 0.0, 0.92))))
        # Forged iron gate-hinge pintle lugs at corners c3 (stage-gate) & c6 (stage-gate-se), from the leaning corner out
        # to wcr_deck+0.087 so the gate's pivot collar (min r=wcr_deck+0.095 across 360 deg!) sits 8 mm clear
        if i in ((door_flat + 1) % 8, 6):
            e_lug = p0.normalized()
            for z_lg in (z_stage + 0.24, z_stage + 0.70):
                mb.beam(e_lug * (corner_r(sh.lip(z_lg)) + 0.001) + Vector((0, 0, z_lg)),
                        e_lug * (wcr_deck + 0.087) + Vector((0, 0, z_lg)), 0.020, 0.020, up=(0, 0, 1), mat='iron')
        # Flat 7 (ENE, 65.4 deg): TWO dark-green slanted timber wall brackets (pole/ladder rests) on the east mint weeg (4K st-2040-deck-e!)
        if i == 7:
            for bi_7, s_b7 in enumerate((0.441, 0.746), 1):
                p_b7 = mid_w + ed_w * ((s_b7 - 0.5) * 3.2604)
                mb_b7 = MeshBuilder()
                # CCW bottom-quad winding (outer nrm first -> ed_w x (-nrm) = +Z outward normals!):
                # Lower wall-mounted base block resting at plinth foot (z_stage + 0.015, 10 mm clear of plinth, 6 mm clear of clapboard)
                mb_b7.hexa([
                    p_b7 - ed_w * 0.036 + nrm * 0.120 + Vector((0, 0, z_stage + 0.015)),
                    p_b7 + ed_w * 0.036 + nrm * 0.120 + Vector((0, 0, z_stage + 0.015)),
                    p_b7 + ed_w * 0.042 + nrm * 0.006 + Vector((0, 0, z_stage + 0.015)),
                    p_b7 - ed_w * 0.042 + nrm * 0.006 + Vector((0, 0, z_stage + 0.015)),
                    p_b7 - ed_w * 0.032 + nrm * 0.165 + Vector((0, 0, z_stage + 0.44)),
                    p_b7 + ed_w * 0.032 + nrm * 0.165 + Vector((0, 0, z_stage + 0.44)),
                    p_b7 + ed_w * 0.036 + nrm * 0.006 + Vector((0, 0, z_stage + 0.44)),
                    p_b7 - ed_w * 0.036 + nrm * 0.006 + Vector((0, 0, z_stage + 0.44)),
                ], None, 'paint')
                # Upper outward-leaning tapered horn (reaches z_stage + 0.80 m, leaning outward to cradle poles, clear of thatch eave!)
                mb_b7.hexa([
                    p_b7 - ed_w * 0.030 + nrm * 0.165 + Vector((0, 0, z_stage + 0.44)),
                    p_b7 + ed_w * 0.030 + nrm * 0.165 + Vector((0, 0, z_stage + 0.44)),
                    p_b7 + ed_w * 0.032 + nrm * 0.095 + Vector((0, 0, z_stage + 0.44)),
                    p_b7 - ed_w * 0.032 + nrm * 0.095 + Vector((0, 0, z_stage + 0.44)),
                    p_b7 - ed_w * 0.022 + nrm * 0.245 + Vector((0, 0, z_stage + 0.80)),
                    p_b7 + ed_w * 0.022 + nrm * 0.245 + Vector((0, 0, z_stage + 0.80)),
                    p_b7 + ed_w * 0.024 + nrm * 0.185 + Vector((0, 0, z_stage + 0.80)),
                    p_b7 - ed_w * 0.024 + nrm * 0.185 + Vector((0, 0, z_stage + 0.80)),
                ], None, 'paint')
                F_b7 = frame(p_b7 + Vector((0, 0, z_stage + 0.015)), (0, 0, 1), x_hint=tuple(ed_w))
                mb_b7.warp(sh.on_face(i, flat_r(wcr)))
                weeg_objs.append((f'weeg-bracket-flat-7-{bi_7}', mb_b7, F_b7))
        # Recessed 3x3 dark-green-sash stage window mounted cleanly proud of outer clapboards (4K IMG_2051 & IMG_2042!) -> obj:window-flat-<i>
        if has_win:
            w_ctr = mid_w + ed_w * s_win
            ww_w = 0.78
            mb_ww = MeshBuilder()
            # Clear through-wall glazing pane (4 mm thick, inset cleanly inside green casing so outdoor daylight enters drive floor!)
            p_wl = w_ctr - ed_w * (ww_w * 0.5)
            p_wr = w_ctr + ed_w * (ww_w * 0.5)
            mb_ww.hexa([p_wl + nrm * 0.010 + Vector((0, 0, z_wb + 0.040)), p_wr + nrm * 0.010 + Vector((0, 0, z_wb + 0.040)),
                        p_wr + nrm * 0.006 + Vector((0, 0, z_wb + 0.040)), p_wl + nrm * 0.006 + Vector((0, 0, z_wb + 0.040)),
                        p_wl + nrm * 0.010 + Vector((0, 0, z_wt - 0.040)), p_wr + nrm * 0.010 + Vector((0, 0, z_wt - 0.040)),
                        p_wr + nrm * 0.006 + Vector((0, 0, z_wt - 0.040)), p_wl + nrm * 0.006 + Vector((0, 0, z_wt - 0.040))], None, 'window-glass')
            # Dark Zaans-green outer casing & 3x3 inner sash mullions sitting cleanly flush (<= 4 mm off the bevelled courses & clear of glazing!)
            d_w_bot = 0.015 if i == 0 else 0.019  # hugs course 0 on flat 0 & +2 mm clear of the course 1 drip edge on flats 3 & 5
            # flat 0's head lands mid-course, on the bevel (1.8 mm clear); on flats 3 & 5 it reaches the top strip's drip
            # edge (2 mm clear)
            d_w_top = 0.012 if i == 0 else 0.019
            mb_ww.beam(p_wl - ed_w * 0.05 + nrm * d_w_bot + Vector((0, 0, z_wb + 0.018)),
                       p_wr + ed_w * 0.05 + nrm * d_w_bot + Vector((0, 0, z_wb + 0.018)), 0.034, 0.034, up=(0, 0, 1), mat='paint')
            mb_ww.beam(p_wl - ed_w * 0.04 + nrm * d_w_top + Vector((0, 0, z_wt - 0.018)),
                       p_wr + ed_w * 0.04 + nrm * d_w_top + Vector((0, 0, z_wt - 0.018)), 0.034, 0.034, up=(0, 0, 1), mat='paint')
            for p_jb in (p_wl - ed_w * 0.022, p_wr + ed_w * 0.022):
                mb_ww.beam(p_jb + nrm * 0.018 + Vector((0, 0, z_wb + 0.038)),
                           p_jb + nrm * 0.018 + Vector((0, 0, z_wt - 0.038)), 0.034, 0.034, up=tuple(nrm), mat='paint')
            for f_m in (1.0 / 3.0, 2.0 / 3.0):
                p_mv = p_wl.lerp(p_wr, f_m)
                mb_ww.beam(p_mv + nrm * 0.022 + Vector((0, 0, z_wb + 0.038)),
                           p_mv + nrm * 0.022 + Vector((0, 0, z_wt - 0.038)), 0.020, 0.018, up=tuple(nrm), mat='paint')
                z_mh = lerp(z_wb + 0.038, z_wt - 0.038, f_m)
                for seg_a, seg_b in ((0.02, 0.31), (0.36, 0.64), (0.69, 0.98)):
                    mb_ww.beam(p_wl.lerp(p_wr, seg_a) + nrm * 0.022 + Vector((0, 0, z_mh)),
                               p_wl.lerp(p_wr, seg_b) + nrm * 0.022 + Vector((0, 0, z_mh)), 0.018, 0.020, up=(0, 0, 1), mat='paint')
            F_ww = Matrix((
                (ed_w.x, nrm.x, 0.0, w_ctr.x),
                (ed_w.y, nrm.y, 0.0, w_ctr.y),
                (0.0,    0.0,   1.0, z_wb),
                (0.0,    0.0,   0.0, 1.0),
            ))
            mb_ww.warp(sh.on_face(i, flat_r(wcr)))
            weeg_objs.append((f'window-flat-{i}', mb_ww, F_ww))
    # The shell's corner posts on up through this wall to the floor-2 beams; above the wall's top the thatch's inner skin
    # comes in, and they narrow to stay 4 mm inside it
    z_post_top = floors['floor-2'] - V['floors.thickness'] - V['floors.beam_section'][1] - 0.004
    for k in range(8):
        gap_top = max(0.002, sh.r_in(z_post_top) - flat_r(frame_r(z_post_top)) + 0.004)
        mb.solid([sh.post_section_at(k, z_base_top + 0.004), sh.post_section_at(k, wtop - 0.004),
                  sh.post_section_at(k, z_post_top, gap=gap_top)], mat='post-timber')
    M.obj('weeg', mb, Matrix.Identity(4), space='world',
          props=dict(dims=f"{z_stage:.2f}-{wtop:.2f} m, 16 cm tarred plinth, beveled clapboards, 3x3 green-sash windows, stage door {door_w:.2f} x {door_top - z_stage:.2f} m",
                     confidence='measured'))
    for cid, cmb, cF in weeg_objs:
        M.obj(cid, cmb, cF, parent='part:weeg', space='world', prefix='obj:')

    # thatch: outer & inner skins separated by 2 mm across material seams (netted band bi==0 vs upper thatch bi>=1),
    # stopping 3 mm below cap curb_z so cap-frame neuten never clash with thatch.
    # Bottom eave roll (docs/eave-roll-spec.md): a rounded bullnose P1..P7 past the leaning boards, its nose 42.5 cm out
    # (prof[0]'s corner radius, 4.90 m, at 8.245 m), tucking back to the boards' outer face at the wall's top (8.195 m).
    # Grain UV (TEXCOORD_2.v, 1 repeat = 1.6 m): anchored at P1 (s_m = 0.0 -> glTF V = 1.0000); increases UP the flank
    # in Blender (glTF V decreases upward) and decreases DOWN around P1..P7 (glTF V INCREASES monotonically down the roll!).
    mb = MeshBuilder()
    r_wf_th = sh.r_out(wtop)
    z_lip_roll = wtop
    # Control points (dr_m past the boards' outer face at their own height, z_m) from P1 down to P7
    roll_ctrl = [
        (0.363, z_lip_roll + 0.170),  # P1: roll onset (8.365 m) — TEXCOORD_2.v anchor (s_m = 0.0, glTF V = 1.0000)
        (0.405, z_lip_roll + 0.090),  # P2: upper shoulder (8.285 m)
        (0.425, z_lip_roll + 0.050),  # P3: outer nose / belly (8.245 m)
        (0.385, z_lip_roll + 0.027),  # P4: lower bullnose curve (8.222 m)
        (0.290, z_lip_roll + 0.017),  # P5: (8.212 m)
        (0.120, z_lip_roll + 0.005),  # P6: tucked rounded underside (8.200 m)
        (0.000, z_lip_roll),          # P7: the wall's top (8.195 m)
    ]
    # Catmull-Rom 2x subdivision hitting every P1..P7 exactly for a butter-smooth bullnose silhouette (13 rings!)
    def _cr_mid(p0_c, p1_c, p2_c, p3_c):
        return (
            0.5625 * (p1_c[0] + p2_c[0]) - 0.0625 * (p0_c[0] + p3_c[0]),
            max(z_lip_roll, 0.5625 * (p1_c[1] + p2_c[1]) - 0.0625 * (p0_c[1] + p3_c[1])),
        )
    # Include P0 (8.555 m, dr=0.280) as virtual tangent anchor above P1 (the prof[0..1] flank slope -> C1 entry into P1->P2!)
    ctrl_ext = [(0.280, z_lip_roll + 0.360)] + roll_ctrl + [(-0.025, z_lip_roll - 0.0018)]
    # From here on dr is past r_wf_th, one plumb radius (the netted eave end at the visitor's door reads the roll that
    # way): put the boards' lean into each point's dr
    roll_ctrl, ctrl_ext = ([(dr + sh.r_out(z) - r_wf_th, z) for dr, z in pts] for pts in (roll_ctrl, ctrl_ext))
    roll_pts = []
    for k_c in range(len(roll_ctrl) - 1):
        roll_pts.append(roll_ctrl[k_c])
        roll_pts.append(_cr_mid(ctrl_ext[k_c], ctrl_ext[k_c + 1], ctrl_ext[k_c + 2], ctrl_ext[k_c + 3]))
    roll_pts.append(roll_ctrl[-1])
    # Signed arc distance v_m (0.0 at P1, negative going down P1 -> P7 -> glTF TEXCOORD_2.v = 1.0 - v_m / 1.6 INCREASES!)
    roll_v = [0.0]
    for k_r in range(1, len(roll_pts)):
        roll_v.append(roll_v[-1] - math.hypot(roll_pts[k_r][0] - roll_pts[k_r - 1][0],
                                              roll_pts[k_r][1] - roll_pts[k_r - 1][1]))
    roll_rc = [(r_wf_th + dr_r) / math.cos(math.pi / 8) for dr_r, _ in roll_pts]
    roll_octs = [octagon(rc_r, rot) for rc_r in roll_rc]
    z_p1, r_p1 = roll_pts[0][1], roll_rc[0]

    zs = [z for z, _ in prof]
    # Outer flank starts at P1 (v_m = 0.0) for bi=0, continuing seamlessly upward to prof[1]..prof[-1]
    slope_v = [0.0]
    for bi in range(len(prof) - 1):
        za_s, ra_s = (z_p1, r_p1) if bi == 0 else prof[bi]
        zb_s, rb_s = prof[bi + 1]
        slope_v.append(slope_v[-1] + math.hypot(zb_s - za_s, flat_r(rb_s) - flat_r(ra_s)))

    for bi in range(len(prof) - 1):
        za_raw, zb_raw = zs[bi], zs[bi + 1]
        za_out = z_p1 if bi == 0 else (za_raw + (0.002 if bi == 1 else 0.0))
        zb_out = zb_raw - (0.002 if bi == 0 else (0.004 if bi == len(prof) - 2 else 0.0))
        ra_out = r_p1 if bi == 0 else prof[bi][1]
        rb_out = prof[bi + 1][1]
        va, vb = slope_v[bi], slope_v[bi + 1]
        oa, ob = octagon(ra_out, rot), octagon(rb_out, rot)
        ia, ib = octagon(frame_r(za_raw), rot), octagon(frame_r(zb_raw), rot)
        outer_mat = 'thatch-netted' if bi == 0 else 'thatch'
        for i in range(8):
            j = (i + 1) % 8
            La = math.hypot(oa[j][0] - oa[i][0], oa[j][1] - oa[i][1])
            Lb = math.hypot(ob[j][0] - ob[i][0], ob[j][1] - ob[i][1])
            if bi == 0 and i in door_flats:
                # flat 2: the cut skin rests on the head board and the drape (a 3 mm gap showed daylight from the side)
                z_cut = f2['head_board']['z1'] + 0.0008 if i == door_flat else door_top + 0.062
                tdoor_out = min(1.0, (z_cut - za_out) / (zb_out - za_out))
                tdoor_in = min(1.0, (z_cut - za_raw) / (zb_raw - za_raw))
                L0_in = math.hypot(ia[j][0] - ia[i][0], ia[j][1] - ia[i][1])
                if i == door_flat:              # to the open leaf on the north side, to the draped corner on the south
                    s0_out, s1_out = (0.5 + D2.lat(v) / La for v in f2['thatch']['outer_s'])
                    s0_in, s1_in = (0.5 + D2.lat(v) / L0_in for v in f2['thatch']['inner_s'])
                else:
                    s0_out = 0.5 - (door_w / 2 + (0.60 if i == door3_flat else 0.088)) / La
                    s1_out = 0.5 + (door_w / 2 + 0.088) / La
                    s0_in, s1_in = 0.5 - (door_w / 2 + 0.102) / L0_in, 0.5 + (door_w / 2 + 0.102) / L0_in
                pieces_out = [((0.0, s0_out), (0.0, tdoor_out)), ((s1_out, 1.0), (0.0, tdoor_out)), ((0.0, 1.0), (tdoor_out, 1.0))]
                pieces_in = [((0.0, s0_in), (0.0, tdoor_in)), ((s1_in, 1.0), (0.0, tdoor_in)), ((0.0, 1.0), (tdoor_in, 1.0))]
                if i == door_flat:      # both edges stay at their measured places as the skin narrows (jamb, boards)
                    L1_in = math.hypot(ib[j][0] - ib[i][0], ib[j][1] - ib[i][1])
                    s0_top, s1_top = (0.5 + D2.lat(v) / lerp(L0_in, L1_in, tdoor_in) for v in f2['thatch']['inner_s'])
                    pieces_in[0] = ((0.0, s0_in, s0_top), (0.0, tdoor_in))
                    pieces_in[1] = ((s1_in, 1.0, s1_top), (0.0, tdoor_in))
            else:
                pieces_out = [((0.0, 1.0), (0.0, 1.0))]
                pieces_in = [((0.0, 1.0), (0.0, 1.0))]

            # Outer skin FIRST so slot 0 = thatch-netted, slot 1 = cap-interior-thatch, slot 2 = thatch (wp24c_uv contract!):
            # For bi == 0, weld P1..P7 rounded bullnose roll directly onto the bottom of each flat's lower flank piece
            # in ONE shared-vertex strip so normals & TEXCOORD_2.v are 100% smooth & continuous!
            if bi == 0:
                if i in door_flats:
                    # cas_l, cas_r: where the door's casing ends at height z, for backing the gap beside a rounded end
                    if i == door_flat:       # south of the door the netted eave end (below) runs on to the joint
                        t_cut_l, t_cut_r = D2.lat(f2['thatch']['outer_s'][0]), D2.lat(f2['eave_end']['joint_s'])
                        cas_l = lambda z: D2.lat(ENT.line_z(f2['jamb']['n']['outer'])(z) - 0.003)
                        cas_r = None
                    else:
                        t_cut_l = -(door_w / 2 + (0.60 if i == door3_flat else 0.088))
                        t_cut_r = door_w / 2 + 0.088
                        cas_l = lambda z: -(door_w / 2 + 0.058)
                        cas_r = lambda z: door_w / 2 + 0.058
                    # Top piece above door lintel
                    (s0_t, s1_t), (t0_t, t1_t) = pieces_out[2]
                    def Po_t(s, tt):
                        xa, ya = lerp(oa[i][0], oa[j][0], s), lerp(oa[i][1], oa[j][1], s)
                        xb, yb = lerp(ob[i][0], ob[j][0], s), lerp(ob[i][1], ob[j][1], s)
                        return (lerp(xa, xb, tt), lerp(ya, yb, tt), lerp(za_out, zb_out, tt))
                    def UVo_t(s, tt):
                        return ((s - 0.5) * lerp(La, Lb, tt), lerp(va, vb, tt))
                    mb.add([Po_t(s0_t, t0_t), Po_t(s1_t, t0_t), Po_t(s1_t, t1_t), Po_t(s0_t, t1_t)],
                           [(0, 1, 2, 3)], None, outer_mat,
                           uvs=[[UVo_t(s0_t, t0_t), UVo_t(s1_t, t0_t), UVo_t(s1_t, t1_t), UVo_t(s0_t, t1_t)]])
                    side_specs = [
                        ('left',  0.0, s0_out, tdoor_out, None, t_cut_l),
                        ('right', 0.5 + t_cut_r / La, 1.0, tdoor_out, t_cut_r, None),
                    ]
                else:
                    side_specs = [('full', 0.0, 1.0, 1.0, None, None)]

                for side_tag, s0_fl, s1_fl, t_top_fl, t_cut_lo, t_cut_hi in side_specs:
                    # Build unified vertical vertex ladder from bottom (P7) -> P6 -> ... -> P1 -> top of flank piece (t_top_fl)
                    # Row 0 = P7 (innermost tuck), ..., Row len(roll_pts)-1 = P1, Row len(roll_pts) = top of bi=0 piece!
                    v_list = []
                    uv_rows = []
                    n_rpts = len(roll_pts)
                    for kr_rev in range(n_rpts - 1, -1, -1):
                        dr_r, z_r = roll_pts[kr_rev]
                        v_r = roll_v[kr_rev]
                        o_r = roll_octs[kr_rev]
                        L_r = math.hypot(o_r[j][0] - o_r[i][0], o_r[j][1] - o_r[i][1])
                        # Horizontal quarter-round door-jamb fillet (~7.5 cm radius on bottom 8.5 cm of roll, docs/eave-roll-spec.md!)
                        h_fil = max(0.0, min(1.0, (8.250 - z_r) / (8.250 - z_lip_roll)))
                        fil_off = 0.075 * (1.0 - math.sqrt(max(0.0, 1.0 - h_fil * h_fil)))
                        if side_tag == 'right' and i == door_flat:
                            fil_off = 0.0                                   # joins the netted eave end square
                        if side_tag == 'left':
                            sa_r = 0.0
                            sb_r = max(0.02, 0.5 + (t_cut_hi - fil_off) / L_r)
                        elif side_tag == 'right':
                            sa_r = min(0.98, 0.5 + (t_cut_lo + fil_off) / L_r)
                            sb_r = 1.0
                        else:
                            sa_r, sb_r = 0.0, 1.0
                        p_a = (lerp(o_r[i][0], o_r[j][0], sa_r), lerp(o_r[i][1], o_r[j][1], sa_r), z_r)
                        p_b = (lerp(o_r[i][0], o_r[j][0], sb_r), lerp(o_r[i][1], o_r[j][1], sb_r), z_r)
                        v_list.extend([p_a, p_b])
                        uv_rows.append(((sa_r - 0.5) * L_r, v_r, (sb_r - 0.5) * L_r, v_r))
                    # Top row of the straight bi=0 flank piece (at tt = t_top_fl, welded directly onto P1!).  The flank
                    # narrows with height, so a cut edge drawn as a share of its width closes in on the doorway: hold
                    # it 6 cm clear of the door (the lintel reaches 5.55 cm past it).
                    w_top = lerp(La, Lb, t_top_fl)
                    s0_top, s1_top = s0_fl, s1_fl
                    if side_tag == 'left' and i != door_flat:
                        s1_top = min(s1_fl, 0.5 - (door_w / 2 + 0.060) / w_top)
                    elif side_tag == 'right' and i != door_flat:
                        s0_top = max(s0_fl, 0.5 + (door_w / 2 + 0.060) / w_top)
                    xa_t0, ya_t0 = lerp(oa[i][0], oa[j][0], s0_top), lerp(oa[i][1], oa[j][1], s0_top)
                    xb_t0, yb_t0 = lerp(ob[i][0], ob[j][0], s0_top), lerp(ob[i][1], ob[j][1], s0_top)
                    xa_t1, ya_t1 = lerp(oa[i][0], oa[j][0], s1_top), lerp(oa[i][1], oa[j][1], s1_top)
                    xb_t1, yb_t1 = lerp(ob[i][0], ob[j][0], s1_top), lerp(ob[i][1], ob[j][1], s1_top)
                    p_ta = (lerp(xa_t0, xb_t0, t_top_fl), lerp(ya_t0, yb_t0, t_top_fl), lerp(za_out, zb_out, t_top_fl))
                    p_tb = (lerp(xa_t1, xb_t1, t_top_fl), lerp(ya_t1, yb_t1, t_top_fl), lerp(za_out, zb_out, t_top_fl))
                    v_list.extend([p_ta, p_tb])
                    v_top = lerp(va, vb, t_top_fl)
                    uv_rows.append(((s0_top - 0.5) * w_top, v_top, (s1_top - 0.5) * w_top, v_top))
                    f_list = []
                    u_list = []
                    n_rows_tot = len(uv_rows)
                    for r_idx in range(n_rows_tot - 1):
                        i00, i01 = 2 * r_idx, 2 * r_idx + 1
                        i10, i11 = 2 * (r_idx + 1), 2 * (r_idx + 1) + 1
                        f_list.append((i00, i01, i11, i10))
                        u0a, v0a, u0b, v0b = uv_rows[r_idx]
                        u1a, v1a, u1b, v1b = uv_rows[r_idx + 1]
                        u_list.append([(u0a, v0a), (u0b, v0b), (u1b, v1b), (u1a, v1a)])
                    mb.add(v_list, f_list, None, outer_mat, uvs=u_list)
                    if side_tag == 'right' and i == door_flat:       # the netted eave end beside the visitor's door
                        ENT.eave_end(_ent_g, mb, D2, roll_pts, roll_v, r_wf_th,
                                     ((z_p1, flat_r(r_p1)), (zb_out, flat_r(rb_out))), (va, vb),
                                     lerp(za_out, zb_out, t_top_fl), t_cut_r, outer_mat)
                    # Close the door-cutout rounded cushion end-cap cleanly back to inner skin (watertight solid bullnose end!)
                    if side_tag == 'left' or (side_tag == 'right' and i != door_flat):
                        p_end_verts = [v_list[2 * r_idx + (1 if side_tag == 'left' else 0)] for r_idx in range(n_rpts)]
                        # ...and on up the flank's cut edge to the door head: one end face from the tuck up, no slit
                        p_end_verts.append(v_list[2 * n_rpts + (1 if side_tag == 'left' else 0)])
                        end_v = [roll_v[n_rpts - 1 - k] for k in range(n_rpts)] + [v_top]
                        o_hub = octagon((r_wf_th + 0.030) / math.cos(math.pi / 8), rot)
                        L_hub = math.hypot(o_hub[j][0] - o_hub[i][0], o_hub[j][1] - o_hub[i][1])
                        s_hub = 0.5 + ((t_cut_hi if side_tag == 'left' else t_cut_lo) / L_hub)
                        p_hub = (lerp(o_hub[i][0], o_hub[j][0], s_hub), lerp(o_hub[i][1], o_hub[j][1], s_hub), 8.265)
                        # ...and back to the inner lining, top and bottom (3 mm short of it, not touching): the reed's whole
                        # cut section is closed
                        def on_lining(z, t, off=0.003):
                            r_l = lerp(frame_r(za_raw), frame_r(zb_raw), (z - za_raw) / (zb_raw - za_raw))
                            o_l = octagon(r_l + off / math.cos(math.pi / 8), rot)
                            s_l = 0.5 + t / math.hypot(o_l[j][0] - o_l[i][0], o_l[j][1] - o_l[i][1])
                            return (lerp(o_l[i][0], o_l[j][0], s_l), lerp(o_l[i][1], o_l[j][1], s_l), z)
                        u_edge_c = (t_cut_hi if side_tag == 'left' else t_cut_lo)
                        k_t = 2 if side_tag == 'left' else 0        # where uv_rows keeps the cut edge's own offset
                        z_in0, z_in1 = za_raw + 0.003, p_end_verts[-1][2]
                        t_in0, t_in1 = uv_rows[0][k_t], uv_rows[-1][k_t]
                        cap_v = [p_hub] + p_end_verts + [on_lining(z_in1, t_in1), on_lining(z_in0, t_in0)]
                        end_uv = [(u_edge_c, v) for v in end_v] + [(u_edge_c + 0.2, v_top), (u_edge_c + 0.2, roll_v[-1])]
                        cap_f = []
                        cap_u = []
                        for kc_e in range(len(end_uv)):
                            kc_n = (kc_e + 1) % len(end_uv)
                            # it faces the doorway: north of the door (the 'left' piece) along +s, south of it along -s
                            if side_tag == 'left':
                                cap_f.append((0, kc_n + 1, kc_e + 1))
                                cap_u.append([(u_edge_c, -0.10), end_uv[kc_n], end_uv[kc_e]])
                            else:
                                cap_f.append((0, kc_e + 1, kc_n + 1))
                                cap_u.append([(u_edge_c, -0.10), end_uv[kc_e], end_uv[kc_n]])
                        mb.add(cap_v, cap_f, None, outer_mat, uvs=cap_u)
                        # The rounded end stands off the door's casing: back that gap from the end face to the jamb, or one
                        # looks into the mill past it (the lining draws from inside only).
                        cas = cas_l if side_tag == 'left' else cas_r
                        t_j0, t_j1 = cas(z_in0), cas(z_in1)
                        if side_tag == 'left':
                            back = [(z_in0, t_in0), (z_in0, t_j0), (z_in1, t_j1), (z_in1, t_in1)]
                        else:
                            back = [(z_in0, t_j0), (z_in0, t_in0), (z_in1, t_in1), (z_in1, t_j1)]
                        # two faces 4 mm apart: seen from the stage and from inside
                        mb.add([on_lining(z, t, 0.007) for z, t in back], [(0, 1, 2, 3)], None, outer_mat,
                               uvs=[[(t, z - z_p1) for z, t in back]])
                        mb.add([on_lining(z, t) for z, t in back], [(0, 3, 2, 1)], None, outer_mat,
                               uvs=[[(t, z - z_p1) for z, t in (back[0], back[3], back[2], back[1])]])
            else:
                for (s0, s1), (t0, t1) in pieces_out:
                    def Po(s, tt):
                        xa = lerp(oa[i][0], oa[j][0], s)
                        ya = lerp(oa[i][1], oa[j][1], s)
                        xb = lerp(ob[i][0], ob[j][0], s)
                        yb = lerp(ob[i][1], ob[j][1], s)
                        return (lerp(xa, xb, tt), lerp(ya, yb, tt), lerp(za_out, zb_out, tt))
                    def UVo(s, tt):
                        w_loc = lerp(La, Lb, tt)
                        return ((s - 0.5) * w_loc, lerp(va, vb, tt))
                    mb.add([Po(s0, t0), Po(s1, t0), Po(s1, t1), Po(s0, t1)], [(0, 1, 2, 3)], None, outer_mat,
                           uvs=[[UVo(s0, t0), UVo(s1, t0), UVo(s1, t1), UVo(s0, t1)]])

            # Inner skin SECOND (slot 1 = cap-interior-thatch, continuous across z=9.20)
            za_in = za_raw
            zb_in = zb_raw - (0.004 if bi == len(prof) - 2 else 0.0)
            for (s0, s1, *s_hi), (t0, t1) in pieces_in:
                # a third entry is the cut edge's place at the top: the piece's right edge (from 0) or left edge (to 1)
                s0_top, s1_top = (s0, s_hi[0] if s_hi else s1) if s0 == 0.0 else (s_hi[0] if s_hi else s0, s1)
                def Pi(s, tt):
                    xa = lerp(ia[i][0], ia[j][0], s)
                    ya = lerp(ia[i][1], ia[j][1], s)
                    xb = lerp(ib[i][0], ib[j][0], s)
                    yb = lerp(ib[i][1], ib[j][1], s)
                    return (lerp(xa, xb, tt), lerp(ya, yb, tt), lerp(za_in, zb_in, tt))
                def UVi(s, tt):
                    w_loc = lerp(La, Lb, tt)
                    return ((s - 0.5) * w_loc, lerp(va, vb, tt))
                mb.add([Pi(s0, t0), Pi(s1, t0), Pi(s1_top, t1), Pi(s0_top, t1)], [(0, 3, 2, 1)], None, 'cap-interior-thatch',
                       uvs=[[UVi(s0, t0), UVi(s0_top, t1), UVi(s1_top, t1), UVi(s1, t0)]])
    # Top rim cap at curb_z (upward +Z outward normal)
    z_lip, r_lip = prof[-1][0] - 0.004, prof[-1][1]
    oo, ii = octagon(r_lip - 0.004, rot), octagon(frame_r(prof[-1][0]) + 0.004, rot)
    for i in range(8):
        j = (i + 1) % 8
        p_oa = (oo[i][0], oo[i][1], z_lip + 0.002)
        p_ob = (oo[j][0], oo[j][1], z_lip + 0.002)
        p_ib = (ii[j][0], ii[j][1], z_lip + 0.002)
        p_ia = (ii[i][0], ii[i][1], z_lip + 0.002)
        mb.add([p_oa, p_ob, p_ib, p_ia], [(0, 1, 2, 3)], None, 'thatch')
    # Deep white timber door casings (kozijn) + sheared reed-thatch opening thickness closure matching real De Kat
    # (data/capture-2026-11-30/IMG_2052.mov: st-2052-door-f2.jpg, 2052-t25.jpg, 2052-t29.jpg; IMG_2040.mov: st-2040-deck-e.png):
    # NO invented green hood/fascia/cheeks — the reed thatch itself wraps directly onto the white door head lintel & jambs!
    def flank_r(z):
        """Flat distance of the thatch's lower flank (a straight face from P1 up to the profile's second point)."""
        return lerp(flat_r(r_p1), flat_r(prof[1][1]), (z - z_p1) / (prof[1][0] - z_p1))

    for df_idx in door_flats:
        (dx0, dy0), (dx1, dy1) = wc[df_idx], wc[(df_idx + 1) % 8]
        df_mid = Vector(((dx0 + dx1) * 0.5, (dy0 + dy1) * 0.5, 0.0))
        df_nrm = df_mid.normalized()
        df_tan = Vector((dx1 - dx0, dy1 - dy0, 0.0)).normalized()
        r_wf = flat_r(wcr)
        if df_idx == door_flat:
            # the visitor's doorway has its own measured joinery (mill/entry.py door_frame): only the reed closure here
            t_lo_a, t_hi_a = (D2.lat(v) for v in f2['thatch']['outer_s'])
            z_hd0 = f2['head_board']['z1'] + 0.0008              # the reed rests on the head board and the north jamb
            t_lo_clr = D2.lat(f2['jamb']['n']['outer'][0]) - 0.060
            n_o = f2['jamb']['n']['outer']
            bk_end = lambda z, n_o=n_o: D2.lat(n_o[0] + n_o[2] * (z - n_o[1]) - 0.001)    # follows the jamb's lean
        else:
            # Crisp white stage-door jambs (mill-paint-greens/white-trim) & deep white head lintel, built on the plumb
            # face r_wf, then leaned with the boards
            j_in, j_out = 0.048, 0.088
            casing_from = len(mb.verts)

            def under_thatch(z, r=r_wf + j_out):
                """The casing's outer face at height z (on the plumb face): j_out proud of the boards, but never nearer
                than 4 mm to the thatch's surface, which pulls in above the eave and wraps over the door head."""
                return min(r, flank_r(z) - 0.004 - (sh.lip(z) - r_wf))

            z_jamb_top = door_top - 0.003
            z_jamb = [z_stage + 0.004, z_jamb_top]
            over_bot = flank_r(z_p1) - 0.004 - sh.lip(z_p1) - j_out
            over_top = flank_r(z_jamb_top) - 0.004 - sh.lip(z_jamb_top) - j_out
            if over_top < 0.0 < over_bot:          # the height where the thatch comes down onto the jambs' face
                z_jamb.insert(1, lerp(z_p1, z_jamb_top, over_bot / (over_bot - over_top)))
            for sgn in (-1, 1):
                t_jamb = sgn * (door_w / 2 + 0.028)
                mb.solid([[df_nrm * u + df_tan * v + Vector((0, 0, z))
                           for u, v in ((r_wf - j_in, t_jamb - 0.0275), (under_thatch(z), t_jamb - 0.0275),
                                        (under_thatch(z), t_jamb + 0.0275), (r_wf - j_in, t_jamb + 0.0275))]
                          for z in z_jamb], mat='door-white-trim')
            # Deep white head lintel (2 mm tight joint to the jambs), back to the inner thatch skin
            r_hd_l_in = min(r_wf - 0.060, flat_r(frame_r(door_top + 0.059)) + 0.016 - (sh.lip(door_top + 0.059) - r_wf))
            r_hd_l_out = under_thatch(door_top + 0.059)
            dc_hl = df_nrm * (0.5 * (r_hd_l_in + r_hd_l_out))
            mb.beam(dc_hl - df_tan * (door_w / 2 + 0.0555) + Vector((0, 0, door_top + 0.029)),
                    dc_hl + df_tan * (door_w / 2 + 0.0555) + Vector((0, 0, door_top + 0.029)),
                    r_hd_l_out - r_hd_l_in, 0.060, up=(0, 0, 1), mat='door-white-trim')
            mb.warp(sh.on_face(df_idx, r_wf), since=casing_from)
            t_lo_a = -(door_w / 2 + (0.60 if df_idx == door3_flat else 0.088))
            t_hi_a = door_w / 2 + 0.088
            z_hd0 = door_top + 0.063
            t_lo_clr = -(door_w / 2 + 0.060)
            bk_end = lambda z: -(door_w / 2 + 0.062)
        # Sheared reed-thatch opening thickness closure (mat='thatch'): caps the hollow between outer & inner thatch skins
        # so the reed thatch itself rests directly atop the door head
        z_hd1 = z_hd0 + 0.016
        L_out_0 = 2.0 * r_p1 * math.sin(math.pi / 8)         # the lower flank's width where it starts (P1)
        L_out_1 = 2.0 * profile_r(prof, z_hd0) * math.sin(math.pi / 8)
        s_lo_out = 0.5 + t_lo_a / L_out_0
        s_hi_out = 0.5 + t_hi_a / L_out_0
        t_lo_1, t_hi_1 = (s_lo_out - 0.5) * L_out_1, (s_hi_out - 0.5) * L_out_1      # the cut's top, as built above
        if df_idx != door_flat:
            t_lo_1, t_hi_1 = min(t_lo_1, -(door_w / 2 + 0.060)), max(t_hi_1, door_w / 2 + 0.060)
        # (a) Horizontal sheared-reed brow underside directly atop the white door head lintel (4 mm above lintel, 4 mm inside outer skin!)
        r_th_in = flat_r(frame_r(z_hd1)) + 0.008
        r_th_out = flat_r(profile_r(prof, z_hd1)) - 0.008
        pa_h = df_tan * (t_lo_1 + 0.004)
        pb_h = df_tan * (t_hi_1 - 0.004)
        mb.hexa([
            pa_h + df_nrm * r_th_out + Vector((0, 0, z_hd0)), pb_h + df_nrm * r_th_out + Vector((0, 0, z_hd0)),
            pb_h + df_nrm * r_th_in + Vector((0, 0, z_hd0)),  pa_h + df_nrm * r_th_in + Vector((0, 0, z_hd0)),
            pa_h + df_nrm * r_th_out + Vector((0, 0, z_hd1)), pb_h + df_nrm * r_th_out + Vector((0, 0, z_hd1)),
            pb_h + df_nrm * r_th_in + Vector((0, 0, z_hd1)),  pa_h + df_nrm * r_th_in + Vector((0, 0, z_hd1)),
        ], None, 'thatch')
        if df_idx == door_flat:
            # flat 2's netted drape and eave end stand 8 mm behind the reed above them: carry the brow on over the eave
            # end's corner (0.9 mm above its top) so no eye below looks up into the hollow between the two skins
            t_a, t_b = pb_h.dot(df_tan) - 0.006, D2.lat(f2['drape']['edge'][-1][0]) + 0.05
            mb.hexa([df_tan * t + df_nrm * r + Vector((0, 0, z)) for z in (z_hd0 + 0.0009, z_hd1)
                     for t, r in ((t_a, r_th_out), (t_b, r_th_out), (t_b, r_th_in), (t_a, r_th_in))], None, 'thatch')
        # (b) Left & right sheared-reed side-edge thickness caps above the 8.5 cm rounded eave-roll fillet (z_p1..z_hd0)
        #     (kept strictly clear of white jambs, Flat-2 red cheek trim & the closed bullnose cushion end-cap!)
        z_ck0, z_ck1 = z_p1 + 0.002, z_hd0 - 0.003
        r_ck_in0 = flat_r(frame_r(z_ck0)) + 0.015
        r_ck_in1 = flat_r(frame_r(z_ck1)) + 0.010
        r_ck_out0 = flat_r(r_p1) - 0.008
        r_ck_out1 = flat_r(profile_r(prof, z_ck1)) - 0.008
        t_hi_clr = door_w / 2 + 0.060
        ta_l1 = min(t_lo_1 + 0.004, t_lo_clr - 0.016)
        tb_l1 = min(t_lo_1 + 0.018, t_lo_clr - 0.003)
        ta_r1 = max(t_hi_1 - 0.018, t_hi_clr + 0.002)
        tb_r1 = max(t_hi_1 - 0.004, ta_r1 + 0.005)
        caps = [((t_lo_a + 0.004, t_lo_a + 0.018), (ta_l1, tb_l1))]
        if df_idx != door_flat:                   # flat 2's south side is the draped corner, built with its door
            caps.append(((t_hi_a - 0.018, t_hi_a - 0.004), (ta_r1, tb_r1)))
        for (ta0, tb0), (ta1, tb1) in caps:
            mb.hexa([
                df_tan * ta0 + df_nrm * r_ck_out0 + Vector((0, 0, z_ck0)), df_tan * tb0 + df_nrm * r_ck_out0 + Vector((0, 0, z_ck0)),
                df_tan * tb0 + df_nrm * r_ck_in0 + Vector((0, 0, z_ck0)),  df_tan * ta0 + df_nrm * r_ck_in0 + Vector((0, 0, z_ck0)),
                df_tan * ta1 + df_nrm * r_ck_out1 + Vector((0, 0, z_ck1)), df_tan * tb1 + df_nrm * r_ck_out1 + Vector((0, 0, z_ck1)),
                df_tan * tb1 + df_nrm * r_ck_in1 + Vector((0, 0, z_ck1)),  df_tan * ta1 + df_nrm * r_ck_in1 + Vector((0, 0, z_ck1)),
            ], None, 'thatch')
        # (c) Sheared-reed recess backing ONLY behind open door leaf swing (Flats 2 & 6, left of jamb) so no interior skin peeks out
        if df_idx in (door_flat, door3_flat):
            # flat 2: up into the brow (one material), so no slit is left between them
            z_bk0, z_bk1 = wtop + 0.003, z_hd0 + (0.006 if df_idx == door_flat else -0.003)
            tb_bk0, tb_bk1 = bk_end(z_bk0), bk_end(z_bk1)
            ta_bk0 = t_lo_a + 0.022
            ta_bk1 = tb_l1 + 0.004
            if min(tb_bk0, tb_bk1) > max(ta_bk0, ta_bk1) + 0.02:
                r_bk_in0 = flat_r(frame_r(z_bk0)) + 0.008
                r_bk_in1 = flat_r(frame_r(z_bk1)) + 0.008
                mb.hexa([
                    df_tan * ta_bk0 + df_nrm * (r_bk_in0 + 0.022) + Vector((0, 0, z_bk0)), df_tan * tb_bk0 + df_nrm * (r_bk_in0 + 0.022) + Vector((0, 0, z_bk0)),
                    df_tan * tb_bk0 + df_nrm * r_bk_in0 + Vector((0, 0, z_bk0)),           df_tan * ta_bk0 + df_nrm * r_bk_in0 + Vector((0, 0, z_bk0)),
                    df_tan * ta_bk1 + df_nrm * (r_bk_in1 + 0.022) + Vector((0, 0, z_bk1)), df_tan * tb_bk1 + df_nrm * (r_bk_in1 + 0.022) + Vector((0, 0, z_bk1)),
                    df_tan * tb_bk1 + df_nrm * r_bk_in1 + Vector((0, 0, z_bk1)),           df_tan * ta_bk1 + df_nrm * r_bk_in1 + Vector((0, 0, z_bk1)),
                ], None, 'thatch')

    # Upper-floor interior octagonal timber frame (Molen De Kat, achtkantstijl_ondertafelement_veldkruis.jpg &
    # achtkantstijl_veldkruis.jpg): 8 heavy sloping corner posts (achtkantstijlen), octagonal floor perimeter ring beams
    # (ondertafelement / tussenregels), horizontal reed-lathing battens (rietlatten), central vertical mid-posts
    # (tussenstijlen) & diagonal St. Andrew's X-braces (veldkruisen) — layered strictly inside inner thatch and well
    # outside floor-2/3, ladders, curb, and shaft-up! (Open interior above floor-3 to curb; perimeter ring beam at z_mid_f3.)
    z2_f, z3_f = floors['floor-2'], floors['floor-3']
    z_mid_f3 = max(14.20, round(0.5 * (z3_f + curb_z), 2))
    oct_tiers = [
        # (z_bot, z_top, has_ring_beam_at_bot, chord_extra_inset, skip_door_bay)
        (max(wtop + 0.025, z2_f + 0.140), z3_f - 0.450, False, 0.055, True),    # braces' top ends under floor 3
        (z3_f + 0.140, z_mid_f3 - 0.430, True,  0.072, False),
        (z_mid_f3 + 0.140, curb_z - 0.460, True, 0.028, False),
    ]
    # Exact linear corner radius of the triangulated inner thatch mesh (matches ia->ib interpolation across prof bands!)
    inner_knots = [(z_k, frame_r(z_k)) for z_k in zs]

    def inner_thatch_r(zq):
        for (z0k, r0k), (z1k, r1k) in zip(inner_knots, inner_knots[1:]):
            if z0k <= zq <= z1k:
                return lerp(r0k, r1k, (zq - z0k) / max(1e-6, z1k - z0k))
        return inner_knots[0][1] if zq < inner_knots[0][0] else inner_knots[-1][1]

    # 1. Broad chamfered octagonal horizontal perimeter ring beams (ondertafelement / tussenregels, c-achtkant Panel 6, est.)
    # sitting cleanly atop floor-2 (non-door bays), floor-3, and upper perimeter ring z_mid_f3 (above window-thatch-flat-3/7)!
    for z_rb, skip_rb_door in ((z2_f, True), (z3_f, False), (z_mid_f3, False)):
        r_rb = (wcr - 0.22) if (z_rb <= wtop) else (inner_thatch_r(z_rb + 0.150) - 0.140)
        rc_rb = octagon(r_rb, rot)
        for i in range(8):
            if skip_rb_door and i in door_flats:
                continue
            j = (i + 1) % 8
            pa_rb = Vector((rc_rb[i][0], rc_rb[i][1], z_rb + 0.069))
            pb_rb = Vector((rc_rb[j][0], rc_rb[j][1], z_rb + 0.069))
            dv_rb = (pb_rb - pa_rb).normalized()
            in_rb = -(0.5 * (pa_rb + pb_rb))
            in_rb.z = 0.0
            in_rb.normalize()
            mb.beam(pa_rb + dv_rb * 0.030, pb_rb - dv_rb * 0.030, 0.135, 0.132, up=(0, 0, 1), mat='cap-frame-oak')
            # Radial timber wall-plate corbel tying ring beam outer face cleanly to inner thatch skin (6 mm clear above corbel top, 0 clash!)
            p_rb_mid = 0.5 * (pa_rb + pb_rb)
            r_in_flat = flat_r(inner_thatch_r(z_rb + 0.110)) - 0.006
            r_rb_out = flat_r(r_rb) + 0.0675
            if r_in_flat > r_rb_out + 0.008:
                mb.beam(p_rb_mid - in_rb * 0.071, p_rb_mid - in_rb * (0.0675 + (r_in_flat - r_rb_out)), 0.120, 0.060, up=(0, 0, 1), mat='cap-frame-oak')
            # Forged corner tie-bolt heads on inner face near each octagon joint (c-achtkant Panel 6!)
            for p_bt in (pa_rb + dv_rb * 0.22, pb_rb - dv_rb * 0.22):
                mb.cylinder(0.016, 0.0, 0.018, n=6,
                            m=frame(p_bt + in_rb * 0.070, in_rb, (0, 0, 1)), mat='drive-iron')
    # 2. Tiered corner posts (achtkantstijlen), reed-lathing battens (rietlatten), mid-posts (tussenstijlen) & chunky stepped X-braces (veldkruisen)
    for z_ta, z_tb, _has_rb, ex_in, skip_door in oct_tiers:
        # Compute safe corner radii following the concave Dutch waist (0 thatch overlap & <= 8 mm connectivity!)
        off_c = 0.102 if z_ta >= z3_f - 0.05 else 0.125
        ra_c = inner_thatch_r(z_ta) - off_c
        rb_c = inner_thatch_r(z_tb) - off_c
        ca_t = octagon(ra_c, rot)
        cb_t = octagon(rb_c, rot)
        # 8 sloping heavy corner posts (achtkantstijlen, 0.130 x 0.130 m)
        if z_tb - z_ta > 2.4:
            z_tm = 0.5 * (z_ta + z_tb)
            cm_t = octagon(inner_thatch_r(z_tm) - off_c, rot)
            for i in range(8):
                ur_p = Vector((ca_t[i][0], ca_t[i][1], 0.0)).normalized()
                mb.beam(Vector((ca_t[i][0], ca_t[i][1], z_ta + 0.004)),
                        Vector((cm_t[i][0], cm_t[i][1], z_tm - 0.004)), 0.130, 0.130, up=tuple(-ur_p), mat='cap-frame-oak')
                mb.beam(Vector((cm_t[i][0], cm_t[i][1], z_tm + 0.004)),
                        Vector((cb_t[i][0], cb_t[i][1], z_tb - 0.004)), 0.130, 0.130, up=tuple(-ur_p), mat='cap-frame-oak')
        else:
            for i in range(8):
                p_a = Vector((ca_t[i][0], ca_t[i][1], z_ta + 0.004))
                p_b = Vector((cb_t[i][0], cb_t[i][1], z_tb - 0.004))
                ur_p = Vector((ca_t[i][0], ca_t[i][1], 0.0)).normalized()
                mb.beam(p_a, p_b, 0.130, 0.130, up=tuple(-ur_p), mat='cap-frame-oak')
        # Per-bay horizontal rietlatten, vertical mid-post (tussenstijl) & chunky stepped diagonal X-brace (veldkruis)
        for i in range(8):
            j = (i + 1) % 8
            if skip_door and i in door_flats:
                continue
            mid_xy = Vector(((ca_t[i][0] + ca_t[j][0]) * 0.5, (ca_t[i][1] + ca_t[j][1]) * 0.5, 0.0))
            in_n = -mid_xy.normalized()
            # (a) Horizontal wooden reed-lathing battens (rietlatten, ~0.36 m spacing, 6 mm inside triangulated inner thatch!)
            n_lat = max(4, int(round((z_tb - z_ta) / 0.36)))
            for kl in range(n_lat):
                zl = lerp(z_ta + 0.15, z_tb - 0.15, kl / max(1, n_lat - 1))
                rl_f = inner_thatch_r(zl + 0.024)
                ol = octagon(rl_f, rot)
                pl0 = Vector((ol[i][0], ol[i][1], zl)) + in_n * 0.015
                pl1 = Vector((ol[j][0], ol[j][1], zl)) + in_n * 0.015
                dl = (pl1 - pl0).normalized()
                L_lat = (pl1 - pl0).length
                if L_lat > 0.78:
                    mb.beam(pl0 + dl * 0.36, pl1 - dl * 0.36, 0.042, 0.022, up=tuple(in_n), mat='wood-dusted')
            # (b) Central vertical mid-post (tussenstijl, 5 mm inside rietlatten & 6 mm above ring beams!)
            ia_t = octagon(inner_thatch_r(z_ta) - ex_in, rot)
            ib_t = octagon(inner_thatch_r(z_tb) - ex_in, rot)
            pa_0 = Vector((ia_t[i][0], ia_t[i][1], z_ta + 0.004))
            pa_1 = Vector((ia_t[j][0], ia_t[j][1], z_ta + 0.004))
            pb_0 = Vector((ib_t[i][0], ib_t[i][1], z_tb - 0.004))
            pb_1 = Vector((ib_t[j][0], ib_t[j][1], z_tb - 0.004))
            pm_a = 0.5 * (pa_0 + pa_1) + in_n * 0.055
            pm_b = 0.5 * (pb_0 + pb_1) + in_n * 0.055
            mb.beam(pm_a, pm_b, 0.088, 0.044, up=tuple(in_n), mat='cap-frame-oak')
            # (c) Chunky stepped diagonal St. Andrew's X-braces (veldkruisen, 6 mm inside tussenstijl, arm 2 split cleanly 5 mm clear of arm 1!)
            da_t = (pa_1 - pa_0).normalized()
            db_t = (pb_1 - pb_0).normalized()
            q_bl = pa_0 + da_t * 0.38 + in_n * 0.115
            q_br = pa_1 - da_t * 0.38 + in_n * 0.115
            q_tl = pb_0 + db_t * 0.38 + in_n * 0.115
            q_tr = pb_1 - db_t * 0.38 + in_n * 0.115
            mb.beam(q_bl, q_tr, 0.142, 0.064, up=tuple(in_n), mat='cap-frame-oak')
            # True trapezoid diagonal intersection: t_x = L_bot / (L_bot + L_top) so arm 2 meets arm 1 at exact 5 mm!
            L_bot_v = (q_br - q_bl).length
            L_top_v = (q_tr - q_tl).length
            t_cross = L_bot_v / max(1e-4, L_bot_v + L_top_v)
            q_cross = q_br.lerp(q_tl, t_cross)
            d1_x = (q_tr - q_bl).normalized()
            d2 = (q_tl - q_br).normalized()
            sin_x = max(0.35, (d1_x.cross(d2)).length)
            cut_x = (0.071 / sin_x) + 0.005
            if (q_tl - q_br).length > 0.65:
                mb.beam(q_br, q_cross - d2 * cut_x, 0.142, 0.064, up=tuple(in_n), mat='cap-frame-oak')
                mb.beam(q_cross + d2 * cut_x, q_tl, 0.142, 0.064, up=tuple(in_n), mat='cap-frame-oak')
                # Stepped wooden scarf shoulder cleat at lower foot of arm 2 (4 mm proud of arm 2!)
                mb.beam(q_br + d2 * 0.06 + in_n * 0.046, q_br + d2 * 0.34 + in_n * 0.046,
                        0.120, 0.020, up=tuple(in_n), mat='cap-frame-oak')
    # Recessed Zaans-green & red-trimmed upper tower windows tucked cleanly onto outer reed thatch slope -> obj:window-thatch-flat-<i>
    # Measured across ext-2068 (3.0 cm tele), 2058 (3.8 cm tele), 2065 (3.8 cm), re-solved st-2051-cap/st-2041-brake/st-2040-tail & IMG_2052 f193:
    # Mid ring (Flats 0/2/4/6) at z~10.35..11.15 m (right of flat centerline beside interior tussenstijl); upper ring (Flats 3/7) at z~13.25..14.05 m.
    thatch_objs = []

    def thatch_panel(i_fl, z0, z1, s):
        """For something lying on flat i_fl of the thatch from z0 to z1, centred s along the flat: (its foot on the
        surface, across, up the slope, out of it, its height, member, seat).  member(mb, x0, x1, d0, d1, t0, t1, mat)
        builds a piece x across, d out and t up, with a ring at every knot of the thatch's profile it crosses;
        mb.warp(seat) then presses every ring onto the profile, so each piece follows the surface at depth d."""
        oa, ob = octagon(profile_r(prof, z0), rot), octagon(profile_r(prof, z1), rot)
        j = (i_fl + 1) % 8
        p_ba, p_bb = Vector((oa[i_fl][0], oa[i_fl][1], z0)), Vector((oa[j][0], oa[j][1], z0))
        c0 = p_ba.lerp(p_bb, s)
        top = Vector((ob[i_fl][0], ob[i_fl][1], z1)).lerp(Vector((ob[j][0], ob[j][1], z1)), s)
        ed = (p_bb - p_ba).normalized()
        up = (top - c0).normalized()
        n = ed.cross(up).normalized()
        if n.dot(c0) < 0:
            n = -n
        a = rot + math.pi / 4 * (i_fl + 1)
        face = Vector((math.cos(a), math.sin(a), 0.0))
        t_knots = [(z - c0.z) / up.z for z, _ in prof]

        def member(mb_p, x0, x1, d0, d1, t0, t1, mat):
            ts = [t0] + [t for t in t_knots if t0 + 0.004 < t < t1 - 0.004] + [t1]
            mb_p.solid([[c0 + up * t + ed * x + n * d for x, d in ((x0, d0), (x1, d0), (x1, d1), (x0, d1))]
                        for t in ts], mat=mat)

        def seat(v):
            v = Vector(v)
            z = (v - n * (v - c0).dot(n)).z
            return v + n * (face * flat_r(profile_r(prof, z)) + Vector((0, 0, z)) - c0).dot(n)

        return c0, ed, up, n, (top - c0).length, member, seat

    thatch_win_specs = (
        (0, 9.95, 10.70, 0.63),    # Flat 0 (NNE): 3-camera lock (st-2040-tail, st-2041-brake, 2058 48mm tele; audit-g R11)
        (2, 10.33, 11.10, 0.62),   # Flat 2 (WNW): re-solved st-2051-cap & certified IMG_2052 f193
        (4, 10.40, 11.17, 0.62),   # Flat 4 (SSW): telephoto ext-2068 (3.0 cm) & 2065 (3.8 cm)
        (6, 10.38, 11.15, 0.60),   # Flat 6 (ESE): 2065 (3.8 cm), matching mid-ring tier
        (3, 13.28, 14.05, 0.48),   # Flat 3 (WSW): telephoto ext-2068 (3.0 cm), st-2051-cap & IMG_2052 f193
        (7, 12.95, 13.95, 0.55),   # Flat 7 (ENE): 2-camera measured extent (2058 48mm tele & st-2041-brake, ~1.0 m tall; audit-g R11)
    )
    for i_tw, z_tw0, z_tw1, s_tw in thatch_win_specs:
        c0, ed_tw, up_tw, n_tw, h_tw, member, seat = thatch_panel(i_tw, z_tw0, z_tw1, s_tw)
        hw_tw = 0.24
        mb_tw = MeshBuilder()
        # Dark recessed pane backing (inside the green casing, behind the red sash)
        member(mb_tw, -(hw_tw - 0.008), hw_tw - 0.008, 0.002, 0.016, 0.034, h_tw - 0.034, 'shed')
        # Outer Zaans-green casing frame, seated 4 mm off the thatch
        for t in (0.0, h_tw):
            member(mb_tw, -(hw_tw + 0.065), hw_tw + 0.065, 0.004, 0.060, t - 0.028, t + 0.028, 'paint')
        for sg_tw in (-1, 1):
            x_j = sg_tw * (hw_tw + 0.034)
            member(mb_tw, x_j - 0.028, x_j + 0.028, 0.004, 0.060, 0.034, h_tw - 0.034, 'paint')
        # Zaans-red inner sash trim & centre mullion bar (in front of the dark backing)
        for t in (0.052, h_tw - 0.052):
            member(mb_tw, -(hw_tw - 0.012), hw_tw - 0.012, 0.030, 0.054, t - 0.012, t + 0.012, 'paint-red')
        for sg_tw in (-1, 1):
            x_s = sg_tw * (hw_tw - 0.018)
            member(mb_tw, x_s - 0.010, x_s + 0.010, 0.032, 0.052, 0.070, h_tw - 0.070, 'paint-red')
        member(mb_tw, -(hw_tw - 0.036), hw_tw - 0.036, 0.033, 0.051, h_tw / 2 - 0.009, h_tw / 2 + 0.009, 'paint-red')
        mb_tw.warp(seat)
        F_tw = frame(seat(c0 + n_tw * 0.002), (0.0, 0.0, 1.0), x_hint=tuple(ed_tw))
        thatch_objs.append((f'window-thatch-flat-{i_tw}', mb_tw, F_tw))
    # Pass F (8e1235a, IMG_2065 native & IMG_2066 f0040/f0050): tall narrow dark-green recessed upper hatch directly under cap collar on Flat 6
    c0_h6, ed_h6, _, n_h6, h_h6, member_h6, seat_h6 = thatch_panel(6, 13.70, 15.20, 0.50)
    hw_h6 = 0.21
    mb_h6 = MeshBuilder()
    # Recessed dark-green vertical hatch leaf + slim outer dark-green frame cheek, seated 4 mm off the thatch
    member_h6(mb_h6, -(hw_h6 - 0.008), hw_h6 - 0.008, 0.002, 0.018, 0.032, h_h6 - 0.032, 'paint')
    for t in (0.0, h_h6):
        member_h6(mb_h6, -(hw_h6 + 0.048), hw_h6 + 0.048, 0.004, 0.056, t - 0.023, t + 0.023, 'paint')
    for sg_h6 in (-1, 1):
        x_h = sg_h6 * (hw_h6 + 0.024)
        member_h6(mb_h6, x_h - 0.023, x_h + 0.023, 0.004, 0.056, 0.030, h_h6 - 0.030, 'paint')
    mb_h6.warp(seat_h6)
    thatch_objs.append(('hatch-thatch-flat-6', mb_h6,
                        frame(seat_h6(c0_h6 + n_h6 * 0.002), (0.0, 0.0, 1.0), x_hint=tuple(ed_h6))))

    ob_th = M.obj('thatch', mb, Matrix.Identity(4), space='world',
                  props=dict(dims=f"{prof[0][0]:.2f}-{prof[-1][0]:.2f} m, corner radius {prof[0][1]:.2f} -> {prof[-1][1]:.2f} m (AHN), smooth P1..P7 eave roll, interior achtkantstijlen/veldkruisen/rietlatten",
                             confidence=M.conf('octagon.thatch_profile')))
    # Enable smooth vertex normals across the P1..P7 bullnose eave roll & welded lower flank (slot 0 = thatch-netted!)
    me_th = M.objs[ob_th].data
    for poly_th in me_th.polygons:
        if poly_th.material_index == 0 and poly_th.center.z < 9.25:
            poly_th.use_smooth = True
    me_th.update()
    for cid, cmb, cF in thatch_objs:
        M.obj(cid, cmb, cF, parent='part:thatch', space='world', prefix='obj:')

    # curb: sits 5 mm inside octagon inner frame (fixes 16.4 mm gap!) and 4 mm below curb_z (zero clash with thatch or cap-frame)
    mb = MeshBuilder()
    r_curb_out = flat_r(frame_r(curb_z)) - 0.005
    mb.tube(r_curb_out - 0.34, r_curb_out, curb_z - 0.35, curb_z - 0.004, n=48, mat='cap-curb-greased')
    M.obj('curb', mb, Matrix.Identity(4), space='world', props=dict(dims='24 neuten (record)', confidence='estimated'))

    # ------------------------------------------------------------------ the flat-2 stage door's inside and its stairs
    # (release 13, measured from the walk IMG_2052 in mill/entry.py; built here because the floors take their openings,
    # their trimmers and the girder cuts from it). Wall faces, floors, posts and thatch come from the model.
    # the floors' girder centre lines (floor-local y), used by the floors below
    GIRDER_YS = {'floor-1': (-2.80, -1.40, 1.40, 2.80), 'floor-2': (-2.4, -1.2, 1.2, 2.4), 'floor-3': (-2.4, -1.2, 1.2, 2.4)}
    _ectx = ENT.Ctx(girders1=GIRDER_YS['floor-1'], girders2=GIRDER_YS['floor-2'],
        z0=floors['floor-0'], z1=floors['floor-1'], z2=floors['floor-2'], ft=V['floors.thickness'], z_stage=z_stage,
        z_base_top=z_base_top, rot=rot, bearing2=V['stage.door_bearing_deg'], shell=sh,
        # the shell's corner posts end 4 mm under the floor-2 girders
        post_top=floors['floor-2'] - V['floors.thickness'] - V['floors.beam_section'][1] - 0.004,
        wtop=wtop, beam_w=V['floors.beam_section'][0], beam_h=V['floors.beam_section'][1],
        thatch_r=inner_thatch_r,
        # the outer skin's flat radius over the doorway: the lowest flank band, from the eave roll up to prof[1]
        thatch_out=lambda z: flat_r(lerp(r_p1, prof[1][1], (z - z_p1) / (prof[1][0] - 0.002 - z_p1))))
    ENT_OBJS, ENT_INFO = ENT.build(_ent_g, _ectx)
    for _flag in ENT_INFO['flags']:
        print('stage door:', _flag)
    # E01: the visitor's stage door itself, in flat 2 of the stage wall (its boards and thatch opening are cut above)
    _leaf, _pivot = ENT.door_leaf(_ent_g, _ectx)
    M.obj(f'door-flat-{door_flat}', _leaf, translate(_pivot), parent='part:weeg', space='world', prefix='obj:')
    _frame = ENT.door_frame(_ent_g, _ectx)
    M.obj(f'door-flat-{door_flat}-frame', _frame, translate(tuple(min(v[k] for v in _frame.verts) for k in range(3))),
          parent='part:weeg', space='world', prefix='obj:')

    def _add_entry(*ids):
        for _id in ids:
            _emb, _par = ENT_OBJS[_id]
            _lo = tuple(min(v[k] for v in _emb.verts) for k in range(3))
            M.obj(_id, _emb, translate(_lo), parent=_par, space='world', prefix='obj:')

    # ------------------------------------------------------------------ floors (planks with openings, beams cleanly under)
    z1, z2, z3 = floors['floor-1'], floors['floor-2'], floors['floor-3']
    sec = V['upright_shaft.section']
    holes = {
        'floor-1': [], 'floor-2': [], 'floor-3': []
    }
    for side, S in spindle_pos.items():
        holes['floor-1'].append((S, Vector((1, 0, 0)), 0.26, 0.26))
        holes['floor-2'].append((S, Vector((1, 0, 0)), 0.34, 0.34))
    vv = Vector((0, 0, 1)).cross(u)
    # Widened cam-wheel pit slot (~2.28 m nominal, matching real 2.24-2.33 m wheel in P52 & gf-2053-verfwaren)
    holes['floor-1'].append((u * 0.605, u, 0.145, 1.14))
    radials = V['kapperij.chisel_radial']
    sp_rads = V.get('stamperpotten.radial', [1.80, 2.04])
    off_s = V['kapperij.stamper_offset']
    # Two compact machinery slots on floor-1 instead of one giant open pit:
    # (1) pestles slot (r=1.66..2.18, s=off_s+-0.16) — no cams dip below floor-1 at pestle radials!
    # (2) chisels + cam-dip slot (r=2.60..3.48, s=-0.56..+0.92) — clears all 4 chisel stems & r_cam=0.60 cams cleanly!
    holes['floor-1'].append((u * (0.5 * (sp_rads[0] + sp_rads[-1])) + side_v * off_s, u,
                             0.5 * (sp_rads[-1] - sp_rads[0]) + 0.14, 0.16))
    holes['floor-1'].append((u * (0.5 * (radials[0] + radials[-1])) + side_v * 0.18, u,
                             0.5 * (radials[-1] - radials[0]) + 0.12, 0.74))
    for fl in ('floor-2', 'floor-3'):
        pad_us = 0.35 if fl == 'floor-2' else 0.24
        holes[fl].append((Vector((0, 0, 0)), Vector((1, 0, 0)), sec / 2 + pad_us, sec / 2 + pad_us))

    # stairs and ladders: wider stairwell openings so stringers/treads clear floors cleanly
    # Dual ground-floor stairs (docs/decisions.md#the-ground-floor-swap):
    # - obj:stair-0-1-down: at the N wall beside the N Red Room's NE wall (2036-f57 & gf-2053-runners-ne & df-2037-camshaft EXIT)
    # - obj:stair-0-1-up: steep open timber ladder SE beside the open S chalk pair (gf-2053-runners-ne & gf-2053-runners-se)
    stairs = []
    runs = {}
    from mill import drive_down                                  # the north down-stair, its hatch and guard (R13)
    down = drive_down.Flight(z0, z1, V['floors.thickness'])
    bA, tA = down.at(down.foot, 0.0, 0.0), down.at(0.0, 0.0, 0.0)
    dirA = (tA - bA).normalized()
    runA = (tA - bA).length
    stairs.append(('stair-0-1', bA, dirA, z0, z1, 0.50, 'stair'))
    runs['stair-0-1'] = runA
    holes['floor-1'].append(down.hatch())                # the north down-stair's own hatch (drive, R13)
    # Release 13: the openings the walk shows beside the east wall, exact rectangles in the floor's own frame: the well
    # over the ground-floor ladder (floor-1) and the hatch over the roped ladder (floor-2, estimated: never in frame).
    R_inv = rot_z(-rot)
    exact_holes = {'floor-1': ENT_INFO['well'], 'floor-2': [ENT_INFO['hatch']]}
    trimmed_holes = {'floor-1': [ENT_INFO['well_trim']], 'floor-2': [ENT_INFO['hatch']]}
    # stair-1-2 = the lower east flight (X01) from its foot on floor 1 to the flat-6 landing
    _x1 = ENT.x01_line(_ent_g, _ectx)
    bB1 = _x1['f'] + _x1['d'] * _x1['a_floor']
    stairs.append(('stair-1-2', Vector((bB1.x, bB1.y, 0.0)), _x1['d'], z1, _x1['z_top'], 2 * _ent_g['x01']['str_b'], 'stair'))
    runs['stair-1-2'] = _x1['a_top'] - _x1['a_floor']
    # Flat-4 SSW stage-door stairwell opening above raised timber landing (Pass D 7f799b6, df-2052-cam-w, IMG_2052 f0807/f0685!)
    # The landing's frame: 7 cm beyond the leaning boards' inside face at the height of its rails, which end 1.2 cm off it
    in_f4 = -Vector(sh.normal(4))
    t_f4 = Vector(sh.tangent(4))                          # towards corner 5
    mid_f4 = Vector((sh.cx, sh.cy, 0.0)) - in_f4 * (sh.r_in(7.85) + 0.07)
    holes['floor-2'].append((mid_f4 + in_f4 * 0.58 + t_f4 * (-0.87), in_f4, 0.52, 0.64))
    # Single upper ladder from floor-3 (12.20 m) to cap curb landing (16.012 m -> hook top 6.6 mm below part:curb, 0 clash!)
    for name, brg, r_b, za, zb, run in (('ladder-2-3', 65.4, 3.05, z2, z3, 1.10),
                                        ('ladder-3-cap', 290.0, 2.34, z3, curb_z - 0.038, 0.59)):
        q = bvec(brg)
        bottom = q * r_b
        top = q * (r_b - run)
        stairs.append((name, bottom, -q, za, zb, 0.55, 'ladder'))
        runs[name] = run
        nxt = {'ladder-2-3': 'floor-3'}.get(name)
        if nxt:
            holes[nxt].append((top + q * 0.25, q, 0.70, 0.50))
    layout['stairs'] = [(n, list(b), list(dr), a, z) for n, b, dr, a, z, _, _ in stairs]

    beam_w, beam_h = V['floors.beam_section']
    ft = V['floors.thickness']
    # Keep every floor strictly inside its surrounding wall/octagon inner skin (zero floor x base/thatch/stage clash).
    # The drive floor's planks run to 6 mm from the boards' inside face, between the ground posts under them and the
    # shell's posts standing on them.
    inner = {
        'floor-1': sh.r_in(z1) - 0.006,
        'floor-2': (flat_r(wcr) - 0.26) if z2 <= wtop else (flat_r(frame_r(z2)) - 0.18),
        'floor-3': flat_r(frame_r(z3)) - 0.18,
    }
    R_inv = rot_z(-rot)
    PW1 = 0.16  # drive-floor plank width
    for fl, z in (('floor-1', z1), ('floor-2', z2), ('floor-3', z3)):
        poly = octagon(corner_r(inner[fl]), 0.0)
        poly_beams = octagon(corner_r(base_fr - 0.28), 0.0) if fl == 'floor-1' else poly
        hb = []
        for c, along, ha, hp in holes[fl]:
            perp = Vector((0, 0, 1)).cross(along)
            pts = [R_inv @ (c + along * sa * ha + perp * sp * hp) for sa in (-1, 1) for sp in (-1, 1)]
            hb.append((min(p.x for p in pts), max(p.x for p in pts), min(p.y for p in pts), max(p.y for p in pts)))
        mb = MeshBuilder()
        pw = PW1 if fl == 'floor-1' else 0.30
        plank_gap = 0.0 if fl == 'floor-1' else 0.008
        y = -inner[fl] + pw / 2
        while y < inner[fl]:
            ch0, ch1 = convex_chord(poly, y - pw / 2 + 0.005), convex_chord(poly, y + pw / 2 - 0.005)
            if ch0 and ch1:
                iv = (max(ch0[0], ch1[0]), min(ch0[1], ch1[1]))
                cuts = [(x0, x1) for (x0, x1, y0, y1) in hb if y + pw / 2 > y0 and y - pw / 2 < y1]
                # a row is split into strips where an exact opening starts or ends inside it
                half = (pw - plank_gap) / 2
                ex = [h for h in exact_holes.get(fl, []) if h[3] > y - half and h[2] < y + half]
                ys = sorted({y - half, y + half} | {e for h in ex for e in h[2:] if abs(e - y) < half - 0.004})
                for s0, s1 in zip(ys, ys[1:]):
                    cut_s = cuts + [(h[0], h[1]) for h in ex if h[3] > s0 + 0.004 and h[2] < s1 - 0.004]
                    for a, b in interval_subtract(iv, cut_s):
                        if b - a > 0.015:
                            mb.box((b - a, s1 - s0, ft), center=((a + b) / 2, (s0 + s1) / 2, z - ft / 2), m=rot_z(rot),
                                   mat=('floor-drive' if fl == 'floor-1' else 'upper-floor-pine'))
            if fl == 'floor-2':
                # at flat 2 the planks run on past the floor's edge to the back of the door head (inventory E01)
                u, v = (rot_z(rot).to_3x3() @ Vector(a_) for a_ in ((1, 0, 0), (0, 1, 0)))
                row = ENT.box(u * -6.0 + v * (y - (pw - plank_gap) / 2) + Vector((0, 0, z - ft)), u * 12.0,
                              v * (pw - plank_gap), Vector((0, 0, ft)))
                l0, l1 = (D2.lat(f2['plank_ext'][k]) for k in ('s0', 's1'))
                for n_c, d_c in ((-D2.n, -inner[fl]), (D2.n, D2.face - 0.178), (-D2.t, -l0), (D2.t, l1)):
                    row = ENT.cut(row, n_c, d_c)
                ENT.emit(mb, row, 'upper-floor-pine', u)
            y += pw
        # floor-1 main oak girders (moerbalken): inner pair +-1.40 m (clear span 2.52 m frames widened 2.28 m cam-wheel
        # pit slot unbroken, outer arris +-1.54 m hugs spindle-n/s holes +-1.554 m), outer pair +-2.80 m (inner arris
        # +-2.66 m -> 1.12 m clear bay round spindle-s matching gf-2053-verfwaren!). Upper floors keep (-2.4,-1.2,1.2,2.4).
        beam_ys = GIRDER_YS[fl]
        z_bm_ctr = z - ft - 0.003 - beam_h / 2
        bm_mat = 'wood-dusted' if fl == 'floor-1' else 'cap-frame-oak'
        # For floor-2 & floor-3, trim interrupted main girders cleanly into transverse oak trimmer headers (raveelbalken)
        # spanning between flanking main girders so NO cut beam stub or stairwell plank edge cantilevers unsupported in mid-air!
        trimmers = []  # (x_hdr, y_lo_hdr, y_hi_hdr) in local floor frame
        if fl in ('floor-2', 'floor-3'):
            for (hx0, hx1, hy0, hy1) in hb:
                hit_ys = [yb for yb in beam_ys if yb + beam_w / 2 > hy0 and yb - beam_w / 2 < hy1]
                if not hit_ys:
                    continue
                below_ys = [yb for yb in beam_ys if yb + beam_w / 2 <= hy0]
                above_ys = [yb for yb in beam_ys if yb - beam_w / 2 >= hy1]
                if not below_ys or not above_ys:
                    continue
                y_fl_lo = max(below_ys) + beam_w / 2 + 0.004
                y_fl_hi = min(above_ys) - beam_w / 2 - 0.004
                if y_fl_hi - y_fl_lo < 0.25:
                    continue
                for x_hdr in (hx0 - 0.05 - beam_w / 2, hx1 + 0.05 + beam_w / 2):
                    # Verify trimmer header stays inside polygon & strictly clear of all holes
                    ch_lo = convex_chord(poly_beams, y_fl_lo + 0.02)
                    ch_hi = convex_chord(poly_beams, y_fl_hi - 0.02)
                    if not (ch_lo and ch_hi):
                        continue
                    if x_hdr - beam_w / 2 < max(ch_lo[0], ch_hi[0]) + 0.04 or x_hdr + beam_w / 2 > min(ch_lo[1], ch_hi[1]) - 0.04:
                        continue
                    # Reject if header overlaps any opening in hb or another header
                    if any(x_hdr + beam_w / 2 > ox0 - 0.02 and x_hdr - beam_w / 2 < ox1 + 0.02
                           and y_fl_hi > oy0 - 0.02 and y_fl_lo < oy1 + 0.02 for (ox0, ox1, oy0, oy1) in hb):
                        continue
                    if any(abs(x_hdr - tx) < beam_w + 0.015 and y_fl_hi > ty0 - 0.01 and y_fl_lo < ty1 + 0.01
                           for (tx, ty0, ty1) in trimmers):
                        continue
                    trimmers.append((x_hdr, y_fl_lo, y_fl_hi))
        for (x_hdr, y_fl_lo, y_fl_hi) in trimmers:
            mb.box((beam_w, y_fl_hi - y_fl_lo, beam_h), center=(x_hdr, 0.5 * (y_fl_lo + y_fl_hi), z_bm_ctr),
                   m=rot_z(rot), mat=bm_mat)
        for yb in beam_ys:
            ch = convex_chord(poly_beams, yb)
            if not ch:
                continue
            cuts = [(x0 - 0.05, x1 + 0.05) for (x0, x1, y0, y1) in hb if yb + beam_w / 2 > y0 and yb - beam_w / 2 < y1]
            # Also cut main girders cleanly 4 mm shy of any transverse trimmer header they bear into!
            for (x_hdr, y_fl_lo, y_fl_hi) in trimmers:
                if y_fl_lo - 0.01 < yb < y_fl_hi + 0.01:
                    cuts.append((x_hdr - beam_w / 2 - 0.004, x_hdr + beam_w / 2 + 0.004))
            if fl == 'floor-2':
                # floor-2's girders meet the girder over the stair head (BB, mill/entry.py), 4 mm off its faces: the two
                # on the flat-2 door's side stop on its east face (the walk shows the stair head open west of it), the
                # other two run on from its west face
                n_bb, d_bb, depth_bb = ENT.bb_plane(_ent_g)
                nl = R_inv @ n_bb
                xs = [(d - nl.y * yy) / nl.x for d in (d_bb, d_bb - depth_bb) for yy in (yb - beam_w / 2, yb + beam_w / 2)]
                cuts.append((-1e9 if yb > 0 else min(xs) - 0.004, max(xs) + 0.004))
            # Stop beams strictly inside the floor polygon AND 3 mm below floor planks (zero floor x floor/wall clash)
            for a, b in interval_subtract((ch[0] + 0.04, ch[1] - 0.04), cuts):
                if b - a > 0.04:
                    mb.box((b - a, beam_w, beam_h), center=((a + b) / 2, yb, z_bm_ctr), m=rot_z(rot), mat=bm_mat)
        # Flush circular oak trim ring framing the south spindle opening on floor-1 (outer r=0.380 overlaps solid floor-1 planks!)
        if fl == 'floor-1':
            Ss_k = spindle_pos['s']
            mb.tube(0.280, 0.380, z + 0.002, z + 0.015, n=24, m=translate((Ss_k.x, Ss_k.y, 0.0)), mat='wood-dusted')
        # estimated: trimmers flush under the two cut edges of each exact opening, from girder to girder (the planks run
        # beside the girders, so these carry their ends)
        for h in trimmed_holes.get(fl, []):
            if any(yb - beam_w / 2 < h[3] - 0.001 and yb + beam_w / 2 > h[2] + 0.001 for yb in beam_ys):
                raise RuntimeError(f'{fl}: the opening {h} crosses a girder')
            y_lo = max(yb for yb in beam_ys if yb + beam_w / 2 <= h[2] + 0.001) + beam_w / 2 + 0.004
            y_hi = min(yb for yb in beam_ys if yb - beam_w / 2 >= h[3] - 0.001) - beam_w / 2 - 0.004
            for x_a in (h[0] - 0.08, h[1]):
                mb.box((0.08, y_hi - y_lo, 0.10), center=(x_a + 0.04, (y_lo + y_hi) / 2, z - ft - 0.003 - 0.05),
                       m=rot_z(rot), mat=bm_mat)
        M.obj(fl, mb, Matrix.Identity(4), space='world',
              props=dict(nl={'floor-1': 'eerste zolder', 'floor-2': 'stellingzolder',
                             'floor-3': 'zolder'}[fl],
                         en={'floor-1': 'drive floor', 'floor-2': 'stage floor (inside)', 'floor-3': 'upper floor'}[fl],
                         what='Planks on beams, with openings for the shafts, wheels and stairs.',
                         dims=f"top at {z:.2f} m", confidence=M.conf('floors.z')))

    # Exact inward-inset shed footprint (52 mm inside outer wall face, 4 mm clear of 48 mm outer tarred cladding so
    # continuous outer shed walls run cleanly down to -0.046 m with 0 floor-0 x shed and 0 quay x shed clash!)
    def _inset_polygon(pts, d_in):
        sa = 0.5 * sum(pts[k][0] * pts[(k + 1) % len(pts)][1] - pts[(k + 1) % len(pts)][0] * pts[k][1] for k in range(len(pts)))
        ccw = list(pts) if sa > 0 else list(reversed(pts))
        lines = []
        for k in range(len(ccw)):
            x0, y0 = ccw[k]
            x1, y1 = ccw[(k + 1) % len(ccw)]
            dx, dy = x1 - x0, y1 - y0
            L = math.hypot(dx, dy)
            if L < 1e-6:
                continue
            nx, ny = -dy / L, dx / L
            lines.append((x0 + nx * d_in, y0 + ny * d_in, dx / L, dy / L))
        out = []
        for k in range(len(lines)):
            ax_l, ay_l, ux_l, uy_l = lines[k - 1]
            bx_l, by_l, vx_l, vy_l = lines[k]
            det = ux_l * vy_l - uy_l * vx_l
            if abs(det) < 1e-4:
                out.append((bx_l, by_l))
            else:
                tv = ((bx_l - ax_l) * vy_l - (by_l - ay_l) * vx_l) / det
                out.append((ax_l + tv * ux_l, ay_l + tv * uy_l))
        return out

    fp_shed_inner = _inset_polygon(V['shed.footprint'], 0.052)

    # ground floor: a raised timber piling-platform slab tucked 52 mm inside outer shed cladding (z0-0.08 .. z0 = 0.42..0.50 m!)
    mb = MeshBuilder()
    mb.prism_polygon(fp_shed_inner, z0 - 0.08, z0, mat='floor-ground')
    M.obj('floor-0', mb, Matrix.Identity(4), space='world',
          props=dict(nl='begane grond', en='ground floor', what='The ground floor of the base and the shed: the runners, the chopping tub, the Red Room.',
                     dims=f"at {z0:.2f} m", confidence='measured'))

    # stairs and ladders: compute exact tilted stringer foot/head clearance (5 mm above bottom floor, 5 mm below top floor)
    # so stringer feet rest cleanly on lower floors (<= 10 mm) & never clip floor slabs!
    for name, bottom, dirh, za, zb, width, kind in stairs:
        mb = MeshBuilder()
        rise = zb - za
        run = runs[name]
        sideways = Vector((0, 0, 1)).cross(dirh).normalized()
        b_full = Vector((bottom.x, bottom.y, za))
        t_full = b_full + dirh * run + Vector((0, 0, rise))
        h_str = 0.10 if kind == 'ladder' else 0.20
        L_slp = max(1e-4, (t_full - b_full).length)
        dz_trim = 0.5 * h_str * (run / L_slp) + 0.005
        f_bot = min(0.08, dz_trim / max(1e-4, rise))
        f_top = max(0.92, 1.0 - dz_trim / max(1e-4, rise))
        b0 = b_full.lerp(t_full, f_bot)
        t0 = b_full.lerp(t_full, f_top)
        st_mat = 'wood-dusted' if kind == 'stair' else 'cap-frame-oak'
        generic = name != 'stair-1-2'     # the east flight and its rails are built in mill/entry.py
        for sgn in ((-1, 1) if generic else ()):
            off = sideways * sgn * width / 2
            mb.beam(b0 + off, t0 + off, 0.055 if kind == 'ladder' else 0.048, h_str,
                    up=(0, 0, 1), mat=st_mat)
        # Top ledger hook / landing tie-beams bridging stair/ladder head cleanly to upper floor edge or curb (<= 6 mm, 0 clash!)
        if name == 'ladder-2-3':
            for sgn in (-1, 1):
                off = sideways * sgn * width / 2
                mb.beam(t0 + off + Vector((0, 0, 0.02)), t0 + off + dirh * 0.455 + Vector((0, 0, 0.02)), 0.055, 0.055, up=(0, 0, 1), mat=st_mat)
        elif name == 'ladder-3-cap':
            # Hook outward along -dirh (= +q) 104 mm from r_top=1.75 so outer corners sit cleanly 6 mm inside r_curb_in=1.8908 (0 clash!)
            for sgn in (-1, 1):
                off = sideways * sgn * width / 2
                mb.beam(t0 + off + Vector((0, 0, 0.01)), t0 + off - dirh * 0.104 + Vector((0, 0, 0.01)), 0.055, 0.055, up=(0, 0, 1), mat=st_mat)
        step = 0.30 if kind == 'ladder' else 0.24
        n = 20 if name == 'stair-0-1' else (int(rise / step) if generic else 0)
        for i in range(1, n + 1):
            f = i / (n + 1)
            p = b0.lerp(t0, f)
            if kind == 'ladder':
                mb.beam(p - sideways * (width / 2 - 0.032), p + sideways * (width / 2 - 0.032), 0.038, 0.038, up=(0, 0, 1), mat=st_mat)
            else:
                mb.box((0.27, width - 0.052, 0.046), center=(0, 0, 0), m=translate(p) @ Matrix(
                    ((dirh.x, sideways.x, 0, 0), (dirh.y, sideways.y, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1))), mat=st_mat)
        # Wooden handrail + 3 vertical handrail posts along open inner side of drive-floor stairs (IMG_2037!)
        if kind == 'stair' and generic:
            hr_h = 0.78
            hr_sgn = -1
            hr_off = sideways * (hr_sgn * (width * 0.5 + 0.042))
            p_hb = b0.lerp(t0, 0.08) + hr_off
            p_ht = b0.lerp(t0, 0.86) + hr_off
            mb.beam(p_hb + Vector((0, 0, hr_h)), p_ht + Vector((0, 0, hr_h)), 0.046, 0.056, up=(0, 0, 1), mat=st_mat)
            for f_post in (0.10, 0.48, 0.84):
                pp_h = b0.lerp(t0, f_post) + hr_off
                mb.beam(pp_h + Vector((0, 0, 0.088)), pp_h + Vector((0, 0, hr_h - 0.031)), 0.044, 0.044, up=tuple(dirh), mat=st_mat)
        # Dual ground-floor stairs under part:stair-0-1 (docs/decisions.md#the-ground-floor-swap):
        # - obj:stair-0-1-down (N wall beside Red Room NE wall)
        # - obj:stair-0-1-up (steep open timber ladder SE beside open S chalk pair, IMG_2053 t53-54.5)
        if name == 'stair-0-1':
            M.obj(name, None, Matrix.Identity(4), space='world',
                  props=dict(nl='trappen (begane grond)', en='ground-floor stairs (up & down)',
                             what='Two ground-floor flights: the north DOWN stair by the Red Room and the SE UP ladder by the open chalk pair.',
                             dims=f"{za:.2f} -> {zb:.2f} m (2 flights)", confidence='measured'))
            mb_dn = MeshBuilder()                     # mill/drive_down.py, not the generic flight above
            down.stair(mb_dn)
            M.obj('stair-0-1-down', mb_dn, frame(Vector((bottom.x, bottom.y, za)), (0, 0, 1), x_hint=tuple(dirh)),
                  parent='part:stair-0-1', space='world', prefix='obj:')
            # the ground-floor ladder up (IMG_2053, estimated) and the barrier beside the roped ladder (mill/entry.py)
            _add_entry('stair-0-1-up', 'guardrail-stair-0-1-up')
            # Drive-floor SE corner stairwell picket guardrail (triangulated on 4K 2037 bottom-right & df-2052-wrap-s!) -> obj:drive-corner-stair-fence
            # R13: one straight picket run as IMG_2052 shows it (mill/drive_stair.py, blender/measured/drive-floor.json)
            from mill import drive_stair
            drive_stair.add(M, V, 'drive-corner-stair-fence')
            # Drive-floor guard round the down-stair's hatch (mill/drive_down.py)
            mb_gd = MeshBuilder()
            down.guard(mb_gd)
            M.obj('guardrail-stair-0-1-down', mb_gd, frame(Vector((tA.x, tA.y, z1)), (0, 0, 1), x_hint=tuple(dirA)),
                  parent='part:stair-0-1', space='world', prefix='obj:')
            continue
        # Steep tangential Flat-2 visitor stage-door stair flight (4K IMG_2052 t25/t29) -> obj:stair-1-2-stage-door
        # alongside East/SSE 2037 flight -> obj:stair-1-2-east, both children of part:stair-1-2!
        if name == 'stair-1-2':
            M.obj(name, None, Matrix.Identity(4), space='world',
                  props=dict(nl='trap', en='stair 1 2', what='Stairs between drive floor and stage floor',
                             dims=f"{za:.2f} -> {zb:.2f} m", confidence='estimated'))
            # Release 13, measured from the walk IMG_2052 (mill/entry.py; rows E02-E18, X01-X06, H12, S03 of
            # blender/measured/stage-door.json). Flat 2: the landing at the sill, the stair head's posts, planks, rails and
            # beams, the steep flight dropping north to the drive floor and its pole handrail. By flat 6: the lower flight
            # to the landing at that door with its rails, the roped ladder up through floor 2, and the NO EXIT board.
            _add_entry('stair-1-2-stage-door', 'handrail-stage-door', 'landing-stage-door', 'guardrail-stage-door',
                       'beam-stage-door', 'stair-1-2-east', 'handrail-stair-1-2-east', 'landing-flat-6',
                       'ladder-roped-east', 'sign-no-exit-east')
            # Flat-4 (SSW) second stage-door staircase + raised timber landing + 3-rail horizontal safety guardrail
            # R13: measured on IMG_2052 (mill/drive_stair.py, blender/measured/drive-floor.json)
            from mill import drive_stair
            drive_stair.add(M, V, 'stair-1-2-flat-4')
            continue
        M.obj(name, mb, Matrix.Identity(4), space='world',
              props=dict(nl='trap' if kind == 'stair' else 'ladder', en=name.replace('-', ' '),
                         what='Stairs between floors' if kind == 'stair' else 'Ladder between floors',
                         dims=f"{za:.2f} -> {zb:.2f} m", confidence='estimated'))

    # the Red Room (rode kamer): 3 interior timber partition walls enclosing the NORTH ochre pair against the north exterior wall (docs/decisions.md#the-ground-floor-swap):
    # - SSE wall (i==1, facing open S pair): solid horizontal planks west half + single dark-green 4x3 viewing window east half (gf-wall-redroom-south, f000933/f000598!)
    # - ENE wall (i==2, facing shop & DOWN stair): 4x2 viewing window, hall bench beneath it, and amber-oak diamond-window door (IMG_2053 f000103!)
    # - WSW wall (i==0, separating Red Room from kapperij/stamperpotten); NORTH side (i==3) opens directly to part:base Flat 1 exterior windows!
    rr_side = [k for k, v in V['pairs.room'].items() if v == 'red-room'][0]
    S = spindle_pos[rr_side]
    bn = bvec(V['spindles.bearing_deg'][rr_side])
    bp = Vector((0, 0, 1)).cross(bn)
    sx, sy, rr_h = V['red_room.walls']
    # Fitted to b5f8b7a IMG_2053 point cloud:
    # - RR_SOUTH: 1,338 inliers RMS 2.25 cm, stops at cloud SW corner (-0.960, +0.150) [Blender (-0.935,-0.263)]
    # - RR_WEST:  68 inliers RMS 2.82 cm & audit-d 1a2a482 floor line (-1.00,-0.17)..(-1.13,+0.08);
    #             2-segment west wall (-1.45,+3.62)->(-1.45,+1.58)->(-0.960,+0.150) clears bed-n apron by +6.1 cm & all kapperij props!
    # - RR_EAST:  125 inliers RMS 2.02 cm, RR_SE=(+1.745,-0.160)
    e_ene_rr = Vector((math.cos(rot), math.sin(rot), 0.0))
    e_nnw_rr = Vector((-math.sin(rot), math.cos(rot), 0.0))
    def _rr_uv(uu, vv):
        return e_ene_rr * uu + e_nnw_rr * vv
    z_rr0 = z0 + 0.004
    sh_top = z0 + rr_h
    mb = MeshBuilder()
    corners = [_rr_uv(-1.45, +3.62), _rr_uv(-0.990, +0.153), _rr_uv(+1.745, -0.160), _rr_uv(+1.92, +3.55)]
    for i in range(3):  # i=0 WSW, i=1 SSE hall wall, i=2 ENE shop/stair wall (north closes against part:base Flat 1!)
        a, b = corners[i], corners[(i + 1) % 4]
        dvec = (b - a).normalized()
        a_in = a + dvec * (0.005 if i == 1 else 0.055)
        b_in = b - dvec * 0.055
        L_in = (b_in - a_in).length
        if i == 1:  # SSE hall wall (solid planks s=0.0..0.615, single dark-green 4x3 viewing window s=0.615..0.970, z=z0+1.09..1.88!)
            n_sse_in = Vector((-dvec.y, dvec.x, 0.0)).normalized()
            for s0, s1 in ((0.0, 0.615), (0.615, 0.970), (0.970, 1.0)):
                pa, pb = a_in + dvec * L_in * s0, a_in + dvec * L_in * s1
                if s0 == 0.615:  # single dark-green 4x3 viewing window (gf-window-redroom-south-4x3)
                    z_wlo, z_whi = z0 + 1.09, z0 + 1.88
                    mb.beam(pa + Vector((0, 0, (z_rr0 + z_wlo - 0.002) / 2)), pb + Vector((0, 0, (z_rr0 + z_wlo - 0.002) / 2)), 0.09, z_wlo - 0.002 - z_rr0, up=(0, 0, 1), mat='red-room-wall')
                    mb.beam(pa + Vector((0, 0, (z_whi + 0.002 + sh_top) / 2)), pb + Vector((0, 0, (z_whi + 0.002 + sh_top) / 2)), 0.09, sh_top - (z_whi + 0.002), up=(0, 0, 1), mat='red-room-wall')
                    mb.beam(pa + dvec * 0.003 + Vector((0, 0, z_wlo + 0.019)), pb - dvec * 0.003 + Vector((0, 0, z_wlo + 0.019)), 0.122, 0.036, up=(0, 0, 1), mat='red-room-win-green')
                    mb.beam(pa + dvec * 0.003 + Vector((0, 0, z_whi - 0.019)), pb - dvec * 0.003 + Vector((0, 0, z_whi - 0.019)), 0.114, 0.036, up=(0, 0, 1), mat='red-room-win-green')
                    for p_jb in (pa + dvec * 0.024, pb - dvec * 0.024):
                        mb.beam(p_jb + Vector((0, 0, z_wlo + 0.042)), p_jb + Vector((0, 0, z_whi - 0.042)), 0.112, 0.034, up=tuple(dvec), mat='red-room-win-green')
                    for f_mv in (0.25, 0.50, 0.75):  # 4 columns x 3 rows (12 panes)
                        pm_v = pa.lerp(pb, f_mv)
                        mb.beam(pm_v + Vector((0, 0, z_wlo + 0.042)), pm_v + Vector((0, 0, z_whi - 0.042)), 0.030, 0.034, up=tuple(dvec), mat='red-room-win-green')
                    for f_mh in (1.0 / 3.0, 2.0 / 3.0):
                        zh_m = lerp(z_wlo + 0.042, z_whi - 0.042, f_mh)
                        mb.beam(pa + dvec * 0.045 + Vector((0, 0, zh_m)), pb - dvec * 0.045 + Vector((0, 0, zh_m)), 0.024, 0.028, up=(0, 0, 1), mat='red-room-win-green')
                    # Clear historic viewing-window glazing (4 mm thick, +5 mm clear of muntins & frame!)
                    mb.beam(pa + dvec * 0.045 + n_sse_in * 0.022 + Vector((0, 0, 0.5 * (z_wlo + z_whi))),
                            pb - dvec * 0.045 + n_sse_in * 0.022 + Vector((0, 0, 0.5 * (z_wlo + z_whi))),
                            0.004, (z_whi - z_wlo) - 0.084, up=(0, 0, 1), mat='window-glass')
                    continue
                mb.beam(pa + Vector((0, 0, (z_rr0 + sh_top) / 2)), pb + Vector((0, 0, (z_rr0 + sh_top) / 2)), 0.09, sh_top - z_rr0, up=(0, 0, 1), mat='red-room-wall')
        elif i == 2:  # ENE shop/stair wall: 4x2 viewing window + hall bench + amber diamond-window door (IMG_2053 f000103 & f000933!)
            n_ene = Vector((dvec.y, -dvec.x, 0.0)).normalized()
            for s0, s1 in ((0.0, 0.13), (0.13, 0.49), (0.49, 0.59), (0.59, 0.84), (0.84, 1.0)):
                pa, pb = a_in + dvec * L_in * s0, a_in + dvec * L_in * s1
                if s0 == 0.13:  # dark-green 4x2 viewing window (gf-window-redroom-east-4x2, z=z0+1.12..2.02 m) + bench below
                    z_glo, z_ghi = z0 + 1.12, z0 + 2.02
                    mb.beam(pa + Vector((0, 0, (z_rr0 + z_glo - 0.002) / 2)), pb + Vector((0, 0, (z_rr0 + z_glo - 0.002) / 2)), 0.09, z_glo - 0.002 - z_rr0, up=(0, 0, 1), mat='red-room-wall')
                    mb.beam(pa + Vector((0, 0, (z_ghi + 0.002 + sh_top) / 2)), pb + Vector((0, 0, (z_ghi + 0.002 + sh_top) / 2)), 0.09, sh_top - (z_ghi + 0.002), up=(0, 0, 1), mat='red-room-wall')
                    mb.beam(pa + dvec * 0.003 + Vector((0, 0, z_glo + 0.018)), pb - dvec * 0.003 + Vector((0, 0, z_glo + 0.018)), 0.118, 0.034, up=(0, 0, 1), mat='red-room-win-green')
                    mb.beam(pa + dvec * 0.003 + Vector((0, 0, z_ghi - 0.018)), pb - dvec * 0.003 + Vector((0, 0, z_ghi - 0.018)), 0.114, 0.034, up=(0, 0, 1), mat='red-room-win-green')
                    for p_jb in (pa + dvec * 0.022, pb - dvec * 0.022):
                        mb.beam(p_jb + Vector((0, 0, z_glo + 0.040)), p_jb + Vector((0, 0, z_ghi - 0.040)), 0.110, 0.032, up=tuple(dvec), mat='red-room-win-green')
                    for f_mv in (0.25, 0.50, 0.75):  # 4 columns x 2 rows (8 panes)
                        pm_v = pa.lerp(pb, f_mv)
                        mb.beam(pm_v + Vector((0, 0, z_glo + 0.040)), pm_v + Vector((0, 0, z_ghi - 0.040)), 0.028, 0.030, up=tuple(dvec), mat='red-room-win-green')
                    zh_mid = 0.5 * (z_glo + z_ghi)
                    mb.beam(pa + dvec * 0.042 + Vector((0, 0, zh_mid)), pb - dvec * 0.042 + Vector((0, 0, zh_mid)), 0.022, 0.026, up=(0, 0, 1), mat='red-room-win-green')
                    # Clear historic glazing seated on inner rebate (-n_ene * 0.022 -> +5 mm clear of muntins!)
                    mb.beam(pa + dvec * 0.044 - n_ene * 0.022 + Vector((0, 0, 0.5 * (z_glo + z_ghi))),
                            pb - dvec * 0.044 - n_ene * 0.022 + Vector((0, 0, 0.5 * (z_glo + z_ghi))),
                            0.004, (z_ghi - z_glo) - 0.080, up=(0, 0, 1), mat='window-glass')
                    # Wooden hall bench standing cleanly outside the ENE wall beneath 4x2 window (s=0.14..0.46, clear of stair-0-1-down!)
                    p_bc = a_in + dvec * L_in * 0.30 + n_ene * 0.21
                    mb.beam(p_bc - dvec * 0.58 + Vector((0, 0, z0 + 0.44)), p_bc + dvec * 0.58 + Vector((0, 0, z0 + 0.44)), 0.30, 0.040, up=(0, 0, 1), mat='wood-dusted')
                    for sg_bl in (-0.46, 0.46):
                        p_bl = p_bc + dvec * sg_bl
                        # 2 mm under the seat and over the floor: a 5 mm gap sat exactly on joinery's limit and rounding decided it
                        mb.beam(p_bl + Vector((0, 0, z0 + 0.002)), p_bl + Vector((0, 0, z0 + 0.418)), 0.26, 0.048, up=tuple(dvec), mat='wood-dusted')
                    continue
                if s0 == 0.59:  # doorway with closed amber-oak diamond-window door (IMG_2053 f000103!)
                    z_dtop = z0 + 2.04
                    mb.beam(pa + Vector((0, 0, (z_dtop + 0.004 + sh_top) / 2)), pb + Vector((0, 0, (z_dtop + 0.004 + sh_top) / 2)), 0.09, sh_top - (z_dtop + 0.004), up=(0, 0, 1), mat='red-room-wall')
                    # Closed plank door leaf + flush 45-deg diamond window bezel (+3 mm clear of 44 mm leaf, clear of stair-0-1-down!)
                    mb.beam(pa + dvec * 0.010 + Vector((0, 0, z0 + 0.5 * 2.04 + 0.004)), pb - dvec * 0.010 + Vector((0, 0, z0 + 0.5 * 2.04 + 0.004)), 0.044, 2.04 - 0.008, up=(0, 0, 1), mat='wood-dusted')
                    F_rdia = frame(pa.lerp(pb, 0.5) + n_ene * 0.028 + Vector((0, 0, z0 + 1.58)), (0, 0, 1), x_hint=tuple(dvec)) @ Matrix.Rotation(math.radians(45.0), 4, 'Y')
                    mb.box((0.18, 0.006, 0.18), center=(0.0, 0.0, 0.0), m=F_rdia, mat='wood-dark')
                    continue
                mb.beam(pa + Vector((0, 0, (z_rr0 + sh_top) / 2)), pb + Vector((0, 0, (z_rr0 + sh_top) / 2)), 0.09, sh_top - z_rr0, up=(0, 0, 1), mat='red-room-wall')
        else:  # i == 0 WSW wall: 2-segment west wall clearing bed-n apron (+6.1 cm) & hitting exact cloud SW corner (-0.960,+0.150)!
            p_wmid = _rr_uv(-1.45, +1.58)
            dw_n = (p_wmid - a).normalized()
            mb.beam(a + dw_n * 0.055 + Vector((0, 0, (z_rr0 + sh_top) / 2)),
                    p_wmid - dw_n * 0.025 + Vector((0, 0, (z_rr0 + sh_top) / 2)),
                    0.09, sh_top - z_rr0, up=(0, 0, 1), mat='red-room-wall')
            # Angled south segment with rectangular viewing cutout gf-window-redroom-west-small (s=0.57..0.90, z=z0+1.15..1.95 m)
            dw_s = (b - p_wmid).normalized()
            n_wsw_in = Vector((-dw_s.y, dw_s.x, 0.0)).normalized()
            a_ws, b_ws = p_wmid + dw_s * 0.025, b - dw_s * 0.062
            L_ws = (b_ws - a_ws).length
            for s0_w, s1_w in ((0.0, 0.57), (0.57, 0.90), (0.90, 1.0)):
                pa_s, pb_s = a_ws + dw_s * (L_ws * s0_w), a_ws + dw_s * (L_ws * s1_w)
                if s0_w == 0.57:
                    z_rw0, z_rw1 = z0 + 1.15, z0 + 1.95
                    mb.beam(pa_s + Vector((0, 0, (z_rr0 + z_rw0 - 0.004) / 2)), pb_s + Vector((0, 0, (z_rr0 + z_rw0 - 0.004) / 2)), 0.09, z_rw0 - 0.004 - z_rr0, up=(0, 0, 1), mat='red-room-wall')
                    mb.beam(pa_s + Vector((0, 0, (z_rw1 + 0.004 + sh_top) / 2)), pb_s + Vector((0, 0, (z_rw1 + 0.004 + sh_top) / 2)), 0.09, sh_top - (z_rw1 + 0.004), up=(0, 0, 1), mat='red-room-wall')
                    # Slim dark-wood reveal casing & clear glass pane (4 mm thick, strictly clear of jambs/sills!)
                    mb.beam(pa_s + dw_s * 0.003 + Vector((0, 0, z_rw0 + 0.015)), pb_s - dw_s * 0.003 + Vector((0, 0, z_rw0 + 0.015)), 0.098, 0.028, up=(0, 0, 1), mat='wood-dark')
                    mb.beam(pa_s + dw_s * 0.003 + Vector((0, 0, z_rw1 - 0.015)), pb_s - dw_s * 0.003 + Vector((0, 0, z_rw1 - 0.015)), 0.098, 0.028, up=(0, 0, 1), mat='wood-dark')
                    for p_rj in (pa_s + dw_s * 0.018, pb_s - dw_s * 0.018):
                        mb.beam(p_rj + Vector((0, 0, z_rw0 + 0.032)), p_rj + Vector((0, 0, z_rw1 - 0.032)), 0.096, 0.028, up=tuple(dw_s), mat='wood-dark')
                    mb.beam(pa_s + dw_s * 0.036 + n_wsw_in * 0.000 + Vector((0, 0, 0.5 * (z_rw0 + z_rw1))),
                            pb_s - dw_s * 0.036 + n_wsw_in * 0.000 + Vector((0, 0, 0.5 * (z_rw0 + z_rw1))),
                            0.004, (z_rw1 - z_rw0) - 0.068, up=(0, 0, 1), mat='window-glass')
                else:
                    mb.beam(pa_s + Vector((0, 0, (z_rr0 + sh_top) / 2)), pb_s + Vector((0, 0, (z_rr0 + sh_top) / 2)), 0.09, sh_top - z_rr0, up=(0, 0, 1), mat='red-room-wall')
    M.obj('red-room', mb, Matrix.Identity(4), space='world',
          props=dict(dims=f"{sx:.1f} x {sy:.1f} x {rr_h:.1f} m round the {rr_side} pair (4x3 south window, 4x2 east window, bench & diamond door)", confidence='measured'))

    # ------------------------------------------------------------------ ground-floor hero props (Layout B SOUTH open pair, IMG_2036!)
    f1_soff_g = floors['floor-1'] - V['floors.thickness'] - V['floors.beam_section'][1] - 0.006

    # 1. Framed '3000 kg' info plaque mounted flush (+8 mm proud) on the flat SW face of octagon corner post base c6 (+3.124, -2.903),
    # facing the Layout-B IMG_2036 camera at (+3.114, -3.606, 1.771)!
    mb = MeshBuilder()
    base_c_pl = octagon(base_cr, rot)
    c6_xy = Vector((base_c_pl[6][0], base_c_pl[6][1], 0.0))
    ur_c6 = c6_xy.normalized()
    ut_c6 = Vector((-ur_c6.y, ur_c6.x, 0.0))
    n_pl = (-ut_c6).normalized()          # flat SW face of base c6 facing IMG_2036 camera
    r_pl = Vector((-n_pl.y, n_pl.x, 0.0)) # viewer right when looking at plaque
    pw_pl, ph_pl, pth_pl = 0.42, 0.48, 0.018
    pl_c = c6_xy + n_pl * 0.178 - r_pl * 0.11 + Vector((0, 0, z0 + 1.18))  # squarely centered on SW face visible in 2036-f57 right edge!
    p0b = pl_c - r_pl * (pw_pl * 0.5 + 0.022)
    p1b = pl_c + r_pl * (pw_pl * 0.5 + 0.022)
    q0b, q1b = p0b + n_pl * pth_pl, p1b + n_pl * pth_pl
    za_b, zb_b = pl_c.z - ph_pl * 0.5 - 0.022, pl_c.z + ph_pl * 0.5 + 0.022
    mb.hexa([
        (q0b.x, q0b.y, za_b), (q1b.x, q1b.y, za_b), (p1b.x, p1b.y, za_b), (p0b.x, p0b.y, za_b),
        (q0b.x, q0b.y, zb_b), (q1b.x, q1b.y, zb_b), (p1b.x, p1b.y, zb_b), (p0b.x, p0b.y, zb_b),
    ], None, 'wood-dark')
    p0f = pl_c - r_pl * (pw_pl * 0.5) + n_pl * (pth_pl + 0.003)
    p1f = pl_c + r_pl * (pw_pl * 0.5) + n_pl * (pth_pl + 0.003)
    q0f, q1f = p0f + n_pl * 0.008, p1f + n_pl * 0.008
    za_f, zb_f = pl_c.z - ph_pl * 0.5, pl_c.z + ph_pl * 0.5
    SIGNS_ATLAS_UVS = {
        'sign-ground-verfwaren': (0.00415, 0.671143, 0.662354, 0.99585),
        'sign-drive-exit-board': (0.670654, 0.671143, 0.99585, 0.99585),
        'sign-drive-krommenie':  (0.00415, 0.337646, 0.328857, 0.662842),
        'sign-drive-panorama':   (0.337158, 0.337646, 0.662354, 0.662842),
        'info-plaque':           (0.670654, 0.337646, 0.99585, 0.662842),
        'sign-drive-notice':     (0.00415, 0.00415, 0.328857, 0.329346),
        'sign-drive-exit-light': (0.337158, 0.00415, 0.662354, 0.329346),
        'danger-sign':           (0.670654, 0.00415, 0.99585, 0.329346),
    }

    def _uvs_for_rect(rect):
        u0, v0, u1, v1 = rect
        du, dv = (u1 - u0) * 0.03, (v1 - v0) * 0.03
        return [
            [(u0, v0), (u0, v0 + dv), (u1, v0 + dv), (u1, v0)],
            [(u0, v1 - dv), (u1, v1 - dv), (u1, v1), (u0, v1)],
            [(u0, v0), (u1, v0), (u1, v1), (u0, v1)],
            [(u1 - du, v0), (u1, v0), (u1, v1), (u1 - du, v1)],
            [(u1, v0), (u0, v0), (u0, v1), (u1, v1)],
            [(u0, v0), (u0 + du, v0), (u0 + du, v1), (u0, v1)],
        ]

    mb.hexa([
        (q0f.x, q0f.y, za_f), (q1f.x, q1f.y, za_f), (p1f.x, p1f.y, za_f), (p0f.x, p0f.y, za_f),
        (q0f.x, q0f.y, zb_f), (q1f.x, q1f.y, zb_f), (p1f.x, p1f.y, zb_f), (p0f.x, p0f.y, zb_f),
    ], None, 'sign-r10-atlas', uvs=_uvs_for_rect(SIGNS_ATLAS_UVS['info-plaque']), raw_uvs=True)
    M.obj('runner-plaque', mb, frame(pl_c, (0, 0, 1), x_hint=tuple(r_pl)), space='world',
          props=dict(dims='framed 3000 kg info plaque mounted on SW face of base c6 post', confidence='measured'))

    # 2. Ground-floor rope barrier + hanging black 'DANGER' signs ringing NE/E/SE/S/SW/W of open SOUTH chalk bed (IMG_2036 & IMG_2053 f645/f700/f800/f876/f1136/f1150!)
    mb = MeshBuilder()
    stanchions_spec = [
        (Vector((1.92, -0.56, 0.0)), 0.34),   # P0: NE low floor tie beside runner-handcart-1 & bed-s (f800)
        (Vector((2.68, -1.86, 0.0)), 0.94),   # P1: E stair-side post beside stair-0-1-up SW corner (f645, f700, f800)
        (Vector((2.82, -2.86, 0.0)), 0.88),   # P2: SE tucked cleanly inside base c6 under 3000 kg plaque (2036-f57, f645, f800)
        (Vector((-0.34, -3.56, 0.0)), 0.78),  # P3: SW foreground corner (2036-f57, f1136, f1150)
        (Vector((-1.08, -1.66, 0.0)), 0.86),  # P4: W beside east end of runner-rear-fence-1 (f1136, f1150)
    ]
    for st, z_top_s in stanchions_spec:
        mb.box((0.068, 0.068, z_top_s - 0.004), center=(st.x, st.y, z0 + (z_top_s + 0.004) * 0.5), mat='post-timber')
    n_rseg = 9
    # Per-span (start_idx, z_start, end_idx, z_end, sag) relative to floor-0 top z0
    rope_spans = [
        (0, 0.30, 1, 0.55, 0.05),   # NE low foreground rope w/ DANGER sign (f800, f645)
        (1, 0.90, 2, 0.86, 0.03),   # E waist-high rope from stair post to base c6 (f645, f700, f800)
        (2, 0.84, 3, 0.66, 0.22),   # S draped span under 3000 kg plaque to SW post (2036-f57, f800)
        (3, 0.66, 4, 0.80, 0.12),   # SW/W wrap beside kapperij rear fence (f1136, f1150)
    ]
    for ia_s, za_r, ib_s, zb_r, sag_s in rope_spans:
        sa_v, _ = stanchions_spec[ia_s]
        sb_v, _ = stanchions_spec[ib_s]
        d_ab = (sb_v - sa_v).normalized()
        r_st = 0.034 * (abs(d_ab.x) + abs(d_ab.y)) + 0.003
        a_r = sa_v + d_ab * r_st
        b_r = sb_v - d_ab * r_st
        pts_r = []
        for k_r in range(n_rseg + 1):
            fr = k_r / n_rseg
            pr = a_r.lerp(b_r, fr)
            zr = z0 + za_r + (zb_r - za_r) * fr - sag_s * 4.0 * fr * (1.0 - fr)
            pts_r.append(Vector((pr.x, pr.y, zr)))
        for k_r in range(n_rseg):
            p_a, p_b = pts_r[k_r], pts_r[k_r + 1]
            dv = p_b - p_a
            L_seg = dv.length
            if L_seg > 0.01:
                mb.cylinder(0.016, 0.001, L_seg - 0.001, n=8, m=frame(p_a, dv, (0, 0, 1)), mat='barrier-rope')
    # Hanging black 'DANGER' skull signs on the 3 photographed spans: NE (f800), S (2036-f57), and SW (f1136/f1150)
    danger_specs = [
        (0, 0.36, Vector((0.80, 0.60, 0.0))),     # NE span (f800) facing NE walkway
        (2, 0.64, Vector((0.35, -0.94, 0.0))),    # S span (2036-f57) facing SSE visitor floor
        (3, 0.68, Vector((-0.88, -0.47, 0.0))),   # SW span (f1136/f1150) facing SW kapperij walkway
    ]
    dg_w, dg_h, dg_t = 0.28, 0.14, 0.012
    for sp_idx, t_dg, dg_n_raw in danger_specs:
        ia_s, za_r, ib_s, zb_r, sag_s = rope_spans[sp_idx]
        sa_v, _ = stanchions_spec[ia_s]
        sb_v, _ = stanchions_spec[ib_s]
        dg_mid = sa_v.lerp(sb_v, t_dg)
        z_rope_dg = z0 + za_r + (zb_r - za_r) * t_dg - sag_s * 4.0 * t_dg * (1.0 - t_dg)
        # Slope-aware rope clearance (wider on steep NE span 0 -> 0 internal clash & <= 9 mm on all 3 signs!)
        dt_d = 0.085 if sp_idx == 0 else 0.040
        t_lo_d = max(0.0, t_dg - dt_d)
        t_hi_d = min(1.0, t_dg + dt_d)
        z_rope_min = min(z0 + za_r + (zb_r - za_r) * tt - sag_s * 4.0 * tt * (1.0 - tt) for tt in (t_lo_d, t_dg, t_hi_d))
        dg_n = dg_n_raw.normalized()
        dg_r = Vector((-dg_n.y, dg_n.x, 0.0))
        dg_z1 = z_rope_min - 0.020
        dg_z0 = dg_z1 - dg_h
        p0d = dg_mid - dg_r * (dg_w * 0.5) - dg_n * (dg_t * 0.5)
        p1d = dg_mid + dg_r * (dg_w * 0.5) - dg_n * (dg_t * 0.5)
        q0d, q1d = p0d + dg_n * dg_t, p1d + dg_n * dg_t
        mb.hexa([
            (q0d.x, q0d.y, dg_z0), (q1d.x, q1d.y, dg_z0), (p1d.x, p1d.y, dg_z0), (p0d.x, p0d.y, dg_z0),
            (q0d.x, q0d.y, dg_z1), (q1d.x, q1d.y, dg_z1), (p1d.x, p1d.y, dg_z1), (p0d.x, p0d.y, dg_z1),
        ], None, 'sign-r10-atlas', uvs=_uvs_for_rect(SIGNS_ATLAS_UVS['danger-sign']), raw_uvs=True)
    M.obj('runner-barrier', mb, Matrix.Identity(4), space='world',
          props=dict(dims='5 oak stanchions (NE/E/SE/SW/W), draped hemp barrier rope & 3 DANGER signs ringing south open pair', confidence='measured'))

    # 3. Ground-floor hanging brass/glass lantern (its rod reaches the floor-1 plank underside) + 6 warm yellow festoon bulbs.
    # One lantern hangs east of the runners: the walk-2 reading (2.25, 0.15), moved like everything read on walk 2; reliable
    # frames f938/f952/f1546 put it there to 8 cm. The red one by the stampers is obj:lantern-gf-kapperij-red (props.py).
    # Nothing hangs in the north hall: no reliable frame shows a lantern there, and the down-stair runs through that spot.
    f1_plank_bot = floors['floor-1'] - V['floors.thickness'] - 0.006
    mb = MeshBuilder()
    p_lan = W2.point((2.25, 0.15, z0), z0)                    # plan only
    lz_bot = z0 + 2.15                                        # the underside, in model metres (frames: 2.15..2.21 above floor 0)
    tr_l = translate((p_lan.x, p_lan.y, 0.0))
    mb.cylinder(0.008, lz_bot + 0.345, f1_plank_bot, n=8, m=tr_l, mat='lamp-brass')
    mb.cylinder(0.115, lz_bot + 0.265, lz_bot + 0.340, n=8, r1=0.032, m=tr_l, mat='lamp-brass', phase=math.pi / 8)
    mb.box((0.155, 0.155, 0.215), center=(p_lan.x, p_lan.y, lz_bot + 0.154), mat='lamp-glass')
    mb.box((0.175, 0.175, 0.038), center=(p_lan.x, p_lan.y, lz_bot + 0.022), mat='lamp-brass')
    # String of 6 warm yellow festoon bulbs curving cleanly outside Red Room & kapperij (vertical ceiling drops tie cord to floor-1 underside!)
    bulbs = [
        Vector((-2.06, -1.16, z0 + 2.48)),
        Vector((-2.45, -1.18, z0 + 2.64)),
        Vector((-2.85, -1.22, z0 + 2.79)),
        Vector((-3.25, -1.26, z0 + 2.91)),
        Vector((-3.65, -1.28, z0 + 3.01)),
        Vector((-4.00, -1.25, z0 + 3.03)),
    ]
    for kb, bp_v in enumerate(bulbs):
        # Brass bulb socket (z + 0.045..0.098) + slim brass stem (r=0.006, 0.099..0.106 -> 3 mm below sloped cable, 0 clash!) + bulb
        mb.cylinder(0.018, bp_v.z + 0.045, bp_v.z + 0.098, n=8, m=translate((bp_v.x, bp_v.y, 0.0)), mat='lamp-brass')
        mb.cylinder(0.006, bp_v.z + 0.099, bp_v.z + 0.106, n=8, m=translate((bp_v.x, bp_v.y, 0.0)), mat='lamp-brass')
        mb.cylinder(0.038, bp_v.z - 0.042, bp_v.z + 0.042, n=8, r1=0.026, m=translate((bp_v.x, bp_v.y, 0.0)), mat='lamp-glass')
        if kb + 1 < len(bulbs):
            c_a = bp_v + Vector((0, 0, 0.116))
            c_b = bulbs[kb + 1] + Vector((0, 0, 0.116))
            dc = c_b - c_a
            mb.cylinder(0.007, 0.002, dc.length - 0.002, n=6, m=frame(c_a, dc, (0, 0, 1)), mat='iron')
    # Vertical iron drop wire tying east end of festoon cable cleanly up to floor-1 plank underside (<= 3 mm clear!)
    mb.cylinder(0.006, bulbs[0].z + 0.124, f1_plank_bot, n=6, m=translate((bulbs[0].x, bulbs[0].y, 0.0)), mat='iron')
    # The small square lantern fixed to the south corner post: lit in IMG_2053 f804-f930, on the post's east face, glass
    # centre 1.80 m above floor 0 and 0.27 m out from the post's axis (f810+f864+f900, rays within 2 cm).
    sx_p, sy_p = min(octagon(base_cr, rot), key=lambda c_: c_[1])
    rh_p = Vector((sx_p, sy_p, 0.0)).normalized()
    th_p = Vector((-rh_p.y, rh_p.x, 0.0))                     # out of the post's east face
    F_pl = Matrix(((th_p.x, -rh_p.x, 0.0, sx_p), (th_p.y, -rh_p.y, 0.0, sy_p), (0.0, 0.0, 1.0, z0 + 1.80), (0.0, 0.0, 0.0, 1.0)))
    # x: out from the axis (the 0.34 m post's face is at 0.17); y: along the face; z: from the glass centre
    mb.box((0.012, 0.120, 0.300), center=(0.1785, 0.0, 0.005), m=F_pl, mat='iron')        # back plate on the post
    mb.box((0.160, 0.170, 0.220), center=(0.275, 0.0, 0.0), m=F_pl, mat='lamp-glass')
    mb.box((0.180, 0.200, 0.026), center=(0.2765, 0.0, 0.127), m=F_pl, mat='lamp-brass')  # cap
    mb.box((0.100, 0.110, 0.030), center=(0.2765, 0.0, 0.1585), m=F_pl, mat='lamp-brass')
    mb.box((0.180, 0.196, 0.020), center=(0.2765, 0.0, -0.124), m=F_pl, mat='lamp-brass')  # base
    for dx_p in (0.188, 0.362):
        for dy_p in (-0.092, 0.092):
            mb.box((0.012, 0.012, 0.222), center=(dx_p, dy_p, 0.0), m=F_pl, mat='lamp-brass')
    M.obj('runner-lamps', mb, Matrix.Identity(4), space='world',
          props=dict(dims='1 hanging brass/glass lantern + 1 lantern on the south post + 6-bulb yellow festoon string',
                     confidence='measured'))

    # 4. WP-21e Interior Signage & Historical Boards (7 1:1 planar signs -> individual obj:sign-* children under part:mill-signage!)
    M.obj('mill-signage', None, Matrix.Identity(4), space='world',
          props=dict(dims='7 historical & safety signage boards across ground, drive & stage floors', confidence='measured'))

    def _add_sign_board(obj_id, center, face_n, sw, sh_s, s_thk, smat, is_mask_card=False, plain_back=False,
                        corners=None):
        mb_s = MeshBuilder()
        r_s = Vector((-face_n.y, face_n.x, 0.0)).normalized()  # viewer right when facing -face_n
        p0s = center - r_s * (sw * 0.5)
        p1s = center + r_s * (sw * 0.5)
        za_s, zb_s = center.z - sh_s * 0.5, center.z + sh_s * 0.5
        if is_mask_card:
            # Thin double-sided MASK quad (stage-door-danger disc) facing face_n
            mb_s.add(
                [(p0s.x, p0s.y, za_s), (p1s.x, p1s.y, za_s), (p1s.x, p1s.y, zb_s), (p0s.x, p0s.y, zb_s)],
                [(0, 1, 2, 3)], None, smat,
                uvs=[[(0, 0), (1, 0), (1, 1), (0, 1)]], raw_uvs=True,
            )
        else:
            q0s, q1s = p0s + face_n * s_thk, p1s + face_n * s_thk
            if smat in SIGNS_ATLAS_UVS:
                use_mat, use_uvs = 'sign-r10-atlas', _uvs_for_rect(SIGNS_ATLAS_UVS[smat])
                if plain_back:
                    # Freestanding sign: map back face (face 4) to solid dark charcoal patch in signs-atlas (no mirrored text!)
                    use_uvs[4] = [(0.680, 0.280), (0.720, 0.280), (0.720, 0.320), (0.680, 0.320)]
            else:
                use_mat, use_uvs = smat, _uvs_for_rect((0.0, 0.0, 1.0, 1.0))
            mb_s.hexa(corners or [
                (q0s.x, q0s.y, za_s), (q1s.x, q1s.y, za_s), (p1s.x, p1s.y, za_s), (p0s.x, p0s.y, za_s),
                (q0s.x, q0s.y, zb_s), (q1s.x, q1s.y, zb_s), (p1s.x, p1s.y, zb_s), (p0s.x, p0s.y, zb_s),
            ], None, use_mat, uvs=use_uvs, raw_uvs=True)
        F_sign = frame(center, (0.0, 0.0, 1.0), x_hint=tuple(r_s))
        M.obj(obj_id, mb_s, F_sign, parent='part:mill-signage', space='world', prefix='obj:')

    base_corners_sign = octagon(base_cr, rot)

    def _base_flat_frame(flat_idx):
        (x0f, y0f), (x1f, y1f) = base_corners_sign[flat_idx], base_corners_sign[(flat_idx + 1) % 8]
        cf = Vector(((x0f + x1f) * 0.5, (y0f + y1f) * 0.5, 0.0))
        nf = cf.normalized()       # outward normal
        tf = Vector((x1f - x0f, y1f - y0f, 0.0)).normalized()
        return cf, -nf, tf         # center, inward face normal, tangent

    # Drive floor (floor-1) wall signs.  The measured ones lean with the wall at their measured spot and depth
    # (drive-wall.json); the unmeasured notice moves straight out with the board face.
    def _wall_sign(obj_id, name, smat):
        flat, s0, s1, za, zb, back, front = DW.face_rect(sh, name)
        _add_sign_board(obj_id, Vector(sh.point(flat, (s0 + s1) / 2, (za + zb) / 2, -back)), -Vector(sh.normal(flat)),
                        s1 - s0, zb - za, front - back, smat, corners=DW.board_corners(sh, flat, s0, s1, za, zb, back, front))

    # EXIT / CAUTION WALK DOWN STAIRS BACKWARDS stands on the floor at the NW end of the down-stair hatch, running down
    # to the boards (IMG_2052 f1413 / f1426)
    a_ex, b_ex, h_ex, t_ex = DW.exit_board(sh)
    a_ex, b_ex = Vector(a_ex), Vector(b_ex)
    r_ex = Vector((b_ex.x - a_ex.x, b_ex.y - a_ex.y, 0.0))
    n_ex = Vector((r_ex.y, -r_ex.x, 0.0)).normalized()      # towards its reader
    exit_c = (a_ex + b_ex) / 2 - n_ex * t_ex - Vector((0.0, 0.0, h_ex / 2))
    _add_sign_board('sign-drive-exit-board', exit_c, n_ex, r_ex.length, h_ex, t_ex, 'sign-drive-exit-board',
                    plain_back=True)
    _wall_sign('sign-drive-krommenie', 'sign-drive-krommenie', 'sign-drive-krommenie')
    _wall_sign('sign-drive-exit-light-n', 'sign-drive-exit-light-n', 'sign-drive-exit-light')
    _wall_sign('sign-drive-panorama', 'sign-drive-panorama', 'sign-drive-panorama')
    # the sheet by the south-east corner, an A4 a ladder step crosses (mill/drive_floor.py, blender/measured/drive-floor.json)
    from mill import drive_floor
    nc, nin, nw, nh = drive_floor.notice_pose(V)
    _add_sign_board('sign-drive-notice', nc, nin, nw, nh, 0.004, 'sign-drive-notice')
    _wall_sign('sign-drive-exit-light', 'sign-drive-exit-light', 'sign-drive-exit-light')

    # Drive floor: red break-glass fire-alarm call point over a red-capped CEE socket on the SSE wall (flat 5), fed by a
    # white cable from high up in the corner, down the SE post's south face, past the rail and into the call point
    # (route from IMG_2037 f250/f300; the boxes' places on the leaning boards from the walk, mill/entry.py's spec)
    def _on_flat5(at, half_h):
        """A plumb box's frame on flat 5: +Y into the room, 1 mm off the boards at its top."""
        p = Vector(sh.point(5, at['s'], at['z'] + half_h, -0.001))
        return frame(Vector((p.x, p.y, at['z'])), (0, 0, 1), x_hint=sh.tangent(5))

    F_fa, F_so = _on_flat5(_ent_g['fire']['call'], 0.05), _on_flat5(_ent_g['fire']['socket'], 0.07)
    mb_fa = MeshBuilder()
    mb_fa.box((0.100, 0.046, 0.100), center=(0.0, +0.023, 0.0), m=F_fa, mat='paint-red')
    mb_fa.box((0.056, 0.008, 0.056), center=(0.0, +0.052, 0.0), m=F_fa, mat='paint-light')
    mb_fa.box((0.100, 0.052, 0.140), center=(0.0, +0.026, 0.0), m=F_so, mat='paint-light')
    mb_fa.box((0.068, 0.036, 0.068), center=(0.0, +0.074, -0.035), m=F_so, mat='paint-red')

    _rail5 = DW.DATA['timber']['5']['rail']

    def _on_post(z):                        # on the SE post's south face, just proud of flat 5's rail
        v = -(sh.post_w / 2 + 0.011)
        off = _rail5['room_d'][1] + 0.013
        return Vector(sh.radial(6, (sh.r_in(z) - off + math.sin(math.pi / 8) * v) / C8, v, z))

    end = F_fa @ Vector((0.052, 0.023, 0.0))                             # at the call point's post-side face
    bend0, ctrl = _on_post(_rail5['z'][0] - 0.044), F_fa @ Vector((0.122, 0.023, 0.0))
    path = [_on_post(7.9)] + [bend0.lerp(ctrl, k / 8).lerp(ctrl.lerp(end, k / 8), k / 8) for k in range(9)]
    ENT.tube(mb_fa, path, 0.01, 'paint-light', segs=6)
    M.obj('drive-fire-alarm-cee', mb_fa, F_fa, parent='part:mill-signage', space='world', prefix='obj:')
    # Ground floor: vintage 'ALLE Verfwaren in deze FABRIEK' board above 4x3 viewing window
    rr_a, rr_b = corners[1], corners[2]
    rr_mid = rr_a.lerp(rr_b, 0.795)
    rr_d = (rr_b - rr_a).normalized()
    rr_out = Vector((rr_d.y, -rr_d.x, 0.0)).normalized()
    _add_sign_board('sign-ground-verfwaren', rr_mid + rr_out * 0.050 + Vector((0, 0, z0 + 2.38)), rr_out, 0.98, 0.58, 0.014, 'sign-ground-verfwaren')
    # Ground floor: illuminated green EXIT sign high on the South partition wall directly above the PRIVE door
    e_ene_s = Vector((math.cos(rot), math.sin(rot), 0.0))
    e_nnw_s = Vector((-math.sin(rot), math.cos(rot), 0.0))
    # read on walk 2 like the wall it hangs on (section 5 below), so it moves with it
    _add_sign_board('sign-gf-south-exit-light', W2.point(e_ene_s * (-0.07) + e_nnw_s * (-5.475 + 0.006) + Vector((0, 0, z0 + 2.10)), z0),
                    W2.direction(e_nnw_s), 0.35 * W2.K, 0.16 * W2.K, 0.036 * W2.K, 'sign-drive-exit-light')
    # Ground floor: white notice plaque on WSW base corner post c4 (+ut face)
    c4_sign = Vector((base_corners_sign[4][0], base_corners_sign[4][1], 0.0))
    ur_c4 = c4_sign.normalized()
    ut_c4 = Vector((-ur_c4.y, ur_c4.x, 0.0))
    _add_sign_board('runner-wall-notice-left', c4_sign + ut_c4 * 0.178 + Vector((0, 0, z0 + 1.30)), ut_c4, 0.30, 0.36, 0.010, 'info-plaque')
    # Stage doorway: round red DANGER walk-down-backwards MASK disc on LEFT stepped pine stair hood (eye height z_stage+1.15=8.25 m, IMG_2052 f642!)
    # Release 13: on the stepped boarding's west face at the measured centre (inventory E10; mill/entry.py places it)
    _sg = ENT_INFO['sign']
    _add_sign_board('sign-stage-door-danger', _sg['center'], _sg['face_n'], _sg['size'][0], _sg['size'][1], _sg['thk'],
                    'sign-stage-door-danger', is_mask_card=True)

    # 5. WP-25 footage-derived interior props (drive-floor spindle wrap, fence & casks; kapperij scale-model windmill,
    #    hoist ropes, barrels & coils; ground-floor rear fence & bench — blender/props/props.py!)
    from props.props import build_props  # noqa: E402
    prop_mats = {
        'weathered-oak/chalk-dusted': M.mats['wood-dusted'],
        'wrought-iron/default': M.mats['iron'],
        'rope/indoor': M.mats['rope'],
        'ext-mill-paint/zaans-green': M.mats['paint'],
        'ext-mill-paint/rail-white': M.mats['paint-light'],
        'sail-lattice-wood/default': M.mats['sail-lattice'],
        'mill-props/apron-yellow': M.mats['prop-apron-yellow'],
        'mill-props/apron-grey': M.mats['prop-apron-grey'],
        'mill-props/red-enamel': M.mats['prop-red-enamel'],
        'mill-props/hood-grey': M.mats['prop-hood-grey'],
        'mill-props/hood-yellow': M.mats['prop-hood-yellow'],
    }
    built_props = build_props(V, parent=None, materials=prop_mats, resolution=M.tex_res if hasattr(M, 'tex_res') else '1k')
    seen_prop_names = set()
    for po in built_props.values():
        for node in (po, *po.children_recursive):
            if node.name in seen_prop_names:
                continue
            seen_prop_names.add(node.name)
            M.order.append(node.name)
            M.objs[node.name] = node
            if node.data is not None:
                M.tris += sum(len(p.vertices) - 2 for p in node.data.polygons)

    # ------------------------------------------------------------------ shed roof helper (needed for stage post heights!)
    brg = math.radians(V['shed.long_axis_bearing_deg'])
    ax = Vector((math.sin(brg), math.cos(brg), 0))   # along the long axis, SSE
    nn = Vector((-ax.y, ax.x, 0))                     # perpendicular
    if nn.x < 0:
        nn = -nn                                      # + = ENE
    ridge, ro = V['shed.ridge_z'], V['shed.ridge_offset']
    o_w = min(Vector((x, y, 0)).dot(nn) for x, y in fp)
    o_e = max(Vector((x, y, 0)).dot(nn) for x, y in fp)
    o_knee = V.get('shed.east_knee_offset', 5.90)
    z_knee = V.get('shed.east_knee_z', 3.80)
    tan_w = (ridge - V['shed.eaves_wsw_z']) / (ro - o_w)
    tan_e1 = (ridge - z_knee) / (o_knee - ro)
    tan_e2 = (z_knee - V['shed.eaves_ene_z']) / (o_e - o_knee)
    s_main, z_low = V['shed.main_roof_start'], V['shed.under_stage_roof_z']

    def roof_z(p):
        o = p.dot(nn)
        s = p.dot(ax)
        if o < ro:
            zz = ridge - (ro - o) * tan_w
        elif o <= o_knee:
            zz = ridge - (o - ro) * tan_e1
        else:
            zz = z_knee - (o - o_knee) * tan_e2
        return zz if s >= s_main - 1e-4 else min(zz, z_low)

    # ------------------------------------------------------------------ stage
    out_cr = V['stage.outer_corner_r']
    rail = V['stage.rail_height']
    post = V['stage.post_section']
    mb = MeshBuilder()
    # Individual spaced tangential stage deck planks (4K IMG_2042 Panels 1 & 3!):
    # 10 individual planks per octagon bay with real 1.6 cm open shadow gaps (dark underside joists peeking through!),
    # 45-deg mitered at all 8 corners (inset 3 mm at hip seam -> 0 bay x bay clash), plus dark weathered outer toe-curb.
    # Preserves EXACT per-bay tangential metre-space UVs (U = plank length, V = radial across planks) for wp24c_uv + TEXCOORD_2!
    r_pl_grid = 4.268              # where the plank rows are counted from (and their UVs); the wall now stands beyond it
    r_pl_in = wcr_deck + 0.008     # the innermost plank is cut back to the boards
    r_pl_out = out_cr - 0.052
    n_planks = 10
    gap_rad = 0.016  # 1.6 cm real open shadow gap between planks (converted to corner-radius step via 1/cos(pi/8))
    gap_cr = gap_rad / math.cos(math.pi / 8)
    step_cr = (r_pl_out - r_pl_grid) / n_planks
    ic, oc = octagon(r_pl_grid, rot), octagon(out_cr, rot)
    for i in range(8):
        j = (i + 1) % 8
        pi0_b, po0_b = Vector((ic[i][0], ic[i][1], 0.0)), Vector((oc[i][0], oc[i][1], 0.0))
        po1_b, pi1_b = Vector((oc[j][0], oc[j][1], 0.0)), Vector((ic[j][0], ic[j][1], 0.0))
        t_dir = (po1_b - po0_b).normalized()  # tangential along octagon railing edge
        r_dir = ((po0_b + po1_b) * 0.5 - (pi0_b + pi1_b) * 0.5).normalized()  # radial outward
        o_seg = (pi0_b + pi1_b) * 0.5
        for kp in range(n_planks):
            ra_p = max(r_pl_in, r_pl_grid + kp * step_cr + (0.0 if kp == 0 else gap_cr * 0.5))
            rb_p = r_pl_grid + (kp + 1) * step_cr - (0.0 if kp == n_planks - 1 else gap_cr * 0.5)
            if rb_p - ra_p < 0.04:
                continue                                    # wholly inside the wall
            ca_p, cb_p = octagon(ra_p, rot), octagon(rb_p, rot)
            # Inset 3 mm along t_dir at both 45-deg hip ends so neighboring bays never touch/clash along hip seams!
            v0 = Vector((ca_p[i][0], ca_p[i][1], 0.0)) + t_dir * 0.004
            v1 = Vector((cb_p[i][0], cb_p[i][1], 0.0)) + t_dir * 0.004
            v2 = Vector((cb_p[j][0], cb_p[j][1], 0.0)) - t_dir * 0.004
            v3 = Vector((ca_p[j][0], ca_p[j][1], 0.0)) - t_dir * 0.004
            pts_p = [(v0.x, v0.y), (v1.x, v1.y), (v2.x, v2.y), (v3.x, v3.y)]
            uv_xy = [((Vector((x, y, 0.0)) - o_seg).dot(t_dir), (Vector((x, y, 0.0)) - o_seg).dot(r_dir)) for x, y in pts_p]
            corners_h = [(x, y, z_stage - dthk) for x, y in pts_p] + [(x, y, z_stage) for x, y in pts_p]
            uvs_h = [
                [uv_xy[k] for k in (0, 3, 2, 1)],
                [uv_xy[k - 4] for k in (4, 5, 6, 7)],
                [(uv_xy[0][1], z_stage - dthk), (uv_xy[1][1], z_stage - dthk), (uv_xy[1][1], z_stage), (uv_xy[0][1], z_stage)],
                [(uv_xy[1][0], z_stage - dthk), (uv_xy[2][0], z_stage - dthk), (uv_xy[2][0], z_stage), (uv_xy[1][0], z_stage)],
                [(uv_xy[2][1], z_stage - dthk), (uv_xy[3][1], z_stage - dthk), (uv_xy[3][1], z_stage), (uv_xy[2][1], z_stage)],
                [(uv_xy[3][0], z_stage - dthk), (uv_xy[0][0], z_stage - dthk), (uv_xy[0][0], z_stage), (uv_xy[3][0], z_stage)],
            ]
            mb.hexa(corners_h, None, 'stage-deck', uvs=uvs_h)
        # Dark weathered outer perimeter toe-curb / fascia board along outer edge of deck (4K IMG_2042 Panel 3!)
        p_cb0 = po0_b * ((out_cr - 0.022) / out_cr) + t_dir * 0.011
        p_cb1 = po1_b * ((out_cr - 0.022) / out_cr) - t_dir * 0.011
        mb.beam(p_cb0 + Vector((0, 0, z_stage - dthk * 0.40)), p_cb1 + Vector((0, 0, z_stage - dthk * 0.40)),
                0.042, dthk + 0.022, up=(0, 0, 1), mat='shed')
    # Stage railings -> 8 individual bay children obj:railing-stage-c{i}-c{j} under part:stage (docs/contract.md Placed objects!)
    # Release-11 Dutch outward-canted stage railing (measured on 2042-f93, 2051-f195, st-2040-deck-e):
    # foot at out_cr - 0.145, top splayed outward by stage.rail_cant_out (~0.27 m flat-normal -> ~21.6 deg cant) at rail_height (~0.75 m)!
    z_post_lo = z_stage + 0.024
    z_post_hi = z_stage + rail - 0.068
    cant_flat = V.get('stage.rail_cant_out', 0.27)
    cant_cr = cant_flat / math.cos(math.pi / 8)
    r_rail_bot = out_cr - 0.145
    r_rail_top = r_rail_bot + cant_cr
    stage_objs = []
    for i in range(8):
        j = (i + 1) % 8
        p0, p1 = Vector((oc[i][0], oc[i][1], 0)), Vector((oc[j][0], oc[j][1], 0))
        edge_dir = (p1 - p0).normalized()
        out_n = ((p0 + p1) * 0.5).normalized()
        mb_r = MeshBuilder()
        q0_bot, q1_bot = p0 * (r_rail_bot / out_cr), p1 * (r_rail_bot / out_cr)
        q0_top, q1_top = p0 * (r_rail_top / out_cr), p1 * (r_rail_top / out_cr)
        # 4 outward-leaning Zaans-green posts per side (corner + 3 intermediate posts; R13 bay-measured stations keeping
        # improved c3-c4/c4-c5/c6-c7/2058-c0-c1 while fixing c5-c6, c0-c1, c7-c0 + restoring real cantilevered joist knee-brace foot!)
        bay_fracs = {
            0: (0.0, 0.30, 0.50, 0.70),  # c0-c1: keeps 2058 at 12.4 cm, improves 2042-f93 by -20.5 cm with joist knee-brace
            5: (0.0, 0.33, 0.52, 0.72),  # c5-c6: matches 2051-f195 real post at f=0.346 (39.2 -> 19.9 cm)
            7: (0.0, 0.30, 0.50, 0.70),  # c7-c0: improves st-2040-deck-e & st-2046-thatch left post, keeps 2058 at 18.2 cm
        }.get(i, (0.0, 0.28, 0.50, 0.72))
        for frac_p in bay_fracs:
            pb = q0_bot.lerp(q1_bot, frac_p)
            pt = q0_top.lerp(q1_top, frac_p)
            mb_r.beam(pb + Vector((0, 0, z_post_lo)), pt + Vector((0, 0, z_post_hi)),
                      0.072, 0.072, up=tuple(out_n), mat='paint')
            if frac_p > 0.01:
                p_kn0 = pb + out_n * 0.240 + Vector((0, 0, z_stage - 0.045))
                p_kn1 = pb.lerp(pt, 0.46) + out_n * 0.068 + Vector((0, 0, lerp(z_post_lo, z_post_hi, 0.46)))
                mb_r.beam(p_kn0, p_kn1, 0.048, 0.048, up=tuple(edge_dir), mat='paint')
        # Broad white top handrail running cleanly atop splayed posts (mitered <= 4.7 mm at octagon corners!)
        mb_r.beam(q0_top + edge_dir * 0.022 + Vector((0, 0, z_stage + rail - 0.024)),
                  q1_top - edge_dir * 0.022 + Vector((0, 0, z_stage + rail - 0.024)),
                  0.094, 0.046, up=(0, 0, 1), mat='paint-light')
        # Two continuous light-green mid-rails mounted flush on INNER FACE of splayed posts (-out_n * 0.076 -> 2.2 mm clear, 3.7 mm corner miter!)
        for f_h in (0.33, 0.64):
            zz_r = z_stage + rail * f_h
            t_splay = (zz_r - z_post_lo) / max(1e-4, z_post_hi - z_post_lo)
            r0_h = q0_bot.lerp(q0_top, t_splay) - out_n * 0.076 + edge_dir * 0.041
            r1_h = q1_bot.lerp(q1_top, t_splay) - out_n * 0.076 - edge_dir * 0.041
            mb_r.beam(r0_h + Vector((0, 0, zz_r)), r1_h + Vector((0, 0, zz_r)),
                      0.036, 0.074, up=(0, 0, 1), mat='paint-weeg')
        p_mid_r = (q0_bot + q1_bot) * 0.5 + Vector((0.0, 0.0, z_stage))
        stage_objs.append((f'railing-stage-c{i}-c{j}', mb_r, frame(p_mid_r, (0, 0, 1), x_hint=tuple(edge_dir))))
    # Recessed green support ring beam (stellingbalk), 48 dark tarred radial underside joists (stellingbalken) with
    # cantilevered outer joist tails + 24 red beam-end caps, and 24-station stage support posts/struts (4K IMG_2058 & 2065):
    r_sup = out_cr - 0.78
    z_ring = z_stage - dthk - 0.215  # 6.785 m (top at 6.865 m -> 13.5 cm open joist zone below deck underside 7.000 m!)
    z_joist = z_stage - dthk - 0.068  # 6.932 m (h=0.118 -> 6.873..6.991 m: 8 mm above ring beam, 9 mm below deck!)
    sc_ring = octagon(r_sup, rot)
    p_nw_st = Vector((*fp[8], 0.0))
    p_ne_st = Vector((*fp[0], 0.0))
    n_tan_st = (p_ne_st - p_nw_st).normalized()
    n_out_st = Vector((-n_tan_st.y, n_tan_st.x, 0.0)).normalized()
    if n_out_st.dot(-ax) < 0:
        n_out_st = -n_out_st
    dfp_st = V['drying_shed.footprint']
    for i in range(8):
        j = (i + 1) % 8
        ra0, ra1 = Vector((sc_ring[i][0], sc_ring[i][1], 0.0)), Vector((sc_ring[j][0], sc_ring[j][1], 0.0))
        oa0, oa1 = Vector((oc[i][0], oc[i][1], 0.0)), Vector((oc[j][0], oc[j][1], 0.0))
        out_f = ((oa0 + oa1) * 0.5).normalized()
        # Horizontal green ring beam (stellingbalk) supporting the radial joists from underneath
        for bi_r in range(3):
            ta_r = (bi_r / 3.0) + (0.025 if bi_r == 0 else 0.002)
            tb_r = ((bi_r + 1) / 3.0) - (0.025 if bi_r == 2 else 0.002)
            pa_r, pb_r = ra0.lerp(ra1, ta_r), ra0.lerp(ra1, tb_r)
            max_rz_bay = max(
                (roof_z(pa_r.lerp(pb_r, tf) + Vector((dx, dy, 0))) if point_in_polygon(pa_r.lerp(pb_r, tf), fp) else -1.0)
                for tf in (0.0, 0.25, 0.5, 0.75, 1.0) for dx in (-0.10, 0.10) for dy in (-0.10, 0.10)
            )
            if max_rz_bay + 0.115 < z_ring - 0.085:
                mb.beam(pa_r + Vector((0, 0, z_ring)), pb_r + Vector((0, 0, z_ring)),
                        0.15, 0.16, up=(0, 0, 1), mat='paint')
        # 6 dark tarred radial underside joists (stellingbalken, mat='shed') per octagon side (= 48 joists round the stage!),
        # cantilevering past the green ring beam and outer deck edge, with red painted end-caps on the 24 main beam ends!
        for k_j in range(6):
            frac_j = k_j / 6.0
            is_main_j = (k_j in (0, 2, 4))
            p_edge = oa0.lerp(oa1, frac_j)
            j_dir = p_edge.normalized() if k_j == 0 else out_f
            # Outer cantilevered joist tail: main joists project +0.13 m past outer deck edge, intermediates +0.04 m
            p_out = p_edge + j_dir * (0.13 if is_main_j else 0.04)
            # Step inward from outer tip toward octagon base wall, stopping cleanly before any base corner/wall or high shed ridge
            r_in_min = corner_r(sh.r_out(z_joist)) + 0.12
            p_in = None
            for step_m in range(1, 22):
                cand = p_out - j_dir * (step_m * 0.18)
                if cand.length < r_in_min:
                    break
                # Keep >= 40 mm clear above shed roof pantiles (+0.085) AND roof overhang (+0.24 m beyond fp) across joist width!
                if any(point_in_polygon(cand + Vector((ox, oy, 0)), fp) for ox in (-0.24, 0.0, 0.24) for oy in (-0.24, 0.0, 0.24)):
                    rz_c = max(roof_z(cand + Vector((dx, dy, 0))) for dx in (-0.07, 0.07) for dy in (-0.07, 0.07))
                    if rz_c + 0.125 >= z_joist - 0.062:
                        break
                p_in = cand
            if p_in is not None and (p_out - p_in).length > 0.35:
                mb.beam(p_in + Vector((0, 0, z_joist)), p_out + Vector((0, 0, z_joist)),
                        0.092, 0.116, up=(0, 0, 1), mat='shed')
                if is_main_j:
                    # Crisp Zaans-red painted outer beam-end cap (4K IMG_2058.jpeg, 4 mm clear past dark joist tip!)
                    p_cap0 = p_out + j_dir * 0.004
                    p_cap1 = p_out + j_dir * 0.022
                    mb.beam(p_cap0 + Vector((0, 0, z_joist)), p_cap1 + Vector((0, 0, z_joist)),
                            0.090, 0.112, up=(0, 0, 1), mat='paint-red')
        # 3 support stations per octagon flat (corner t=0, intermediate t=1/3 & t=2/3 -> 24 stations round the stage!)
        for frac in (0.0, 1.0 / 3.0, 2.0 / 3.0):
            ps = ra0.lerp(ra1, frac)
            in_shed = point_in_polygon(ps, fp) or any(
                point_in_polygon(ps + Vector((dx, dy, 0)), fp) for dx in (-0.15, 0.15) for dy in (-0.15, 0.15)
            )
            in_dry = point_in_polygon(ps, dfp_st)
            s_ps, o_ps = ps.dot(ax), ps.dot(nn)
            z_post_top = z_ring - 0.088
            if in_shed:
                # Account for upslope pantile height across post footprint (+-0.095 m) -> zero sloped-roof corner clip!
                z_roof_ps = max(roof_z(ps + Vector((dx, dy, 0))) for dx in (-0.095, 0.095) for dy in (-0.095, 0.095))
                z_post_bot = z_roof_ps + 0.145
                if z_post_top > z_post_bot + 0.18:
                    mb.beam(ps + Vector((0, 0, z_post_bot)), ps + Vector((0, 0, z_post_top)),
                            0.14, 0.14, up=tuple(ps.normalized()), mat='paint')
                    # Slim iron roof-footing pin resting 6 mm clear above upslope red pantiles (Molen De Kat (3).jpg!)
                    z_pin_bot = max(roof_z(ps + Vector((dx, dy, 0))) for dx in (-0.03, 0.03) for dy in (-0.03, 0.03)) + 0.090
                    if z_post_bot - 0.004 > z_pin_bot + 0.010:
                        mb.cylinder(0.022, z_pin_bot, z_post_bot - 0.004, n=8,
                                    m=translate((ps.x, ps.y, 0.0)), mat='iron')
            elif s_ps < -3.85 and -4.80 < o_ps < 5.50:
                # Battered radial green strut from recessed ring beam down to north gable foundation (seated 6 mm above ground -0.050!)
                t_ng = (ps - p_nw_st).dot(n_tan_st) / max((p_ne_st - p_nw_st).length, 1e-4)
                p_wall = p_nw_st.lerp(p_ne_st, max(0.02, min(0.98, t_ng))) + n_out_st * 0.30
                p_foot = p_wall - n_tan_st * (o_ps * 0.10)
                mb.beam(p_foot + Vector((0, 0, -0.044)), ps + Vector((0, 0, z_post_top)),
                        0.14, 0.14, up=tuple(n_out_st), mat='paint')
            else:
                # West & NW water-side vertical green posts descending cleanly to ground/wharf (-0.044 = 6 mm above -0.050 ground!)
                z_post_bot = (V['drying_shed.ridge_z'] + 0.16) if in_dry else -0.044
                if z_post_top > z_post_bot + 0.15:
                    mb.beam(ps + Vector((0, 0, z_post_bot)), ps + Vector((0, 0, z_post_top)),
                            0.14, 0.14, up=tuple(ps.normalized()), mat='paint')
        # Flat 3 (WSW, water-side tall stage posts): horizontal light-green tie-beam + white 'DE KAT' sign board (4K ext-2068!)
        if i == 3:
            t_r3 = (ra1 - ra0).normalized()
            # Tie-beam seated on Flat-3 posts via timber spacer blocks at intermediate stations (3 mm clear of corner posts, 0 clash!)
            mb.beam(ra0 + out_f * 0.123 + Vector((0, 0, 3.67)),
                    ra1 + out_f * 0.123 + Vector((0, 0, 3.67)),
                    0.056, 0.28, up=(0, 0, 1), mat='paint-weeg')
            for fr_sp in (1.0 / 3.0, 2.0 / 3.0):
                p_sp3 = ra0.lerp(ra1, fr_sp) + out_f * 0.088 + Vector((0, 0, 3.67))
                mb.beam(p_sp3 - t_r3 * 0.068, p_sp3 + t_r3 * 0.068, 0.012, 0.26, up=(0, 0, 1), mat='paint-weeg')
            # Crisp white 'DE KAT' board mounted +5 mm proud of tie-beam outer face (frac 0.28..0.57, z 3.52..3.82 m) -> obj:sign-stage-dekat
            mb_dk = MeshBuilder()
            p0_dk = ra0.lerp(ra1, 0.28) + out_f * 0.156
            p1_dk = ra0.lerp(ra1, 0.57) + out_f * 0.156
            q0_dk, q1_dk = p0_dk + out_f * 0.028, p1_dk + out_f * 0.028
            d_za_dk, d_zb_dk = 3.52, 3.82
            c_dk = [
                (q0_dk.x, q0_dk.y, d_za_dk), (q1_dk.x, q1_dk.y, d_za_dk), (p1_dk.x, p1_dk.y, d_za_dk), (p0_dk.x, p0_dk.y, d_za_dk),
                (q0_dk.x, q0_dk.y, d_zb_dk), (q1_dk.x, q1_dk.y, d_zb_dk), (p1_dk.x, p1_dk.y, d_zb_dk), (p0_dk.x, p0_dk.y, d_zb_dk),
            ]
            uvs_dk = [
                [(0, 0), (0, 0.03), (1, 0.03), (1, 0)],
                [(0, 0.97), (1, 0.97), (1, 1), (0, 1)],
                [(0, 0), (1, 0), (1, 1), (0, 1)],
                [(0.97, 0), (1, 0), (1, 1), (0.97, 1)],
                [(1, 0), (0, 0), (0, 1), (1, 1)],
                [(0, 0), (0.03, 0), (0.03, 1), (0, 1)],
            ]
            mb_dk.hexa(c_dk, None, 'dekat-sign', uvs=uvs_dk, raw_uvs=True)
            p_org_dk = 0.5 * (p0_dk + p1_dk) + Vector((0, 0, 0.5 * (d_za_dk + d_zb_dk)))
            stage_objs.append(('sign-stage-dekat', mb_dk, frame(p_org_dk, (0, 0, 1), x_hint=tuple(t_r3))))
    # Iron winding hooks seated 3 mm ABOVE stage deck (zero stage x stage iron/wood overlap)
    n_hooks = V['stage.hook_count']
    hook_r = (flat_r(4.26) + flat_r(out_cr)) * 0.52           # the hooks stay put; the wall moved out past them
    for k in range(n_hooks):
        a = rot + math.pi / 8 + TAU * k / n_hooks
        hx, hy = hook_r * math.cos(a), hook_r * math.sin(a)
        mb.box((0.18, 0.11, 0.025), center=(0.0, 0.0, z_stage + 0.016), m=translate((hx, hy, 0.0)) @ rot_z(a), mat='iron')
        mb.tube(0.035, 0.055, z_stage + 0.030, z_stage + 0.058, n=12, m=translate((hx, hy, 0)), mat='iron')
    M.obj('stage', mb, Matrix.Identity(4), space='world',
          props=dict(dims=f"deck at {z_stage:.2f} m, corners {out_cr:.2f} m from the axis, {n_hooks} deck hooks",
                     confidence=M.conf('octagon.stage_z', 'stage.outer_corner_r')))
    for cid, cmb, cF in stage_objs:
        M.obj(cid, cmb, cF, parent='part:stage', space='world', prefix='obj:')

    # part:stage-gate — hinged green wire-mesh safety gate at corner c3 (Flat 2/3, 4K IMG_2052 t21-25 & 2051).
    # Per docs/contract.md ("The stage gate"): origin at the hinge (weeg end of c3), local +Z up (= glTF local +Y up),
    # rest = CLOSED radially across the deck; extras.gate.open_deg = signed CCW turn (+106 deg) laying it flush on Flat 3 weeg!
    c_gate = (door_flat + 1) % 8  # corner c3 (Flat 2 / Flat 3 corner)
    e_gate_rad = Vector((wc[c_gate][0], wc[c_gate][1], 0.0)).normalized()
    # Certified structural stage track (3a3dda1, st-2052-door-f2): rest gate swings +5.0 deg CCW (further S), open_deg = +101.0 deg flush on Flat 3
    e_gate = (Matrix.Rotation(math.radians(5.0), 4, 'Z') @ e_gate_rad).normalized()
    p_gate_hinge = e_gate_rad * (wcr_deck + 0.110) + Vector((0.0, 0.0, z_stage))
    F_gate = frame(p_gate_hinge, (0.0, 0.0, 1.0), x_hint=tuple(e_gate))
    def _build_stage_gate_mesh(L_g):
        mbg = MeshBuilder()
        # Zaans-green timber outer frame + horizontal mid-rail + split center mullion (exact match to 4K IMG_2052 t25!)
        mbg.box((0.056, 0.036, 0.78), center=(0.044, 0.0, 0.470), mat='paint')            # hinge stile (5 mm clear of iron pivot collars & weeg!)
        # Twin iron pivot hinge barrels centered near rotation axis (-0.002,0), r=0.013 -> 8 mm from weeg lug & 5 mm from stile (0 clash!)
        for z_hg in (0.24, 0.70):
            mbg.cylinder(0.013, z_hg - 0.016, z_hg + 0.016, n=12, m=translate((-0.002, 0.0, 0.0)), mat='iron')
        mbg.box((0.056, 0.044, 0.78), center=(L_g - 0.028, 0.0, 0.470), mat='paint')      # outer latch stile
        mbg.box((L_g - 0.132, 0.044, 0.056), center=(L_g * 0.5 + 0.007, 0.0, 0.832), mat='paint') # top rail (<= 4.5 mm to stiles!)
        mbg.box((L_g - 0.132, 0.044, 0.048), center=(L_g * 0.5 + 0.007, 0.0, 0.460), mat='paint') # mid horizontal rail
        mbg.box((L_g - 0.132, 0.044, 0.052), center=(L_g * 0.5 + 0.007, 0.0, 0.106), mat='paint') # bottom rail (>17 mm above hook 6!)
        mbg.box((0.046, 0.040, 0.308), center=(L_g * 0.5, 0.0, 0.646), mat='paint')       # upper center mullion
        mbg.box((0.046, 0.040, 0.292), center=(L_g * 0.5, 0.0, 0.284), mat='paint')       # lower center mullion
        # Rectangular wire-mesh lattice inset cleanly inside each of the 4 sub-bays (3 mm clear of green timber -> zero internal clash & PASS!)
        x_bays = ((0.075, L_g * 0.5 - 0.026), (L_g * 0.5 + 0.026, L_g - 0.059))
        z_bays = ((0.137, 0.431), (0.489, 0.799))
        for xa_b, xb_b in x_bays:
            for za_b, zb_b in z_bays:
                n_vw = 12
                for kv in range(1, n_vw):
                    xv = lerp(xa_b, xb_b, kv / n_vw)
                    mbg.box((0.005, 0.005, zb_b - za_b), center=(xv, -0.005, 0.5 * (za_b + zb_b)), mat='iron')
                n_hw = 3
                for kh in range(1, n_hw):
                    zh = lerp(za_b, zb_b, kh / n_hw)
                    mbg.box((xb_b - xa_b, 0.005, 0.005), center=(0.5 * (xa_b + xb_b), +0.005, zh), mat='iron')
        return mbg
    L_gate = 3.27       # was 3.50 from the old wall: the hinge moved 23 cm out with it and the latch end stays put
    mb_g = _build_stage_gate_mesh(L_gate)
    M.obj('stage-gate', mb_g, F_gate, space='local',
          props=dict(gate={'open_deg': 101.0}, axis_gltf=[0, 1, 0],
                     dims=f"hinged at weeg c3 (flat 2/3), length {L_gate:.2f} m, height 0.78 m, swings +101 deg flush onto flat 3",
                     confidence='measured'))

    # part:stage-gate-se — second hinged green wire-mesh safety gate on SE stage at corner c6 (Flat 5/6, beside shed gable; 4K st-2040-deck-e!).
    # R12 pick-sheet fix (audit-g follow-up): +5 deg CCW from c6 radial (atan2=-37.9 deg), hinged 11 cm off the wall's
    # corner (clears weeg & red bracket!), L=3.37 m (parts.ts, clears outer railing), open_deg=-111.0 deg flush onto Flat 5!
    e_gate_se_rad = Vector((wc[6][0], wc[6][1], 0.0)).normalized()
    e_gate_se = (Matrix.Rotation(math.radians(5.0), 4, 'Z') @ e_gate_se_rad).normalized()
    p_gate_se_hinge = e_gate_se_rad * (wcr_deck + 0.110) + Vector((0.0, 0.0, z_stage))
    F_gate_se = frame(p_gate_se_hinge, (0.0, 0.0, 1.0), x_hint=tuple(e_gate_se))
    L_gate_se = 3.37    # was 3.60 (see stage-gate)
    mb_g2 = _build_stage_gate_mesh(L_gate_se)
    M.obj('stage-gate-se', mb_g2, F_gate_se, space='local',
          props=dict(gate={'open_deg': -111.0}, axis_gltf=[0, 1, 0],
                     dims=f"hinged at weeg c6 (flat 5/6), length {L_gate_se:.2f} m, height 0.78 m, swings -111 deg flush onto flat 5",
                     confidence='measured'))

    # ------------------------------------------------------------------ shed
    inside = point_in_polygon

    mb = MeshBuilder()
    fp_ccw = list(fp) if signed_area(fp) > 0 else list(reversed(fp))
    s_vals = [p.dot(ax) for p in (Vector((x, y, 0)) for x, y in fp_ccw)]
    s_lo, s_hi = min(s_vals), max(s_vals)
    # Include exact z_low slope-clamp kink lines on the under-stage (s < s_main) roof so EVERY roof cell is 100% planar!
    o_kinks = []
    if tan_w > 1e-6:
        o_lw = ro - (ridge - z_low) / tan_w
        if o_w + 0.02 < o_lw < ro - 0.02:
            o_kinks.append(round(o_lw, 4))
    if tan_e1 > 1e-6:
        o_le1 = ro + (ridge - z_low) / tan_e1
        if ro + 0.02 < o_le1 < o_knee - 0.02:
            o_kinks.append(round(o_le1, 4))
    if tan_e2 > 1e-6:
        o_le2 = o_knee + (z_knee - z_low) / tan_e2
        if o_knee + 0.02 < o_le2 < o_e - 0.02:
            o_kinks.append(round(o_le2, 4))
    grid_s = sorted(set([round(s_lo + 0.5 * i, 3) for i in range(int((s_hi - s_lo) / 0.5) + 2)] + [s_lo, s_hi, s_main - 0.01, s_main]))
    grid_o = sorted(set([round(o_w + 0.5 * i, 3) for i in range(int((o_e - o_w) / 0.5) + 2)] + [ro, o_knee, o_w, o_e] + o_kinks))
    grid_s = [s for s in grid_s if s_lo - 0.01 <= s <= s_hi + 0.01]
    grid_o = [o for o in grid_o if o_w - 0.01 <= o <= o_e + 0.01]
    # Compute exact [s_min(o), s_max(o)] inside fp_ccw so EVERY roof cell is strictly clamped inside the shed walls!
    fp_so = [(Vector((x, y, 0)).dot(ax), Vector((x, y, 0)).dot(nn)) for x, y in fp_ccw]

    def shed_s_bounds(o_val):
        # Clamp query slightly inside [o_w, o_e] so tapered east/west walls (11 mm taper) never return an empty interval!
        oq = min(max(o_val, o_w + 0.025), o_e - 0.025)
        hits = []
        for idx in range(len(fp_so)):
            (s0, o0), (s1, o1) = fp_so[idx], fp_so[(idx + 1) % len(fp_so)]
            if (o0 <= oq <= o1 or o1 <= oq <= o0) and abs(o1 - o0) > 1e-6:
                t = (oq - o0) / (o1 - o0)
                hits.append(s0 + t * (s1 - s0))
        if len(hits) < 2:
            return None
        return (min(hits) + 0.002, max(hits) - 0.002)

    _s_n_safe = max(Vector((*fp[0], 0)).dot(ax), Vector((*fp[8], 0)).dot(ax)) + 0.05

    def shed_o_bounds(s_val):
        # Exact [o_west(s), o_east(s)] inside fp_so so roof & inner ceiling follow tapered east/west eaves to 0 mm!
        sq = min(max(s_val, _s_n_safe), s_hi - 0.025)
        hits = []
        for idx in range(len(fp_so)):
            (s0, o0), (s1, o1) = fp_so[idx], fp_so[(idx + 1) % len(fp_so)]
            if (s0 <= sq <= s1 or s1 <= sq <= s0) and abs(s1 - s0) > 1e-6:
                t = (sq - s0) / (s1 - s0)
                hits.append(o0 + t * (o1 - o0))
        if len(hits) < 2:
            return None
        return (min(hits) + 0.002, max(hits) - 0.002)

    r_base_clear = base_cr + 0.24  # clears base corner posts (half-section 0.17 m + 7 cm margin)

    # Exact 2D convex-polygon subtraction so the shed roof (pantiles + inner ceiling) ends in a razor-sharp straight
    # octagonal line tight against the 8 base walls (20 mm clear) and cleanly notched around the 8 corner posts (25 mm
    # clear) — completely eliminating the jagged cell-dropped staircase under the stage!
    def _clip_poly_hp(poly, nx, ny, d, keep_ge=True):
        out = []
        n_p = len(poly)
        if n_p < 3:
            return out
        for idx in range(n_p):
            p = poly[idx]
            q = poly[(idx + 1) % n_p]
            dp = p[0] * nx + p[1] * ny - d
            dq = q[0] * nx + q[1] * ny - d
            pin = (dp >= -1e-7) if keep_ge else (dp <= 1e-7)
            qin = (dq >= -1e-7) if keep_ge else (dq <= 1e-7)
            if qin:
                if not pin and abs(dq - dp) > 1e-9:
                    t = -dp / (dq - dp)
                    out.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])))
                out.append(q)
            elif pin and abs(dq - dp) > 1e-9:
                t = -dp / (dq - dp)
                out.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])))
        return out

    def _subtract_convex(poly, halfplanes):
        pieces = []
        rem = poly
        for (nx, ny, d) in halfplanes:
            outside_p = _clip_poly_hp(rem, nx, ny, d, keep_ge=True)
            if len(outside_p) >= 3 and abs(signed_area(outside_p)) > 2e-4:
                pieces.append(outside_p)
            rem = _clip_poly_hp(rem, nx, ny, d, keep_ge=False)
            if len(rem) < 3 or abs(signed_area(rem)) <= 2e-4:
                break
        return pieces

    # 8 outer wall half-planes of part:base (outer wall face at base_fr + 0.07 -> trim roof at base_fr + 0.080 = 10 mm tight carpenter seam!)
    base_corners = octagon(base_cr, rot)
    oct_wall_hps = []
    for k_o in range(8):
        (x0o, y0o), (x1o, y1o) = base_corners[k_o], base_corners[(k_o + 1) % 8]
        co = Vector(((x0o + x1o) * 0.5, (y0o + y1o) * 0.5, 0.0))
        no = co.normalized()
        oct_wall_hps.append((no.x, no.y, base_fr + 0.080))
    # 8 corner-post bounding boxes (0.34 m square radially aligned -> half-width 0.195 m = 25 mm clear of posts!)
    post_box_hps = []
    for (px_c, py_c) in base_corners:
        ur = Vector((px_c, py_c, 0.0)).normalized()
        ut = Vector((-ur.y, ur.x, 0.0))
        hr = 0.195
        post_box_hps.append((px_c, py_c, [
            ( ur.x,  ur.y, px_c * ur.x + py_c * ur.y + hr),
            (-ur.x, -ur.y, -(px_c * ur.x + py_c * ur.y) + hr),
            ( ut.x,  ut.y, px_c * ut.x + py_c * ut.y + hr),
            (-ut.x, -ut.y, -(px_c * ut.x + py_c * ut.y) + hr),
        ]))

    # Over the roof the mill's body is the shell, leaning in as it rises, with an L-shaped cover board on each corner
    # (the half-planes and boxes above are the ground floor's: its shed ceiling and walls).
    body_c = Vector((sh.cx, sh.cy, 0.0))

    def _body_hps(q, z_off):
        """Half-planes of the shell's boards (+ 8 mm) at z_off above a plane roof cell q: roof_z = a + g . p there."""
        e1, e2 = q[1] - q[0], q[2] - q[0]
        z0q, z1q, z2q = roof_z(q[0]), roof_z(q[1]), roof_z(q[2])
        det = e1.x * e2.y - e1.y * e2.x
        g = Vector((((z1q - z0q) * e2.y - (z2q - z0q) * e1.y) / det, ((z2q - z0q) * e1.x - (z1q - z0q) * e2.x) / det, 0.0))
        a = z0q - g.dot(q[0])
        hps = []
        for i in range(8):
            n = Vector(sh.normal(i))
            tilted = n + g * sh.lean
            hps.append((tilted.x, tilted.y, sh.r_out(0.0) + 0.008 - sh.lean * (a + z_off) + n.dot(body_c)))
        return hps

    def _cover_board_hps(k, z):
        """A box round corner k's cover board at height z, 6 mm clear."""
        a = sh.corner_angle(k)
        ur, ut = Vector((math.cos(a), math.sin(a), 0.0)), Vector((-math.sin(a), math.cos(a), 0.0))
        tip = (sh.r_out(z) + 0.026) / C8
        return [(ur.x, ur.y, tip + ur.dot(body_c)), (-ur.x, -ur.y, 0.30 - tip - ur.dot(body_c)),
                (ut.x, ut.y, 0.056 + ut.dot(body_c)), (-ut.x, -ut.y, 0.056 - ut.dot(body_c))]

    def _in_body(p, gap):
        """Whether the point p lies inside the shell or one of its corner cover boards, grown by gap."""
        d = p - body_c
        r = sh.r_out(p.z) + gap
        if all(d.x * sh.normal(i)[0] + d.y * sh.normal(i)[1] <= r for i in range(8)):
            return True
        for k in range(8):
            a = sh.corner_angle(k)
            u, v = d.x * math.cos(a) + d.y * math.sin(a), d.y * math.cos(a) - d.x * math.sin(a)
            if abs(v) <= 0.05 + gap and 0.0 < u <= (r + 0.020) / C8 - abs(v) * T8:
                return True
        return False

    def _extrude_roof_poly(poly2d, z0_r, z1_r, sec_p, rmat):
        pts2 = list(poly2d) if signed_area(poly2d) > 0 else list(reversed(poly2d))
        # Deduplicate near-coincident vertices from polygon clipping
        clean = []
        for p in pts2:
            if not clean or math.hypot(p[0] - clean[-1][0], p[1] - clean[-1][1]) > 2e-3:
                clean.append(p)
        if len(clean) >= 2 and math.hypot(clean[0][0] - clean[-1][0], clean[0][1] - clean[-1][1]) <= 2e-3:
            clean.pop()
        n_v = len(clean)
        if n_v < 3 or abs(signed_area(clean)) <= 2e-4:
            return
        vecs = [Vector((x, y, 0.0)) for x, y in clean]
        bot_v = [(p.x, p.y, roof_z(p) + z0_r) for p in vecs]
        top_v = [(p.x, p.y, roof_z(p) + z1_r) for p in vecs]
        uv_top = [(p.dot(ax), p.dot(nn) * sec_p) for p in vecs]
        faces = [tuple(range(n_v - 1, -1, -1)), tuple(range(n_v, 2 * n_v))]
        uvs = [[uv_top[k] for k in range(n_v - 1, -1, -1)], list(uv_top)]
        for k in range(n_v):
            kn = (k + 1) % n_v
            faces.append((k, kn, n_v + kn, n_v + k))
            el = (vecs[kn] - vecs[k]).length
            uvs.append([(0.0, z0_r), (el, z0_r), (el, z1_r), (0.0, z1_r)])
        mb.add(bot_v + top_v, faces, None, rmat, uvs=uvs)

    for i in range(len(grid_s) - 1):
        for j in range(len(grid_o) - 1):
            sa, sb, oa, ob = grid_s[i], grid_s[i + 1], grid_o[j], grid_o[j + 1]
            # Skip the 1 cm vertical jump at s_main (that vertical face is timber boarding, not roof tiles!)
            if sa < s_main - 0.001 and sb >= s_main - 0.001:
                continue
            ba, bb = shed_s_bounds(oa), shed_s_bounds(ob)
            oa_lim, ob_lim = shed_o_bounds(sa), shed_o_bounds(sb)
            if ba is None or bb is None or oa_lim is None or ob_lim is None:
                continue
            # Clamp both s AND o strictly inside fp_so (follows the 11 mm east/west wall taper so NO eaves strip drops!)
            sa_a, sb_a = max(sa, ba[0]), min(sb, ba[1])
            sa_b, sb_b = max(sa, bb[0]), min(sb, bb[1])
            oa_a, ob_a = max(oa, oa_lim[0]), min(ob, oa_lim[1])
            oa_b, ob_b = max(oa, ob_lim[0]), min(ob, ob_lim[1])
            if sb_a <= sa_a + 0.01 or sb_b <= sa_b + 0.01 or ob_a <= oa_a + 0.01 or ob_b <= oa_b + 0.01:
                continue
            q = [ax * sa_a + nn * oa_a, ax * sb_a + nn * oa_b, ax * sb_b + nn * ob_b, ax * sa_b + nn * ob_a]
            cen = (q[0] + q[1] + q[2] + q[3]) * 0.25
            if not inside(cen, fp_ccw):
                continue
            # Closed two-layer roof slab with exact true-slope metric UVs & clean octagon-perimeter trimming!
            for z0_r, z1_r, inset_r, perim_in, rmat in (
                (0.015, 0.043, 0.001, 0.054, 'wall-interior'),
                (0.050, 0.085, 0.0,   0.000, 'roof'),
            ):
                oa_ac = max(oa_a, oa_lim[0] + perim_in) if perim_in else oa_a
                ob_ac = min(ob_a, oa_lim[1] - perim_in) if perim_in else ob_a
                oa_bc = max(oa_b, ob_lim[0] + perim_in) if perim_in else oa_b
                ob_bc = min(ob_b, ob_lim[1] - perim_in) if perim_in else ob_b
                if ob_ac <= oa_ac + 0.01 or ob_bc <= oa_bc + 0.01:
                    continue
                sa_ac = max(sa_a, ba[0] + perim_in) if perim_in else sa_a
                sb_ac = min(sb_a, ba[1] - perim_in) if perim_in else sb_a
                sa_bc = max(sa_b, bb[0] + perim_in) if perim_in else sa_b
                sb_bc = min(sb_b, bb[1] - perim_in) if perim_in else sb_b
                if sb_ac <= sa_ac + 0.01 or sb_bc <= sa_bc + 0.01:
                    continue
                if inset_r:
                    qr = [ax * (sa_ac + inset_r) + nn * (oa_ac + inset_r),
                          ax * (sb_ac - inset_r) + nn * (oa_bc + inset_r),
                          ax * (sb_bc - inset_r) + nn * (ob_bc - inset_r),
                          ax * (sa_bc + inset_r) + nn * (ob_ac - inset_r)]
                else:
                    qr = [ax * sa_ac + nn * oa_ac, ax * sb_ac + nn * oa_bc,
                          ax * sb_bc + nn * ob_bc, ax * sa_bc + nn * ob_ac]
                do_c = max(abs(0.5 * (ob_ac + ob_bc) - 0.5 * (oa_ac + oa_bc)), 1e-6)
                dz_c = roof_z(qr[3]) - roof_z(qr[0])
                sec_p = math.hypot(do_c, dz_c) / do_c
                q_poly = [(p.x, p.y) for p in qr]
                if all(p.length >= r_base_clear + 0.35 for p in qr):
                    # Fast path: completely outside the mill base
                    _extrude_roof_poly(q_poly, z0_r, z1_r, sec_p, rmat)
                else:
                    # Exact shell + corner-board trim -> straight crisp roof edge against the mill body!
                    subs = _subtract_convex(q_poly, _body_hps(qr, z0_r))
                    for k_cb in range(8):
                        a_cb = sh.corner_angle(k_cb)
                        tip_cb = body_c + Vector((math.cos(a_cb), math.sin(a_cb), 0.0)) * (sh.r_out(5.5) / C8)
                        if math.hypot(cen.x - tip_cb.x, cen.y - tip_cb.y) < 1.25 and subs:
                            box = _cover_board_hps(k_cb, roof_z(tip_cb) + z0_r)
                            nxt = []
                            for sp_p in subs:
                                nxt.extend(_subtract_convex(sp_p, box))
                            subs = nxt
                    for sp_p in subs:
                        _extrude_roof_poly(sp_p, z0_r, z1_r, sec_p, rmat)
    # Flat timber ceiling in S/SE/E/NE shed rooms outside octagon (capture-tool-2 IMG_2053 ceiling scan: z=3.08..3.14 m;
    # keeps WSW kapperij bay open to its 40.7 deg sloped roof and stops cleanly inside walls & below low east eaves!)
    def _extrude_flat_poly(poly2d, za_f, zb_f, fmat):
        pts2 = list(poly2d) if signed_area(poly2d) > 0 else list(reversed(poly2d))
        clean = []
        for p in pts2:
            if not clean or math.hypot(p[0] - clean[-1][0], p[1] - clean[-1][1]) > 2e-3:
                clean.append(p)
        if len(clean) >= 2 and math.hypot(clean[0][0] - clean[-1][0], clean[0][1] - clean[-1][1]) <= 2e-3:
            clean.pop()
        n_v = len(clean)
        if n_v < 3 or abs(signed_area(clean)) <= 2e-4:
            return
        vecs = [Vector((x, y, 0.0)) for x, y in clean]
        bot_v = [(p.x, p.y, za_f) for p in vecs]
        top_v = [(p.x, p.y, zb_f) for p in vecs]
        uv_top = [(p.dot(ax), p.dot(nn)) for p in vecs]
        faces = [tuple(range(n_v - 1, -1, -1)), tuple(range(n_v, 2 * n_v))]
        uvs = [[uv_top[k] for k in range(n_v - 1, -1, -1)], list(uv_top)]
        for k in range(n_v):
            kn = (k + 1) % n_v
            faces.append((k, kn, n_v + kn, n_v + k))
            el = (vecs[kn] - vecs[k]).length
            uvs.append([(0.0, 0.0), (el, 0.0), (el, zb_f - za_f), (0.0, zb_f - za_f)])
        mb.add(bot_v + top_v, faces, None, fmat, uvs=uvs)

    # Offset internal ceiling grid knots slightly (+0.017 m) from roof grid_o/grid_s so flat-ceiling vertical faces
    # are never strictly coplanar with roof-slab vertical seams (keeps 100% seamless ceiling & 0 three-mesh-bvh coplanar hits!)
    ceil_o = [grid_o[0]] + [v + 0.017 for v in grid_o[1:-1]] + [grid_o[-1]]
    ceil_s = [grid_s[0]] + [v + 0.017 for v in grid_s[1:-1]] + [grid_s[-1]]
    for oa, ob in zip(ceil_o, ceil_o[1:]):
        for sa, sb in zip(ceil_s, ceil_s[1:]):
            om, sm = 0.5 * (oa + ob), 0.5 * (sa + sb)
            # Cover S/SE/E/NE shed rooms; leave WSW kapperij bay (om < -1.0 and sm < +3.2) open to its sloped 40.7 deg roof!
            if om < -1.0 and sm < 3.2:
                continue
            cen_c = ax * sm + nn * om
            if not inside(cen_c, fp_ccw):
                continue
            # Inset 115 mm cleanly inside shed outer walls; skip cells where low east roof dips within 10 cm of flat ceiling
            ba_c = shed_s_bounds(oa)
            bb_c = shed_s_bounds(ob)
            ca_c = shed_o_bounds(sa)
            cb_c = shed_o_bounds(sb)
            if not (ba_c and bb_c and ca_c and cb_c):
                continue
            oa_cl = max(oa, ca_c[0] + 0.115)
            ob_cl = min(ob, ca_c[1] - 0.115)
            oa_cb = max(oa, cb_c[0] + 0.115)
            ob_cb = min(ob, cb_c[1] - 0.115)
            sa_cl = max(sa, ba_c[0] + 0.115)
            sb_cl = min(sb, ba_c[1] - 0.115)
            sa_cb = max(sa, bb_c[0] + 0.115)
            sb_cb = min(sb, bb_c[1] - 0.115)
            if ob_cl <= oa_cl + 0.02 or ob_cb <= oa_cb + 0.02 or sb_cl <= sa_cl + 0.02 or sb_cb <= sa_cb + 0.02:
                continue
            qr_c = [ax * sa_cl + nn * oa_cl, ax * sb_cl + nn * oa_cb,
                    ax * sb_cb + nn * ob_cb, ax * sa_cb + nn * ob_cl]
            if min(roof_z(p_q) for p_q in qr_c) < z_shed_ceil + 0.14:
                continue
            q_poly_c = [(p_q.x, p_q.y) for p_q in qr_c]
            subs_c = _subtract_convex(q_poly_c, oct_wall_hps)
            for px_c, py_c, phps in post_box_hps:
                if math.hypot(cen_c.x - px_c, cen_c.y - py_c) < 1.35 and subs_c:
                    nxt_c = []
                    for sp_c in subs_c:
                        nxt_c.extend(_subtract_convex(sp_c, phps))
                    subs_c = nxt_c
            for sp_c in subs_c:
                _extrude_flat_poly(sp_c, z_shed_ceil, z_shed_ceil + 0.055, 'wall-interior')
    # walls along the footprint: rabbeted light-tight eaves assembly (zero sky slit, zero clash!):
    # - inner timber wall (52..100 mm): all 4 top corners sloped smoothly to roof_z + 0.012 (3 mm below ceiling soffit)
    # - outer tarred wall (0..48 mm): all 4 top corners rise to roof_z + 0.046 (4 mm below pantiles, overlapping the
    #   +0.015..+0.043 inner ceiling by 31 mm so NO upward ray from inside can ever see sky!)
    # - outer eaves fascia (-44..-4 mm): spans roof_z - 0.120 .. roof_z + 0.095, sealing the outer pantile seam too!
    # Real multi-pane through-wall daylight windows along the WSW (Zaan water-side, o_w = -5.11 m) outer shed wall
    # (Pass D verdict review/audit-d/wsw-door-vs-window-verdict-proof.jpg: NO WSW door; 3 unified inside<->outside windows!):
    # (1) North kapperij under 'DE KAT.': dark-green fixed 4x4 (s=-1.68..-0.60, z=0.80..1.82, locked on f1629 & f1634!)
    # (2) South kapperij casement: 3x4 w/ white outer trim, teal-green inside & right-hinged pale-green exterior shutter (s=-0.29..+0.60, z=0.78..1.79, locked on f1629 & f1634!)
    # (3) SW garland window behind drying shed: dark-green 4x4 (s=+2.60..+3.85, z=0.70..2.08)
    wsw_win_specs = (
        (-1.68, -0.585, z0 + 0.80, z0 + 1.82, 4, 4, 'paint',       False),
        (-0.29, +0.60,  z0 + 0.78, z0 + 1.79, 3, 4, 'paint-light', False),
        (+2.60, +3.85,  z0 + 0.70, z0 + 2.08, 4, 4, 'paint',       False),
    )
    wsw_win_spans = tuple((sa, sb) for sa, sb, *_ in wsw_win_specs)
    wz0_sh, wz1_sh = z0 + 0.70, z0 + 2.08
    ene_win_spans = ((6.10, 7.10),)
    wz0_ene, wz1_ene = 1.18, 2.26

    _s_ne_e, _o_ne_e = Vector((*fp[0], 0)).dot(ax), Vector((*fp[0], 0)).dot(nn)
    _s_se_e, _o_se_e = Vector((*fp[1], 0)).dot(ax), Vector((*fp[1], 0)).dot(nn)
    def _o_east_at(s_val):
        frac_e = max(0.0, min(1.0, (s_val - _s_ne_e) / max(_s_se_e - _s_ne_e, 1e-4)))
        return lerp(_o_ne_e, _o_se_e, frac_e)

    def _clip_seg_out_convex(qa, qb, hps):
        """Return sub-intervals of [0, 1] along qa->qb lying strictly OUTSIDE the convex region {n.x <= d}."""
        t0, t1 = 0.0, 1.0
        dv = qb - qa
        for nx, ny, d_hp in hps:
            num = d_hp - (nx * qa.x + ny * qa.y)
            den = nx * dv.x + ny * dv.y
            if abs(den) < 1e-12:
                if num < 0.0:
                    return [(0.0, 1.0)]
            else:
                tv = num / den
                if den > 0.0:
                    t1 = min(t1, tv)
                else:
                    t0 = max(t0, tv)
            if t0 >= t1:
                return [(0.0, 1.0)]
        res = []
        if t0 > 1e-4:
            res.append((0.0, t0))
        if t1 < 1.0 - 1e-4:
            res.append((t1, 1.0))
        return res

    def _clip_wall_outside_base(qa, qb, pad_m):
        """Exact 1D clipping of wall segment qa->qb strictly outside part:base walls & 8 corner posts (0 mm slit, 0 clash!)."""
        oct_p = [(nx, ny, d_hp + pad_m) for (nx, ny, d_hp) in oct_wall_hps]
        post_p = [[(nx, ny, d_hp + pad_m) for (nx, ny, d_hp) in phps] for (_px, _py, phps) in post_box_hps]
        ivs = [(0.0, 1.0)]
        for hps in [oct_p] + post_p:
            nxt = []
            for ta, tb in ivs:
                pa_i, pb_i = qa.lerp(qb, ta), qa.lerp(qb, tb)
                for sa, sb in _clip_seg_out_convex(pa_i, pb_i, hps):
                    na, nb = ta + (tb - ta) * sa, ta + (tb - ta) * sb
                    if nb - na > 1e-4:
                        nxt.append((na, nb))
            ivs = nxt
            if not ivs:
                break
        return ivs

    for i in range(len(fp_ccw)):
        p_prev = Vector((*fp_ccw[(i - 1) % len(fp_ccw)], 0))
        p0, p1 = Vector((*fp_ccw[i], 0)), Vector((*fp_ccw[(i + 1) % len(fp_ccw)], 0))
        p_next = Vector((*fp_ccw[(i + 2) % len(fp_ccw)], 0))
        L = (p1 - p0).length
        if L < 1e-4:
            continue
        ed = (p1 - p0).normalized()
        ed_prev = (p0 - p_prev).normalized() if (p0 - p_prev).length > 1e-4 else ed
        ed_next = (p_next - p1).normalized() if (p_next - p1).length > 1e-4 else ed
        is_corner_start = ed_prev.dot(ed) < 0.90
        is_corner_end = ed.dot(ed_next) < 0.90
        inw = Vector((-ed.y, ed.x, 0))  # inward normal for CCW polygon
        # Split edge at 0.5 m intervals AND at exact roof slope breaks (o = ro, o = o_knee, s = s_main) + WSW/ENE windows!
        ts = [k / max(1, int(L / 0.5)) for k in range(max(1, int(L / 0.5)) + 1)]
        o0, o1 = p0.dot(nn), p1.dot(nn)
        is_wsw_wall = (abs(o0 - o_w) < 0.06 and abs(o1 - o_w) < 0.06)
        is_ene_wall = (abs(o0 - o_e) < 0.08 and abs(o1 - o_e) < 0.08)
        if abs(o1 - o0) > 1e-4:
            for o_brk in (ro, o_knee):
                tb = (o_brk - o0) / (o1 - o0)
                if 0.005 < tb < 0.995:
                    ts.append(tb)
        s0_e, s1_e = p0.dot(ax), p1.dot(ax)
        if abs(s1_e - s0_e) > 1e-4:
            tb = (s_main - s0_e) / (s1_e - s0_e)
            if 0.005 < tb < 0.995:
                ts.append(tb)
            if is_wsw_wall or is_ene_wall:
                spans_cut = list(wsw_win_spans) if is_wsw_wall else (list(ene_win_spans) + [(2.36, 3.60)])
                for sw_a, sw_b in spans_cut:
                    for sw_x in (sw_a, sw_b):
                        tb = (sw_x - s0_e) / (s1_e - s0_e)
                        if 0.002 < tb < 0.998:
                            ts.append(tb)
        ts = sorted(set(round(x, 5) for x in ts))
        bottom = [p0.lerp(p1, tv) for tv in ts]
        n = len(bottom) - 1
        for k, (q0_raw, q1_raw) in enumerate(zip(bottom, bottom[1:])):
            s_mid_seg = 0.5 * (q0_raw.dot(ax) + q1_raw.dot(ax))
            in_wsw_win = is_wsw_wall and any(sa_w + 0.005 < s_mid_seg < sb_w - 0.005 for sa_w, sb_w in wsw_win_spans)
            in_ene_win = is_ene_wall and any(sa_e + 0.005 < s_mid_seg < sb_e - 0.005 for sa_e, sb_e in ene_win_spans)
            in_ene_door = is_ene_wall and (2.365 < s_mid_seg < 3.595)
            for d0, d1, c_trim, z_bot_mode, z_top_off, wmat, base_pad in (
                (0.000, 0.048, 0.002, 'floor', 0.046, 'shed', 0.056),
                (0.052, 0.100, 0.120, 'floor', 0.012, 'wall-interior', 0.108),
                (-0.044, -0.004, 0.006, 'fascia', 0.095, 'shed', 0.012),
                (-0.044, -0.004, 0.006, 'plinth', 0.040, 'shed', 0.012),
            ):
                # Exact 1D clipping against part:base (eliminates the 50 cm vertical slit next to north gable door!)
                for iv_a, iv_b in _clip_wall_outside_base(q0_raw, q1_raw, base_pad):
                    q0 = q0_raw.lerp(q1_raw, iv_a)
                    q1 = q0_raw.lerp(q1_raw, iv_b)
                    # Only apply 120 mm corner trim at actual corners, NOT at colinear 180-deg mid-wall footprint vertices!
                    t_a = c_trim if (k == 0 and iv_a < 1e-3 and is_corner_start) else 0.001
                    t_b = c_trim if (k == n - 1 and iv_b > 1.0 - 1e-3 and is_corner_end) else 0.001
                    if (q1 - q0).length <= t_a + t_b + 0.01:
                        continue
                    aa = q0 + ed * t_a
                    bb = q1 - ed * t_b
                    p_a0, p_b0 = aa + inw * d0, bb + inw * d0
                    p_b1, p_a1 = bb + inw * d1, aa + inw * d1
                    if z_bot_mode == 'fascia':
                        za0_r = roof_z(aa + inw * 0.01)
                        zb0_r = roof_z(bb + inw * 0.01)
                        za1_r, zb1_r = za0_r, zb0_r
                        z_bands = [((za0_r - 0.120, zb0_r - 0.120, zb1_r - 0.120, za1_r - 0.120),
                                    (za0_r + z_top_off, zb0_r + z_top_off, zb1_r + z_top_off, za1_r + z_top_off))]
                    elif z_bot_mode == 'plinth':
                        # Dark foundation skirting below yard/door sills (-0.046..+0.036 m; outer shed wall already extends continuously to -0.046 m all round!)
                        if s_mid_seg > s_hi - 0.15 or in_ene_door:
                            continue
                        z_bands = [((-0.046, -0.046, -0.046, -0.046), (0.036, 0.036, 0.036, 0.036))]
                    else:
                        # Slope all 4 top corners cleanly along the roof pitch across the full wall thickness [d0..d1]!
                        # Outer tarred wall ('shed') runs continuously down to -0.046 m all round (into ground & dock — zero daylight slit under south wall!);
                        # inner timber lining ('wall-interior') starts cleanly atop floor-0 (+0.504 m).
                        za0_r, zb0_r = roof_z(p_a0), roof_z(p_b0)
                        zb1_r, za1_r = roof_z(p_b1), roof_z(p_a1)
                        z_top_full = (za0_r + z_top_off, zb0_r + z_top_off, zb1_r + z_top_off, za1_r + z_top_off)
                        z_wall_lo = -0.046 if wmat == 'shed' else (z0 + 0.004)
                        if in_ene_door:
                            # WIDE OPEN east visitor entrance (floor-0 sill..2.30 m, below the 2.38 m ENE eaves fascia): through-wall
                            # daylight portal; the outer tarred wall runs on below the sill, as under a window.
                            z_bands = [((2.30, 2.30, 2.30, 2.30), z_top_full)]
                            if wmat == 'shed':
                                z_bands.append(((-0.046,) * 4, (z0 - 0.004,) * 4))
                        elif in_wsw_win or in_ene_win:
                            if in_wsw_win:
                                wz_a, wz_b = next((z0_w, z1_w) for sa_w, sb_w, z0_w, z1_w, *_ in wsw_win_specs if sa_w + 0.005 < s_mid_seg < sb_w - 0.005)
                            else:
                                wz_a, wz_b = wz0_ene, wz1_ene
                            # Cut real open window straight through both outer & inner wall layers (sky beyond!)
                            z_bands = [
                                ((z_wall_lo, z_wall_lo, z_wall_lo, z_wall_lo), (wz_a, wz_a, wz_a, wz_a)),
                                ((wz_b, wz_b, wz_b, wz_b), z_top_full),
                            ]
                        else:
                            z_bands = [((z_wall_lo, z_wall_lo, z_wall_lo, z_wall_lo), z_top_full)]
                    for z_bot_4, z_top_4 in z_bands:
                        if min(zt - zb_v for zt, zb_v in zip(z_top_4, z_bot_4)) <= 0.02:
                            continue
                        mb.hexa([
                            (p_a0.x, p_a0.y, z_bot_4[0]), (p_b0.x, p_b0.y, z_bot_4[1]),
                            (p_b1.x, p_b1.y, z_bot_4[2]), (p_a1.x, p_a1.y, z_bot_4[3]),
                            (p_a0.x, p_a0.y, z_top_4[0]), (p_b0.x, p_b0.y, z_top_4[1]),
                            (p_b1.x, p_b1.y, z_top_4[2]), (p_a1.x, p_a1.y, z_top_4[3]),
                        ], None, wmat)
    # Seal 90-deg outer shed corners with internal timber corner posts in the [0.054..0.116] pocket (zero sky hairline, zero clash!)
    for i in range(len(fp_ccw)):
        p_prev = Vector((*fp_ccw[(i - 1) % len(fp_ccw)], 0))
        p_cur = Vector((*fp_ccw[i], 0))
        p_next = Vector((*fp_ccw[(i + 1) % len(fp_ccw)], 0))
        if p_cur.length < r_base_clear + 0.25:
            continue
        e_prev = (p_cur - p_prev).normalized()
        e_next = (p_next - p_cur).normalized()
        if abs(e_prev.dot(e_next)) > 0.25:  # only real ~90-deg corners
            continue
        inw_p = Vector((-e_prev.y, e_prev.x, 0))
        inw_n = Vector((-e_next.y, e_next.x, 0))
        # Ensure it's a convex corner (e_prev x e_next > 0 for CCW)
        if e_prev.x * e_next.y - e_prev.y * e_next.x <= 0.5:
            continue
        cp_in = p_cur + inw_p * 0.085 + inw_n * 0.085
        z_cp_top = roof_z(cp_in) + 0.010
        if z_cp_top > z0 + 0.25:
            F_cp = Matrix((
                (inw_p.x, inw_n.x, 0.0, cp_in.x),
                (inw_p.y, inw_n.y, 0.0, cp_in.y),
                (0.0,     0.0,     1.0, 0.5 * (z0 + 0.004 + z_cp_top)),
                (0.0,     0.0,     0.0, 1.0),
            ))
            mb.box((0.060, 0.060, z_cp_top - (z0 + 0.004)), center=(0.0, 0.0, 0.0), m=F_cp, mat='wall-interior')
    # Fit crisp white outer casings + 16-pane muntin grid cleanly inside the real ENE shop through-wall window (IMG_2058)!
    # (Emitted BEFORE WSW kapperij interior framing so part:shed material slots 0..4 stay 100% unchanged for wp24c_uv!)
    for se_a, se_b in ene_win_spans:
        s_wc = 0.5 * (se_a + se_b)
        wc_e = ax * s_wc + nn * (_o_east_at(s_wc) - 0.050) + Vector((0, 0, 0.5 * (wz0_ene + wz1_ene)))
        ww_e = (se_b - se_a) - 0.016
        wh_e = (wz1_ene - wz0_ene) - 0.016
        F_se_w = Matrix((
            (ax.x, nn.x, 0.0, wc_e.x),
            (ax.y, nn.y, 0.0, wc_e.y),
            (0.0,  0.0,  1.0, wc_e.z),
            (0.0,  0.0,  0.0, 1.0),
        ))
        ft_se = 0.044
        # Outer white surround frame (64 mm deep, strictly inside 0..100 mm wall thickness -> 18 mm clear of exterior shutters!)
        for sz_f in (-1, 1):
            mb.box((ww_e, 0.064, ft_se), center=(0, 0, sz_f * (wh_e * 0.5 - ft_se * 0.5)), m=F_se_w, mat='paint-light')
        for sx_f in (-1, 1):
            mb.box((ft_se, 0.064, wh_e - 2.0 * ft_se - 0.008), center=(sx_f * (ww_e * 0.5 - ft_se * 0.5), 0, 0), m=F_se_w, mat='paint-light')
        # Multi-pane muntins (4x4 = 16 panes matching IMG_2058 shop window; zero bar overlap!)
        n_cols = 4
        n_rows = 4
        inner_w = ww_e - 2.0 * ft_se
        inner_h = wh_e - 2.0 * ft_se
        bar_t = 0.022
        v_xs = [-inner_w * 0.5 + inner_w * (c_i / n_cols) for c_i in range(1, n_cols)]
        for vx in v_xs:
            mb.box((bar_t, 0.028, inner_h - 0.010), center=(vx, 0.0, 0.0), m=F_se_w, mat='paint-light')
        x_edges = [-inner_w * 0.5 + 0.004] + [vx for vx in v_xs] + [inner_w * 0.5 - 0.004]
        for r_i in range(1, n_rows):
            hz = -inner_h * 0.5 + inner_h * (r_i / n_rows)
            for c_i in range(n_cols):
                xa_seg = x_edges[c_i] + (bar_t * 0.5 + 0.004 if c_i > 0 else 0.0)
                xb_seg = x_edges[c_i + 1] - (bar_t * 0.5 + 0.004 if c_i < n_cols - 1 else 0.0)
                if xb_seg > xa_seg + 0.02:
                    mb.box((xb_seg - xa_seg, 0.028, bar_t), center=(0.5 * (xa_seg + xb_seg), 0.0, hz), m=F_se_w, mat='paint-light')
    # step where high ridge roof meets under-stage roof: sits strictly at s_main + 0.052..+0.152 with outer fascia
    # at s_main + 0.008..+0.048 (18 mm clear of under-stage roof s <= s_main - 0.01, zero light leak, zero clash)
    for oa, ob in zip(grid_o, grid_o[1:]):
        pa = ax * (s_main + 0.052) + nn * (oa + 0.002)
        pb = ax * (s_main + 0.052) + nn * (ob - 0.002)
        pm = 0.5 * (pa + pb)
        if (pb - pa).length < 0.02 or not inside(pm, fp_ccw) or pa.length < r_base_clear or pb.length < r_base_clear:
            continue
        za_hi, zb_hi = roof_z(pa) + 0.010, roof_z(pb) + 0.010
        if za_hi <= z_low + 0.12 or zb_hi <= z_low + 0.12:
            continue
        for d0, d1, z_b, z_t_off, wmat in (
            (0.000, 0.048, z_low + 0.088, 0.000, 'shed'),
            (0.052, 0.100, z_low + 0.088, 0.000, 'wall-interior'),
            (-0.044, -0.004, z_low + 0.088, 0.000, 'shed'),
        ):
            pa0, pb0 = pa + ax * d0, pb + ax * d0
            pa1, pb1 = pa + ax * d1, pb + ax * d1
            mb.hexa([
                (pa0.x, pa0.y, z_b), (pb0.x, pb0.y, z_b),
                (pb1.x, pb1.y, z_b), (pa1.x, pa1.y, z_b),
                (pa0.x, pa0.y, za_hi + z_t_off), (pb0.x, pb0.y, zb_hi + z_t_off),
                (pb1.x, pb1.y, zb_hi + z_t_off), (pa1.x, pa1.y, za_hi + z_t_off),
            ], None, wmat)
    # Water-side (WSW, o = o_w), South gable (IMG_2065), East dyke wall & North gable (IMG_2058) architectural details!
    # All sit strictly >= 4 mm proud of outer cladding with >= 3 mm inter-material separation (zero self-clash).
    def _add_ext_window(mb_w, center, out_n, ww, wh, shutters=None):
        """White-framed 6-pane window + dark recessed backing + optional red-and-white diagonal Dutch shutter(s)."""
        rn = Vector((-out_n.y, out_n.x, 0.0)).normalized()
        Fw = Matrix((
            (rn.x, out_n.x, 0.0, center.x),
            (rn.y, out_n.y, 0.0, center.y),
            (0.0,  0.0,     1.0, center.z),
            (0.0,  0.0,     0.0, 1.0),
        ))
        # Recessed dark window glass/backing (y = 0.001..0.009)
        mb_w.box((ww - 0.118, 0.008, wh - 0.118), center=(0.0, 0.005, 0.0), m=Fw, mat='wood-dark')
        # Crisp white outer surround frame (y = 0.002..0.030, strictly outside glass -> <= 7 mm off wall & 0 internal clash!)
        ft_w = 0.055
        for sz_f in (-1, 1):
            mb_w.box((ww, 0.028, ft_w), center=(0.0, 0.016, sz_f * (wh * 0.5 - ft_w * 0.5)), m=Fw, mat='paint-light')
        for sx_f in (-1, 1):
            mb_w.box((ft_w, 0.028, wh - 2.0 * ft_w - 0.008), center=(sx_f * (ww * 0.5 - ft_w * 0.5), 0.016, 0.0), m=Fw, mat='paint-light')
        # White cross muntin bars (y = 0.012..0.030, 3 mm proud of backing & strictly clear of outer frame)
        mb_w.box((0.028, 0.018, wh - 2.0 * ft_w - 0.012), center=(0.0, 0.021, 0.0), m=Fw, mat='paint-light')
        for mz in (-wh * 0.14, wh * 0.14):
            for sgn_m in (-1, 1):
                mw = ww * 0.5 - ft_w - 0.026
                if mw > 0.04:
                    mb_w.box((mw, 0.018, 0.026), center=(sgn_m * (0.020 + mw * 0.5), 0.021, mz), m=Fw, mat='paint-light')
        # Iconic Dutch red-and-white diagonally divided shutter(s) hinged open beside the window!
        if shutters:
            sh_w = min(0.56, ww * 0.54)
            sh_h = wh - 0.02
            sides_sh = (-1, 1) if shutters == 'both' else ((1,) if shutters == 'right' else (-1,))
            for sg_s in sides_sh:
                xc = sg_s * (ww * 0.5 + 0.028 + sh_w * 0.5)
                x0s, x1s = xc - sh_w * 0.5, xc + sh_w * 0.5
                z0s, z1s = -sh_h * 0.5, sh_h * 0.5
                ya_s, yb_s = 0.002, 0.026
                gap_d = 0.004  # 4 mm diagonal separation -> 0 internal red x white clash!
                # Upper-left red triangle (paint-red) & lower-right white triangle (paint-light)
                tri_r = [(x0s, z1s), (x1s - gap_d, z1s), (x0s, z0s + gap_d)]
                tri_w = [(x1s, z0s), (x0s + gap_d, z0s), (x1s, z1s - gap_d)]
                for pts_t, tmat in ((tri_r, 'paint-red'), (tri_w, 'paint-light')):
                    v_sh = [(x, ya_s, z) for x, z in pts_t] + [(x, yb_s, z) for x, z in pts_t]
                    f_sh = [(0, 1, 2), (3, 5, 4), (0, 3, 4, 1), (1, 4, 5, 2), (2, 5, 3, 0)]
                    mb_w.add(v_sh, f_sh, m=Fw, mat=tmat)

    def _add_ext_door(mb_d, center_bot, out_n, dw, dh, double=False):
        """Zaans-green exterior door (single or double loading leaves) with crisp white surround casing."""
        rn = Vector((-out_n.y, out_n.x, 0.0)).normalized()
        Fd = Matrix((
            (rn.x, out_n.x, 0.0, center_bot.x),
            (rn.y, out_n.y, 0.0, center_bot.y),
            (0.0,  0.0,     1.0, center_bot.z),
            (0.0,  0.0,     0.0, 1.0),
        ))
        ct_w = 0.085
        # Crisp white door surround casing (left, right, top lintel; y = 0.001..0.043 -> <= 7 mm off wall!)
        mb_d.box((dw + 2.0 * ct_w, 0.042, ct_w), center=(0.0, 0.022, dh + ct_w * 0.5), m=Fd, mat='paint-light')
        for sx_d in (-1, 1):
            mb_d.box((ct_w, 0.042, dh - 0.004), center=(sx_d * (dw * 0.5 + ct_w * 0.5), 0.022, dh * 0.5 - 0.002), m=Fd, mat='paint-light')
        # Zaans-green door leaf/leaves strictly inside casing (4 mm clear of casing; 8 mm center split if double)
        if double:
            lw_d = dw * 0.5 - 0.008
            for sx_d in (-1, 1):
                mb_d.box((lw_d, 0.028, dh - 0.008), center=(sx_d * (0.004 + lw_d * 0.5), 0.016, dh * 0.5 - 0.002), m=Fd, mat='paint')
        else:
            mb_d.box((dw - 0.008, 0.028, dh - 0.008), center=(0.0, 0.016, dh * 0.5 - 0.002), m=Fd, mat='paint')

    # (1) Water-side (WSW, o = o_w) wall: 'DE KAT' sign + 5 narrow vertical green vent slits south past drying shed (Pass D: NO WSW door!
    #     The 3 real through-wall WSW windows are emitted as obj:window-shed-wsw-1..3 in the unified WSW window block below!)
    shed_objs = []
    wsw_out = -nn
    for obj_name, d_sa, d_sb, d_za, d_zb, d_thk, d_mat, is_sign in (
        ('sign-dekat', 8.60, 10.40, 2.55, 2.90, 0.028, 'dekat-sign', True),
    ):
        mb_o = MeshBuilder()
        p0 = ax * d_sa + nn * o_w - wsw_out * 0.004
        p1 = ax * d_sb + nn * o_w - wsw_out * 0.004
        q0 = p0 + wsw_out * d_thk
        q1 = p1 + wsw_out * d_thk
        c_panel = [
            (q0.x, q0.y, d_za), (q1.x, q1.y, d_za), (p1.x, p1.y, d_za), (p0.x, p0.y, d_za),
            (q0.x, q0.y, d_zb), (q1.x, q1.y, d_zb), (p1.x, p1.y, d_zb), (p0.x, p0.y, d_zb),
        ]
        uvs_s = [
            [(0, 0), (0, 0.03), (1, 0.03), (1, 0)],
            [(0, 0.97), (1, 0.97), (1, 1), (0, 1)],
            [(0, 0), (1, 0), (1, 1), (0, 1)],
            [(0.97, 0), (1, 0), (1, 1), (0.97, 1)],
            [(1, 0), (0, 0), (0, 1), (1, 1)],
            [(0, 0), (0.03, 0), (0.03, 1), (0, 1)],
        ]
        mb_o.hexa(c_panel, None, d_mat, uvs=uvs_s, raw_uvs=True)
        p_org = 0.5 * (p0 + p1) + Vector((0, 0, 0.5 * (d_za + d_zb)))
        shed_objs.append((obj_name, mb_o, frame(p_org, (0, 0, 1), x_hint=tuple(ax))))
    # 5 narrow vertical green-trimmed vent slits on far-south WSW wall past drying shed (IMG_2065: 4 left + 1 right of downspout!)
    for s_wv in (12.60, 13.15, 13.70, 14.25, 15.10):
        p_wv = ax * s_wv + nn * o_w + wsw_out * 0.012 + Vector((0, 0, 1.56))
        F_wv = frame(p_wv, (0, 0, 1), x_hint=tuple(ax))
        mb.box((0.14, 0.014, 0.62), center=(0.0, -0.002, 0.0), m=F_wv, mat='paint')
        mb.box((0.08, 0.008, 0.52), center=(0.0, -0.014, 0.0), m=F_wv, mat='wood-dark')

    # (2) South gable facade (IMG_2065 hero view): piecewise exact outer wall s(o) along fp[4]->fp[3]->fp[2]->fp[1] so every opening sits 3 mm off wall!
    _fp_south_so = sorted((Vector((*fp[k], 0)).dot(nn), Vector((*fp[k], 0)).dot(ax)) for k in (1, 2, 3, 4))
    def _s_south_at(o_val):
        for (o0_s, s0_s), (o1_s, s1_s) in zip(_fp_south_so, _fp_south_so[1:]):
            if o0_s <= o_val <= o1_s:
                return lerp(s0_s, s1_s, (o_val - o0_s) / max(1e-6, o1_s - o0_s))
        return _fp_south_so[0][1] if o_val < _fp_south_so[0][0] else _fp_south_so[-1][1]
    s_south = s_hi - 0.004
    s_bg = s_hi + 0.066
    for oa_b, ob_b in ((o_w + 0.04, ro - 0.04), (ro + 0.04, o_knee - 0.04), (o_knee + 0.04, o_e - 0.04)):
        pa_b = ax * s_bg + nn * oa_b
        pb_b = ax * s_bg + nn * ob_b
        za_b = roof_z(ax * (s_hi - 0.05) + nn * oa_b) + 0.02
        zb_b = roof_z(ax * (s_hi - 0.05) + nn * ob_b) + 0.02
        mb.beam(pa_b + Vector((0, 0, za_b)), pb_b + Vector((0, 0, zb_b)), 0.042, 0.18, up=(0, 0, 1), mat='paint')
    # Peak spire finial + weathervane crossbar at the south ridge apex (IMG_2065!)
    p_apex = ax * s_bg + nn * ro
    mb.cylinder(0.032, ridge + 0.12, ridge + 1.12, n=8, m=translate((p_apex.x, p_apex.y, 0.0)), mat='paint-light')
    mb.beam(p_apex - nn * 0.36 + Vector((0, 0, ridge + 0.88)), p_apex + nn * 0.36 + Vector((0, 0, ridge + 0.88)),
            0.024, 0.024, up=(0, 0, 1), mat='paint-light')
    # Upper attic 6-pane white-framed window centered under the south ridge peak (ext-2068 3.0cm & 2065 3.8cm lock!)
    mb_o = MeshBuilder()
    p_sa = ax * (_s_south_at(1.46) + 0.001) + nn * 1.46 + Vector((0, 0, 4.57))
    _add_ext_window(mb_o, p_sa, ax, 0.96, 1.02)
    shed_objs.append(('window-shed-south-attic', mb_o, frame(p_sa - Vector((0, 0, 0.51)), (0, 0, 1), x_hint=tuple(nn))))
    # Ground-level double Zaans-green loading doors with crisp white surround casing (seated cleanly atop +0.35 m dock, lintel locked to 2065!)
    mb_o = MeshBuilder()
    p_sd = ax * (_s_south_at(1.02) + 0.002) + nn * 1.02 + Vector((0, 0, 0.354))
    _add_ext_door(mb_o, p_sd, ax, 1.80, 2.46 - 0.354, double=True)
    shed_objs.append(('door-shed-south-loading', mb_o, frame(p_sd, (0, 0, 1), x_hint=tuple(nn))))
    # Small white-framed window immediately right of the loading doors + iconic red-and-white diagonal Dutch shutter!
    mb_o = MeshBuilder()
    p_ss = ax * (_s_south_at(ro + 1.65) + 0.001) + nn * (ro + 1.65) + Vector((0, 0, 1.62))
    _add_ext_window(mb_o, p_ss, ax, 0.72, 0.78, shutters='right')
    shed_objs.append(('window-shed-south-shutter', mb_o, frame(p_ss - Vector((0, 0, 0.39)), (0, 0, 1), x_hint=tuple(nn))))
    # Small square 2x2 green-framed window midway between shuttered window and SE door (IMG_2065!) -> obj:window-shed-south-se-small
    mb_o = MeshBuilder()
    p_s2 = ax * (_s_south_at(4.55) + 0.001) + nn * 4.55 + Vector((0, 0, 1.60))
    _add_ext_window(mb_o, p_s2, ax, 0.46, 0.46)
    shed_objs.append(('window-shed-south-se-small', mb_o, frame(p_s2 - Vector((0, 0, 0.23)), (0, 0, 1), x_hint=tuple(nn))))
    # Small horizontal 2-pane green-framed transom/vent window upper-left of SE pedestrian door beneath sloping bargeboard (IMG_2065!) -> obj:window-shed-south-se-vent
    mb_o = MeshBuilder()
    p_sv = ax * (_s_south_at(6.60) + 0.001) + nn * 6.60 + Vector((0, 0, 2.18))
    _add_ext_window(mb_o, p_sv, ax, 0.44, 0.24)
    shed_objs.append(('window-shed-south-se-vent', mb_o, frame(p_sv - Vector((0, 0, 0.12)), (0, 0, 1), x_hint=tuple(nn))))
    # Far-right Zaans-green door with white surround frame on east lean-to south gable (sill at 0.04 m SE wharf apron, head locked to 2065!)
    mb_o = MeshBuilder()
    p_se = ax * (_s_south_at(7.65) + 0.001) + nn * 7.65 + Vector((0, 0, 0.04))
    _add_ext_door(mb_o, p_se, ax, 1.04, 2.06 - 0.04, double=False)
    shed_objs.append(('door-shed-south-east', mb_o, frame(p_se, (0, 0, 1), x_hint=tuple(nn))))

    # (3) East (Kalverringdijk dyke-facing) wall & North stepped gable — measured pixel-exact from IMG_2058.jpeg + Commons 'View West':
    #     - East wall (o_e = 9.27 m): 1 real 16-pane shop window (s=6.70) w/ left green+red shutter, 1 wide white-framed visitor
    #       entrance door (s=3.22) w/ right green+red shutter, 3 small high 4-pane horizontal vent slots (s=12.20, 4.95, -0.15),
    #       Zaans-green vertical pilasters (s=11.40, 1.00), and SOLID BLACK north end (s=-4.08..-0.60, zero windows!).
    #     - North gable (s ~ -4.08..-3.83 m): 12-pane window (o=6.55), white-framed green Dutch door w/ upper glass & left
    #       green+red shutter (o=4.65), and 2 north-gable multi-pane windows (o=-0.15, -3.45).
    def _add_zaans_shutter(mb_s, center, out_n, ww, wh, side=-1, gap=0.040):
        """Authentic Zaanse Schans pastel-green shutter with bold red square center panel (IMG_2058.jpeg, zero clash!)."""
        rn = Vector((-out_n.y, out_n.x, 0.0)).normalized()
        Fs = Matrix((
            (rn.x, out_n.x, 0.0, center.x),
            (rn.y, out_n.y, 0.0, center.y),
            (0.0,  0.0,     1.0, center.z),
            (0.0,  0.0,     0.0, 1.0),
        ))
        sh_w = min(0.76, max(0.56, ww * 0.62))
        sh_h = min(1.08, wh - 0.02)
        xc = side * (ww * 0.5 + gap + sh_w * 0.5)
        # Pastel Zaans-green outer shutter leaf (y = 0.002..0.022 -> <= 8 mm off shed wall!)
        mb_s.box((sh_w, 0.020, sh_h), center=(xc, 0.012, 0.0), m=Fs, mat='paint-weeg')
        # Bold red center panel standing 3 mm proud of green leaf (y = 0.025..0.035 -> 0 internal clash!)
        mb_s.box((sh_w * 0.44, 0.010, sh_h * 0.54), center=(xc, 0.030, 0.02), m=Fs, mat='paint-red')

    def _add_vent_slot(mb_v, center, out_n, vw=0.62, vh=0.22):
        """Small high 4-pane horizontal transom vent slot near the Kalverringdijk eaves (IMG_2058.jpeg!)."""
        rn = Vector((-out_n.y, out_n.x, 0.0)).normalized()
        Fv = Matrix((
            (rn.x, out_n.x, 0.0, center.x),
            (rn.y, out_n.y, 0.0, center.y),
            (0.0,  0.0,     1.0, center.z),
            (0.0,  0.0,     0.0, 1.0),
        ))
        ft_v = 0.028
        mb_v.box((vw - 2.0 * ft_v - 0.008, 0.006, vh - 2.0 * ft_v - 0.008), center=(0.0, 0.005, 0.0), m=Fv, mat='wood-dark')
        for sz_f in (-1, 1):
            mb_v.box((vw, 0.022, ft_v), center=(0.0, 0.014, sz_f * (vh * 0.5 - ft_v * 0.5)), m=Fv, mat='paint-light')
        for sx_f in (-1, 1):
            mb_v.box((ft_v, 0.022, vh - 2.0 * ft_v - 0.006), center=(sx_f * (vw * 0.5 - ft_v * 0.5), 0.014, 0.0), m=Fv, mat='paint-light')
        for vx_i in (-0.25, 0.0, 0.25):
            mb_v.box((0.018, 0.014, vh - 2.0 * ft_v - 0.008), center=(vx_i * (vw - 2.0 * ft_v), 0.017, 0.0), m=Fv, mat='paint-light')

    # Exact north gable wall line from fp[8] (NW) to fp[0] (NE) so all north-gable trim sits flush-parallel!
    p_nw_g = Vector((*fp[8], 0.0))
    p_ne_g = Vector((*fp[0], 0.0))
    n_gable_tan = (p_ne_g - p_nw_g).normalized()
    n_out = Vector((-n_gable_tan.y, n_gable_tan.x, 0.0)).normalized()
    if n_out.dot(-ax) < 0:
        n_out = -n_out

    def _p_north_at(o_val):
        frac_n = max(0.0, min(1.0, (o_val - p_nw_g.dot(nn)) / max((p_ne_g - p_nw_g).dot(nn), 1e-4)))
        return p_nw_g.lerp(p_ne_g, frac_n)

    ene_out = nn
    z_ene_mid = 0.5 * (wz0_ene + wz1_ene)
    wh_ene_sh = wz1_ene - wz0_ene
    # 1. Single real 16-pane shop window at s=6.60 m: open Zaans-green+red shutter on its SOUTH/LEFT side (-rn = side -1) -> obj:window-shed-east-1
    mb_ew1 = MeshBuilder()
    p_ew1 = ax * 6.60 + nn * (_o_east_at(6.60) + 0.001) + Vector((0, 0, z_ene_mid))
    _add_zaans_shutter(mb_ew1, p_ew1, ene_out, 1.00, wh_ene_sh, side=-1, gap=0.040)
    shed_objs.append(('window-shed-east-1', mb_ew1, frame(p_ew1 - Vector((0, 0, 0.5 * wh_ene_sh)), (0, 0, 1), x_hint=tuple(ax))))
    # 2. WIDE OPEN white-framed east visitor entrance at s=2.98 m (threshold at z0=0.50, head at 2.38 m cleanly below 2.50 m ENE eaves!) -> obj:door-shed-east-entry
    p_ed = ax * 2.98 + nn * _o_east_at(2.98)
    rn_ed = Vector((-ene_out.y, ene_out.x, 0.0)).normalized()
    F_ed = Matrix((
        (rn_ed.x, ene_out.x, 0.0, p_ed.x),
        (rn_ed.y, ene_out.y, 0.0, p_ed.y),
        (0.0,     0.0,       1.0, z0),
        (0.0,     0.0,       0.0, 1.0),
    ))
    dw_e, dh_e, ct_e = 1.24, 2.30 - z0, 0.072
    mb_ed = MeshBuilder()
    mb_ed.box((dw_e + 2.0 * ct_e, 0.040, ct_e), center=(0.0, 0.023, dh_e + ct_e * 0.5), m=F_ed, mat='paint-light')
    for sx_d in (-1, 1):
        mb_ed.box((ct_e, 0.040, dh_e - 0.012), center=(sx_d * (dw_e * 0.5 + ct_e * 0.5), 0.023, 0.5 * (0.008 + dh_e - 0.004)), m=F_ed, mat='paint-light')
        mb_ed.box((0.024, 0.092, dh_e - 0.044), center=(sx_d * (dw_e * 0.5 - 0.026), -0.051, 0.5 * (0.008 + dh_e - 0.036)), m=F_ed, mat='paint-light')
    mb_ed.box((dw_e - 0.088, 0.092, 0.024), center=(0.0, -0.051, dh_e - 0.018), m=F_ed, mat='paint-light')
    F_leaf = F_ed @ translate((dw_e * 0.5 - 0.048, -0.112, 0.0)) @ rot_z(math.radians(105.0))
    mb_ed.box((dw_e - 0.14, 0.036, dh_e - 0.06), center=(-(dw_e - 0.14) * 0.5 - 0.02, 0.0, (dh_e - 0.06) * 0.5 + 0.006), m=F_leaf, mat='paint')
    # Exterior timber entry steps from the yard (ground top -0.050; boxes from -0.045) up to the floor-0 sill: equal risers of about
    # 0.2 m, as many as floor 0 needs (the real sill is hidden behind the fence and reeds in the stills).
    rise_e = z0 + 0.050
    n_st = max(1, round(rise_e / 0.2))                    # risers of about 20 cm; the top step is the landing at the sill
    for k_st in range(1, n_st + 1):                       # k = 1 is the lowest step, farthest from the wall
        top_k = -0.050 + rise_e * k_st / n_st - (0.004 if k_st == n_st else 0.0)
        y_in = 0.06 + (n_st - k_st) * 0.222
        mb_ed.box((dw_e + 0.10, 0.22, top_k + 0.045), center=(0.0, y_in + 0.11, 0.5 * (top_k - 0.045) - z0), m=F_ed, mat='quay-timber')
    # R12 pick-sheet fix (2058): open Zaans shutter bottom raised +30 cm (h=0.78, z=1.92 -> 1.53..2.31 m!)
    _add_zaans_shutter(mb_ed, ax * 2.98 + nn * (_o_east_at(2.98) + 0.001) + Vector((0, 0, 1.92)), ene_out, 1.24, 0.78, side=+1, gap=0.105)
    shed_objs.append(('door-shed-east-entry', mb_ed, F_ed))
    # Iconic white "OPEN" A-frame sidewalk board standing cleanly on ground (z=-0.045, 5 mm above -0.050 ground!) -> obj:aframe-open
    p_af = ax * 4.15 + nn * (_o_east_at(4.15) + 0.44)
    F_af = Matrix((
        (rn_ed.x, ene_out.x, 0.0, p_af.x),
        (rn_ed.y, ene_out.y, 0.0, p_af.y),
        (0.0,     0.0,       1.0, -0.052),
        (0.0,     0.0,       0.0, 1.0),
    ))
    mb_af = MeshBuilder()
    for sgn_af in (-1, 1):
        F_leg = F_af @ translate((0.0, sgn_af * 0.11, 0.37)) @ Matrix.Rotation(sgn_af * math.radians(+13.0), 4, 'X')
        mb_af.box((0.46, 0.024, 0.74), center=(0.0, 0.0, 0.0), m=F_leg, mat='paint-light')
    shed_objs.append(('aframe-open', mb_af, F_af))
    # 3. Four small high 4-pane horizontal vent slots near the east eaves (IMG_2058: s=12.20, 9.40, 4.95, -0.15 m, z=2.14 m)
    for s_vent in (12.20, 9.40, 4.95, -0.15):
        _add_vent_slot(mb, ax * s_vent + nn * (_o_east_at(s_vent) + 0.005) + Vector((0, 0, 2.14)), ene_out, 0.62, 0.22)
    # 4. Crisp Zaans-green vertical exterior pilasters dividing the east wall bays (IMG_2058: s=11.40, s=1.00 m; seated 4 mm atop +0.036 plinth, 5 mm off wall -> 0 coplanar!)
    for s_pil in (11.40, 1.00):
        p_pl = ax * s_pil + nn * (_o_east_at(s_pil) + 0.023)
        mb.beam(p_pl + Vector((0, 0, 0.040)), p_pl + Vector((0, 0, 2.34)), 0.14, 0.036, up=tuple(nn), mat='paint')
    # 5. North gable -> obj:window-shed-north-1..3 & obj:door-shed-north (seated 3 mm off piecewise north wall!)
    _fp_north_pts = sorted((Vector((*fp[k], 0)).dot(nn), Vector((*fp[k], 0))) for k in (8, 9, 10, 11, 0))
    def _p_north_exact(o_val):
        for (o0_n, p0_n), (o1_n, p1_n) in zip(_fp_north_pts, _fp_north_pts[1:]):
            if o0_n <= o_val <= o1_n:
                return p0_n.lerp(p1_n, (o_val - o0_n) / max(1e-6, o1_n - o0_n))
        return _fp_north_pts[0][1] if o_val < _fp_north_pts[0][0] else _fp_north_pts[-1][1]
    mb_o = MeshBuilder()
    p_nw1 = _p_north_exact(7.03) + n_out * 0.001 + Vector((0, 0, 2.24))
    _add_ext_window(mb_o, p_nw1, n_out, 0.90, 0.88)
    shed_objs.append(('window-shed-north-1', mb_o, frame(p_nw1 - Vector((0, 0, 0.44)), (0, 0, 1), x_hint=tuple(n_gable_tan))))
    mb_o = MeshBuilder()
    p_nd = _p_north_exact(5.19) + n_out * 0.001 + Vector((0, 0, 0.042))
    _add_ext_door(mb_o, p_nd, n_out, 0.94, 2.94 - 0.042, double=False)
    _add_zaans_shutter(mb_o, _p_north_exact(5.19) + n_out * 0.001 + Vector((0, 0, 2.26)), n_out, 0.94, 1.04, side=-1, gap=0.105)
    shed_objs.append(('door-shed-north', mb_o, frame(p_nd, (0, 0, 1), x_hint=tuple(n_gable_tan))))
    mb_o = MeshBuilder()
    p_nw2 = _p_north_exact(-3.03) + n_out * 0.001 + Vector((0, 0, 2.34))
    _add_ext_window(mb_o, p_nw2, n_out, 0.84, 0.86)
    shed_objs.append(('window-shed-north-2', mb_o, frame(p_nw2 - Vector((0, 0, 0.43)), (0, 0, 1), x_hint=tuple(n_gable_tan))))
    # Middle North gable 4x4 window between octagon & NW window (IMG_2058: o=-0.15, z=2.12, clear of part:base & north-2!) -> obj:window-shed-north-3
    mb_o = MeshBuilder()
    p_nw3 = _p_north_exact(-0.15) + n_out * 0.001 + Vector((0, 0, 2.12))
    _add_ext_window(mb_o, p_nw3, n_out, 0.86, 0.88)
    shed_objs.append(('window-shed-north-3', mb_o, frame(p_nw3 - Vector((0, 0, 0.44)), (0, 0, 1), x_hint=tuple(n_gable_tan))))
    # Interior North wall 4x4 window directly behind NE picket fence (z0+1.52): align to exact local fp[10]->fp[11] segment normal!
    mb_o = MeshBuilder()
    _n_seg10 = Vector((fp[11][0] - fp[10][0], fp[11][1] - fp[10][1], 0.0)).normalized()
    _n_out10 = Vector((-_n_seg10.y, _n_seg10.x, 0.0))
    if _n_out10.y < 0:
        _n_out10 = -_n_out10
    p_nws = _p_north_exact(+3.15) - _n_out10 * 0.102 + Vector((0, 0, z0 + 1.52))
    _add_ext_window(mb_o, p_nws, -_n_out10, 0.96, 0.96)
    shed_objs.append(('window-gf-north-scrollwork', mb_o, frame(p_nws - Vector((0, 0, 0.48)), (0, 0, 1), x_hint=tuple(-_n_seg10))))
    # Interior North wall upper 4-pane clerestory transom above wide NE north window (z0+2.30)
    mb_o = MeshBuilder()
    p_nwt = _p_north_exact(+7.25) - n_out * 0.101 + Vector((0, 0, z0 + 2.30))
    _add_vent_slot(mb_o, p_nwt, -n_out, 0.90, 0.24)
    shed_objs.append(('window-gf-north-transom', mb_o, frame(p_nwt - Vector((0, 0, 0.12)), (0, 0, 1), x_hint=tuple(-n_gable_tan))))
    # North gable Zaans-green bargeboards along east slope outside the mill octagon (flush-parallel to fp[8]->fp[0], clear of o=5.48 stage post!)
    for oa_b, ob_b in ((5.64, o_knee - 0.04), (o_knee + 0.04, o_e - 0.04)):
        pa_b = _p_north_at(oa_b) + n_out * 0.070
        pb_b = _p_north_at(ob_b) + n_out * 0.070
        za_b = roof_z(_p_north_at(oa_b) - n_out * 0.05) + 0.02
        zb_b = roof_z(_p_north_at(ob_b) - n_out * 0.05) + 0.02
        mb.beam(pa_b + Vector((0, 0, za_b)), pb_b + Vector((0, 0, zb_b)), 0.042, 0.18, up=(0, 0, 1), mat='paint')

    # --- WSW Kapperij interior architecture (verified on IMG_2053 ref_2053_kapperij.png) ---
    # Emitted at the END of part:shed so wp24c_uv slots 0..4 stay 100% invariant!
    # 1. Unified inside<->outside WSW through-wall windows -> obj:window-shed-wsw-1..3 (exact piecewise _o_west_at(s) so 0 clash & <= 4 mm!)
    _fp_west_so = sorted((Vector((*fp[k], 0)).dot(ax), Vector((*fp[k], 0)).dot(nn)) for k in (4, 5, 6, 7, 8))
    def _o_west_at(s_val):
        for (s0_w, o0_w), (s1_w, o1_w) in zip(_fp_west_so, _fp_west_so[1:]):
            if s0_w <= s_val <= s1_w:
                return lerp(o0_w, o1_w, (s_val - s0_w) / max(1e-6, s1_w - s0_w))
        return _fp_west_so[0][1] if s_val < _fp_west_so[0][0] else _fp_west_so[-1][1]
    for wi_w, (sw_a, sw_b, wz0_w, wz1_w, n_cols_w, n_rows_w, sash_mat, has_ext_shutter) in enumerate(wsw_win_specs, 1):
        mb_wsw = MeshBuilder()
        s_wc = 0.5 * (sw_a + sw_b)
        o_w_loc = _o_west_at(s_wc)
        wc_w = ax * s_wc + nn * (o_w_loc + 0.052) + Vector((0, 0, 0.5 * (wz0_w + wz1_w)))
        ww_s = (sw_b - sw_a) - 0.008
        wh_s = (wz1_w - wz0_w) - 0.005
        F_sw_w = Matrix((
            (ax.x, nn.x, 0.0, wc_w.x),
            (ax.y, nn.y, 0.0, wc_w.y),
            (0.0,  0.0,  1.0, wc_w.z),
            (0.0,  0.0,  0.0, 1.0),
        ))
        ft_sw = 0.045
        # R10 WSW teal-inside / white-outside split (IMG_2053 f1629 inside = Zaans teal-green 'paint'; ext-2068 outside wsw-2 = white 'paint-light' outer frame + green mullions!)
        in_sash_mat = 'paint'
        if sash_mat != in_sash_mat:
            # Two non-overlapping half-depth frame boxes (outer y=-0.015 white, inner y=+0.015 teal-green, 4 mm clean air gap -> 0/0/0 check_mesh!)
            for y_off, f_mat in ((-0.015, sash_mat), (+0.015, in_sash_mat)):
                for sz_f in (-1, 1):
                    mb_wsw.box((ww_s, 0.026, ft_sw), center=(0, y_off, sz_f * (wh_s * 0.5 - ft_sw * 0.5)), m=F_sw_w, mat=f_mat)
                for sx_f in (-1, 1):
                    mb_wsw.box((ft_sw, 0.026, wh_s - 2.0 * ft_sw - 0.008), center=(sx_f * (ww_s * 0.5 - ft_sw * 0.5), y_off, 0), m=F_sw_w, mat=f_mat)
        else:
            for sz_f in (-1, 1):
                mb_wsw.box((ww_s, 0.056, ft_sw), center=(0, 0, sz_f * (wh_s * 0.5 - ft_sw * 0.5)), m=F_sw_w, mat=sash_mat)
            for sx_f in (-1, 1):
                mb_wsw.box((ft_sw, 0.056, wh_s - 2.0 * ft_sw - 0.008), center=(sx_f * (ww_s * 0.5 - ft_sw * 0.5), 0, 0), m=F_sw_w, mat=sash_mat)
        inner_ww = ww_s - 2.0 * ft_sw
        inner_hw = wh_s - 2.0 * ft_sw
        bar_tw = 0.024
        v_xws = [-inner_ww * 0.5 + inner_ww * (c_i / n_cols_w) for c_i in range(1, n_cols_w)]
        for vx in v_xws:
            mb_wsw.box((bar_tw, 0.028, inner_hw - 0.010), center=(vx, 0.0, 0.0), m=F_sw_w, mat=in_sash_mat)
        x_edges_w = [-inner_ww * 0.5 + 0.004] + v_xws + [inner_ww * 0.5 - 0.004]
        for r_i in range(1, n_rows_w):
            hz = -inner_hw * 0.5 + inner_hw * (r_i / n_rows_w)
            for c_i in range(n_cols_w):
                xa_seg = x_edges_w[c_i] + (bar_tw * 0.5 + 0.004 if c_i > 0 else 0.0)
                xb_seg = x_edges_w[c_i + 1] - (bar_tw * 0.5 + 0.004 if c_i < n_cols_w - 1 else 0.0)
                if xb_seg > xa_seg + 0.02:
                    mb_wsw.box((xb_seg - xa_seg, 0.028, bar_tw), center=(0.5 * (xa_seg + xb_seg), 0.0, hz), m=F_sw_w, mat=in_sash_mat)
        # Right-hinged pale-green exterior shutter on Window #2 (open south/+ax along outer WSW face, 3 mm clear!)
        if has_ext_shutter:
            p_sh_w = ax * (sw_b + 0.04 + 0.24) + nn * (o_w - 0.016) + Vector((0, 0, 0.5 * (wz0_w + wz1_w)))
            F_sh_w = frame(p_sh_w, (0, 0, 1), x_hint=tuple(ax))
            mb_wsw.box((0.46, 0.026, wh_s + 0.04), center=(0.0, 0.0, 0.0), m=F_sh_w, mat='paint-weeg')
        # Deep recessed weathered-oak interior casing surround + thick header lintel + projecting sill (3 mm inside exact local inner wall!)
        wc_in = ax * s_wc + nn * (o_w_loc + 0.144) + Vector((0, 0, 0.5 * (wz0_w + wz1_w)))
        F_sw_in = Matrix((
            (ax.x, nn.x, 0.0, wc_in.x),
            (ax.y, nn.y, 0.0, wc_in.y),
            (0.0,  0.0,  1.0, wc_in.z),
            (0.0,  0.0,  0.0, 1.0),
        ))
        # Thick timber header lintel & protruding deep sill (trimmed clear of stud at s=-0.475!)
        mb_wsw.box((ww_s + 0.064, 0.082, 0.115), center=(0, 0, wh_s * 0.5 + 0.068), m=F_sw_in, mat='post-timber')
        mb_wsw.box((ww_s + 0.068, 0.096, 0.072), center=(0, 0.007, -wh_s * 0.5 - 0.044), m=F_sw_in, mat='post-timber')
        # Interior timber side jamb casings (strictly between sill & lintel, clear of adjacent wall posts)
        for sx_j in (-1, 1):
            mb_wsw.box((0.036, 0.074, wh_s + 0.004), center=(sx_j * (ww_s * 0.5 + 0.020), -0.003, 0.0), m=F_sw_in, mat='post-timber')
        # Small wooden window latch turn-peg seated squarely on inner face of near jamb (2 mm clear, 0 detached!)
        mb_wsw.box((0.034, 0.022, 0.024), center=(ww_s * 0.5 + 0.020, 0.047, 0.04), m=F_sw_in, mat='floor')
        shed_objs.append((f'window-shed-wsw-{wi_w}', mb_wsw, frame(wc_w - Vector((0, 0, 0.5 * wh_s)), (0, 0, 1), x_hint=tuple(ax))))

    # 2. Heavy vertical structural timber wall posts (o_w + 0.112..0.248, strictly south of north inner wall s=-3.728!),
    # wall plate & diagonal knee braces (only the real kapperij/center posts; NO fake wainscot rails or SW posts!)
    z_wplate = roof_z(ax * (-2.0) + nn * (o_w + 0.11)) - 0.090
    wsw_post_s = (-3.58, -1.96, -0.475, +1.05)
    for sp_w in wsw_post_s:
        p_wp = ax * sp_w + nn * (o_w + 0.180)
        pw_post = 0.114 if abs(sp_w + 0.475) < 0.02 else 0.136
        mb.beam(p_wp + Vector((0, 0, z0 + 0.008)), p_wp + Vector((0, 0, z_wplate - 0.070)),
                pw_post, 0.136, up=tuple(nn), mat='post-timber')
        # Diagonal knee brace (schoor) angling up from post inner face to bear cleanly 6 mm directly under its aligned roof rafter!
        p_kb0 = ax * sp_w + nn * (o_w + 0.254) + Vector((0, 0, z0 + 2.52))
        o_kb1 = o_w + 0.86
        z_kb1 = roof_z(ax * sp_w + nn * o_kb1) - 0.194
        mb.beam(p_kb0, ax * sp_w + nn * o_kb1 + Vector((0, 0, z_kb1)),
                0.094, 0.094, up=tuple(ax), mat='post-timber')
    # Continuous horizontal timber wall plate (muurplaat) above the kapperij WSW wall posts (s >= -3.66 -> 68 mm clear of north wall!)
    mb.beam(ax * (-3.66) + nn * (o_w + 0.178) + Vector((0, 0, z_wplate)),
            ax * (+1.25) + nn * (o_w + 0.178) + Vector((0, 0, z_wplate)),
            0.134, 0.134, up=(0, 0, 1), mat='post-timber')

    # 3. Sloping exposed pale-wood ceiling rafters (sporen) descending along WSW roof pitch (visible top-left of IMG_2053!):
    # Run cleanly from the WSW wall plate ALL THE WAY UP to bear against part:base octagon wall (zero mid-air cutoffs!),
    # aligned over all 4 wall posts & knee braces + intermediate bays!
    for s_raf in (-3.58, -3.04, -2.50, -1.96, -1.46, -0.97, -0.475, 0.03, 0.54, 1.05):
        o_ra0 = o_w + 0.249
        o_ra1 = ro - 0.12
        z_ra0 = roof_z(ax * s_raf + nn * o_ra0) - 0.062
        o_clear = o_ra0 + 0.05
        for k_rt in range(2500):          # in 2 mm steps: the sawn end (0.072 x 0.108) stays 6 mm off the mill's body
            o_try = lerp(o_ra0 + 0.05, ro - 0.05, k_rt / 2499.0)
            end = ax * s_raf + nn * o_try
            end.z = roof_z(end) - 0.062
            along = (end - (ax * s_raf + nn * o_ra0 + Vector((0, 0, z_ra0)))).normalized()
            side = along.cross(Vector((0, 0, 1))).normalized()
            deep = side.cross(along)
            if any(_in_body(end + side * a + deep * b, 0.006) for a in (-0.036, 0.036) for b in (-0.054, 0.054)):
                o_ra1 = o_clear
                break
            o_clear = o_try
        if o_ra1 > o_ra0 + 0.20:
            z_ra1 = roof_z(ax * s_raf + nn * o_ra1) - 0.062
            mb.beam(ax * s_raf + nn * o_ra0 + Vector((0, 0, z_ra0)),
                    ax * s_raf + nn * o_ra1 + Vector((0, 0, z_ra1)),
                    0.072, 0.108, up=(0, 0, 1), mat='floor')

    # 4. Low horizontal-plank wooden partition wall directly behind kapperij pole/shovel/barrel (2053 cloud + f1485/f1629/f1634!)
    #    Moved from s=-3.56 -> s=-2.62 (clears kapperij-shovel-1 tip s=-2.573 & pole s=-2.41!) flush to WSW inner lining (o_w + 0.115)!
    s_part = -2.62
    o_pa, o_pb = o_w + 0.115, -3.92
    z_part_lo = z0 + 0.008
    z_part_top = z0 + 1.92
    F_part = Matrix((
        (nn.x, ax.x, 0.0, (ax * s_part + nn * (0.5 * (o_pa + o_pb))).x),
        (nn.y, ax.y, 0.0, (ax * s_part + nn * (0.5 * (o_pa + o_pb))).y),
        (0.0,  0.0,  1.0, 0.5 * (z_part_lo + z_part_top)),
        (0.0,  0.0,  0.0, 1.0),
    ))
    mb.box((o_pb - o_pa, 0.044, z_part_top - z_part_lo), center=(0.0, 0.0, 0.0), m=F_part, mat='wall-interior')
    # Vertical oak end-post & horizontal cap rail framing the low partition (6 mm clear of plank panel)
    mb.beam(ax * s_part + nn * (o_pb + 0.056) + Vector((0, 0, z_part_lo)),
            ax * s_part + nn * (o_pb + 0.056) + Vector((0, 0, z_part_top + 0.04)),
            0.092, 0.092, up=tuple(ax), mat='post-timber')
    mb.beam(ax * s_part + nn * (o_pa - 0.01) + Vector((0, 0, z_part_top + 0.021)),
            ax * s_part + nn * (o_pb + 0.007) + Vector((0, 0, z_part_top + 0.021)),
            0.064, 0.036, up=(0, 0, 1), mat='post-timber')

    # 5. Toured ground-floor interior partition walls, doors & built-in cabinets. Everything on them is built AS READ on walk 2
    # (IMG_2053, its own coordinates) and moved as one piece into the model (mill/walk2_ground.py: walk 2 is 5.3 % short and turned
    # 4.11 deg). Only what comes from the model's shell (where a wall meets the shed's lining) is converted back first.
    e_ene_gf = Vector((math.cos(rot), math.sin(rot), 0.0))
    e_nnw_gf = Vector((-math.sin(rot), math.cos(rot), 0.0))
    z_gf_lo = z0 + 0.004
    z_gf_top = W2.shed_ceil(z0) - 0.010  # walk 2: 10 mm below the flat shed ceiling
    z_gf_seal = W2.height(z_gf_top, z0) + 0.004

    def _walk2_obj(cid, mb_w, F_w, extra=None):
        """Add a node built in walk-2 coordinates, moved into the model; `extra` is model-space geometry added to it."""
        mbm = MeshBuilder()
        mbm.merge(mb_w, W2.matrix(z0))
        if extra is not None:
            mbm.merge(extra)
        shed_objs.append((cid, mbm, W2.frame(F_w, z0)))

    def _walk2_seal(mb_u, p_a, p_b, n_in_w):
        """The upper seal over a walk-2 wall run: placed in the model, under its roof."""
        qa, qb = W2.point(p_a, z0), W2.point(p_b, z0)
        _add_gf_wall_upper_seal(mb_u, Vector((qa.x, qa.y, 0.0)), Vector((qb.x, qb.y, 0.0)), W2.direction(n_in_w), z_gf_seal)

    def _walk2_param(p_w, d_w, model_point, model_normal):
        """The parameter t at which the walk-2 line p_w + d_w * t, moved into the model, meets a model-space (shell) line."""
        a = W2.point(p_w, z0)
        d = W2.point(p_w + d_w, z0) - a
        return (model_point - a).dot(model_normal) / d.dot(model_normal)

    def _add_gf_wall_upper_seal(mb_u, p_a, p_b, n_in_u, z_lo_u, mat_u='wall-interior'):
        """Seal partition wall from z_lo_u up to 25 mm below sloping shed ceiling so no ray sees untoured south/east attic!"""
        # Split along p_a->p_b at roof slope breakpoints (ridge ro and east knee o_knee)
        oa_u, ob_u = p_a.dot(nn), p_b.dot(nn)
        ts_u = [0.0, 1.0]
        if abs(ob_u - oa_u) > 1e-4:
            for o_bp in (ro, o_knee):
                tv = (o_bp - oa_u) / (ob_u - oa_u)
                if 0.01 < tv < 0.99:
                    ts_u.append(tv)
        ts_u.sort()
        for t0_u, t1_u in zip(ts_u[:-1], ts_u[1:]):
            qa = p_a.lerp(p_b, t0_u)
            qb = p_a.lerp(p_b, t1_u)
            za_hi = min(z_shed_ceil - 0.008, roof_z(qa) - 0.025, roof_z(qa - n_in_u * 0.10) - 0.025)
            zb_hi = min(z_shed_ceil - 0.008, roof_z(qb) - 0.025, roof_z(qb - n_in_u * 0.10) - 0.025)
            if za_hi <= z_lo_u + 0.03 or zb_hi <= z_lo_u + 0.03:
                continue
            # Build closed 100 mm thick trapezoidal slab strictly behind inner face (0..-0.100 along n_in_u)
            ba0, bb0 = qa - n_in_u * 0.100, qb - n_in_u * 0.100
            # CCW from above: (qa, qb, bb0, ba0) -> check signed area
            ring_u = [(qa.x, qa.y), (qb.x, qb.y), (bb0.x, bb0.y), (ba0.x, ba0.y)]
            zs_hi = [za_hi, zb_hi, zb_hi, za_hi]
            if signed_area(ring_u) < 0:
                ring_u = list(reversed(ring_u))
                zs_hi = list(reversed(zs_hi))
            c_u = [(x, y, z_lo_u) for x, y in ring_u] + [(x, y, zh) for (x, y), zh in zip(ring_u, zs_hi)]
            mb_u.hexa(c_u, None, mat_u)

    # (a) South interior partition wall (b5f8b7a RANSAC 8,854 inliers, RMS 3.15 cm + smooth angled SE run to triangulated SE corner):
    #     - West/main run: v = -5.475 m from WSW inner lining (u = o_w + 0.115) east to u_s_bend = +1.80 m (beside PRIVÉ door/barrels)
    #     - Angled SE run: straight from (+1.80, -5.475) to exact f0689/f0695 triangulated SE corner (+5.92, -6.280)
    v_south_gf = -5.475
    v_south_se = -6.280
    u_s_bend, u_se_gf = +1.80, +5.92
    # the west end meets the WSW lining (a MODEL line): 15 mm off its inner face, along the shed's own axis (1 deg off the
    # octagon's, so the old u = o_w + 0.115 had left a 10 cm slot here)
    u_sw_gf = _walk2_param(e_nnw_gf * v_south_gf, e_ene_gf, nn * (o_w + 0.115), nn)
    p_s_mid = e_ene_gf * (0.5 * (u_sw_gf + u_s_bend)) + e_nnw_gf * v_south_gf
    F_south_gf = frame(p_s_mid, (0, 0, 1), x_hint=tuple(e_ene_gf))  # +X=ENE, +Y=NNW (inward), +Z=up (det=+1)
    mb_ws = MeshBuilder()
    L_s_gf = u_s_bend - u_sw_gf
    def _add_proj_wall_slab(mb_w, L_w, F_w, mat_w, u0=0.0, u1=1.0):
        """1:1 footage-projected interior wall slab (+Y inward front face mapped u0..u1 from +L/2 to -L/2, z=0.004..z_gf_top)."""
        if mat_w == 'proj-gf-east-partition':
            mat_w, v0, v1 = 'proj-gf-partitions', 0.50415, 0.99585
        elif mat_w == 'proj-gf-south-partition':
            mat_w, v0, v1 = 'proj-gf-partitions', 0.00415, 0.49585
        else:
            v0, v1 = 0.0, 1.0
        u0_a = 0.00415 + u0 * 0.9917
        u1_a = 0.00415 + u1 * 0.9917
        hL = 0.5 * L_w
        z0_w, z1_w = z_gf_lo, z_gf_top
        c_w = [(+hL, 0.0, z0_w), (-hL, 0.0, z0_w), (-hL, -0.100, z0_w), (+hL, -0.100, z0_w),
               (+hL, 0.0, z1_w), (-hL, 0.0, z1_w), (-hL, -0.100, z1_w), (+hL, -0.100, z1_w)]
        du_e = 0.03 * (u1_a - u0_a)
        dv_e = 0.03 * (v1 - v0)
        uvs_w = [
            [(u0_a, v0), (u0_a, v0 + dv_e), (u1_a, v0 + dv_e), (u1_a, v0)],
            [(u0_a, v1 - dv_e), (u1_a, v1 - dv_e), (u1_a, v1), (u0_a, v1)],
            [(u0_a, v0), (u1_a, v0), (u1_a, v1), (u0_a, v1)],
            [(u1_a - du_e, v0), (u1_a, v0), (u1_a, v1), (u1_a - du_e, v1)],
            [(u1_a, v0), (u0_a, v0), (u0_a, v1), (u1_a, v1)],
            [(u0_a, v0), (u0_a + du_e, v0), (u0_a + du_e, v1), (u0_a, v1)],
        ]
        mb_w.hexa(c_w, F_w, mat_w, uvs=uvs_w, raw_uvs=True)

    # Main west-to-center South plank wall (y = -0.100..0.000, inner face at y = 0.000; 1:1 projected atlas [0.35..1.0]!)
    _add_proj_wall_slab(mb_ws, L_s_gf, F_south_gf, 'proj-gf-south-partition', u0=0.35, u1=1.0)
    mb_ws_seal = MeshBuilder()
    _walk2_seal(mb_ws_seal, e_ene_gf * (u_sw_gf + 0.05) + e_nnw_gf * v_south_gf,
                e_ene_gf * (u_s_bend - 0.02) + e_nnw_gf * v_south_gf, e_nnw_gf)
    # Smooth angled SE South wall from (+1.80, -5.475) to (+5.92, -6.280) (carrying cogwheel & plinth; projected atlas [0.0..0.35]!)
    p_se_a = e_ene_gf * u_s_bend + e_nnw_gf * v_south_gf
    p_se_b = e_ene_gf * u_se_gf + e_nnw_gf * v_south_se
    t_se_s = (p_se_b - p_se_a).normalized()
    n_se_in = Vector((-t_se_s.y, t_se_s.x, 0.0)).normalized()
    # Trim start +18 mm along t_se_s to clear west segment cleanly without overlap
    p_se_a_tr = p_se_a + t_se_s * 0.018
    L_sse = (p_se_b - p_se_a_tr).length
    F_south_se = frame(0.5 * (p_se_a_tr + p_se_b), (0, 0, 1), x_hint=tuple(t_se_s))
    _add_proj_wall_slab(mb_ws, L_sse, F_south_se, 'proj-gf-south-partition', u0=0.0, u1=0.35)
    _walk2_seal(mb_ws_seal, p_se_a_tr + t_se_s * 0.02, p_se_b - t_se_s * 0.02, n_se_in)
    _walk2_obj('wall-gf-south-partition', mb_ws, F_south_gf, extra=mb_ws_seal)

    def _south_origin(u_val, z_val=None):
        return e_ene_gf * u_val + e_nnw_gf * v_south_gf + Vector((0, 0, z0 if z_val is None else z_val))

    # (b) East interior partition wall — Segment 1: NE TV wall (b5f8b7a RANSAC 679 inliers, RMS 3.12 cm, med 2.33 cm):
    #     em=(+5.571,+1.583), ang=103.79 deg; runs from s=-2.35 (cleanly behind EXIT column) north to North shed inner wall!
    em_e_gf = Vector((5.571, 1.583, 0.0))
    et_e_gf = Vector((math.cos(math.radians(103.79)), math.sin(math.radians(103.79)), 0.0)).normalized()  # points NNW along East wall
    # Exact algebraic intersection with North gable inner wall (_p_north_at(5.0) - n_out*0.100), trimmed 25 mm cleanly clear!
    p_n_in_ref = _p_north_at(5.0) - n_out * 0.100
    s_e_max = _walk2_param(em_e_gf, et_e_gf, p_n_in_ref, n_out) - 0.025 / W2.K
    s_e_min = -2.32
    p_e_mid = em_e_gf + et_e_gf * (0.5 * (s_e_min + s_e_max))
    F_east_gf = frame(p_e_mid, (0, 0, 1), x_hint=tuple(et_e_gf))  # +X=NNW (et), +Y=WSW (inward), +Z=up (det=+1)
    mb_we = MeshBuilder()
    L_e_gf = s_e_max - s_e_min
    s_e_c = 0.5 * (s_e_min + s_e_max)
    # Main horizontal plank partition wall slab (y = -0.100..0.000, inner face at y = 0.000; 1:1 projected atlas!)
    _add_proj_wall_slab(mb_we, L_e_gf, F_east_gf, 'proj-gf-east-partition', u0=0.0, u1=1.0)
    mb_we_seal = MeshBuilder()
    _walk2_seal(mb_we_seal, em_e_gf + et_e_gf * (s_e_min + 0.02),
                em_e_gf + et_e_gf * (s_e_max - 0.02), Vector((-et_e_gf.y, et_e_gf.x, 0.0)))
    # 3 numbered vertical timber battens (#2, #3, #4, edge-locked on b5f8b7a IMG_2053 f000751!)
    for s_bat in (3.35, 1.28, -0.45):
        if s_e_min + 0.10 < s_bat < s_e_max - 0.10:
            mb_we.box((0.110, 0.036, 2.300), center=(s_bat - s_e_c, +0.024, z0 + 1.160), m=F_east_gf, mat='post-timber')
    # Framed wall-mounted TV monitor between battens #2 and #3 (s=+1.96, z=z0+1.55..2.12)
    tv_s = 1.96 - s_e_c
    mb_we.box((0.92, 0.040, 0.58), center=(tv_s, +0.068, z0 + 1.84), m=F_east_gf, mat='wood-dark')
    mb_we.box((0.82, 0.008, 0.48), center=(tv_s, +0.094, z0 + 1.84), m=F_east_gf, mat='stage-door-blue')
    _walk2_obj('wall-gf-east-partition', mb_we, F_east_gf, extra=mb_we_seal)

    def _east_origin(s_val, z_val=None):
        return em_e_gf + et_e_gf * s_val + Vector((0, 0, z0 if z_val is None else z_val))

    # (b2) East interior partition wall — Segment 2: East Entry Alcove step-out return + East Alcove wall
    p_step_w = _east_origin(s_e_min, 0.0)
    u_step_w = p_step_w.dot(e_ene_gf)
    v_step = p_step_w.dot(e_nnw_gf)
    # Short ENE return wall from NE wall south end (+130 mm clear of East wall back slab) to East alcove outer corner
    u_ret_a, u_ret_b = u_step_w + 0.130, u_se_gf + 0.095
    p_ret_mid = e_ene_gf * (0.5 * (u_ret_a + u_ret_b)) + e_nnw_gf * v_step
    F_ret_gf = frame(p_ret_mid, (0, 0, 1), x_hint=tuple(-e_ene_gf))  # +X=WSW, +Y=SSE (inward into alcove), +Z=up (det=+1)
    mb_ea = MeshBuilder()
    mb_ea.box((u_ret_b - u_ret_a, 0.100, z_gf_top - z_gf_lo), center=(0.0, -0.050, 0.5 * (z_gf_top + z_gf_lo)), m=F_ret_gf, mat='wall-interior')
    mb_ea_seal = MeshBuilder()
    _walk2_seal(mb_ea_seal, e_ene_gf * (u_ret_a + 0.02) + e_nnw_gf * v_step,
                e_ene_gf * (u_ret_b - 0.02) + e_nnw_gf * v_step, -e_nnw_gf)
    # East Entry Alcove main wall at u = u_se_gf (+6.06 m), v = v_south_se + 0.015 .. v_step - 0.015, facing -e_ene_gf (WSW inward)
    v_ea_a, v_ea_b = v_south_se + 0.015, v_step - 0.015
    p_ea_mid = e_ene_gf * u_se_gf + e_nnw_gf * (0.5 * (v_ea_a + v_ea_b))
    F_ea_gf = frame(p_ea_mid, (0, 0, 1), x_hint=tuple(e_nnw_gf))  # +X=NNW, +Y=WSW (inward), +Z=up (det=+1)
    v_ea_c = 0.5 * (v_ea_a + v_ea_b)
    # Split cleanly at v=-4.44 (aligned with ENTREE right jamb) into apple-green SE bay (-6.265..-4.44) and timber wall (-4.44..v_step)
    v_grn_split = -4.44
    mb_ea.box((v_grn_split - v_ea_a - 0.004, 0.100, z_gf_top - z_gf_lo),
              center=(0.5 * (v_ea_a + v_grn_split) - v_ea_c, -0.050, 0.5 * (z_gf_top + z_gf_lo)), m=F_ea_gf, mat='paint-weeg')
    mb_ea.box((v_ea_b - v_grn_split - 0.004, 0.100, z_gf_top - z_gf_lo),
              center=(0.5 * (v_grn_split + v_ea_b) - v_ea_c, -0.050, 0.5 * (z_gf_top + z_gf_lo)), m=F_ea_gf, mat='wall-interior')
    _walk2_seal(mb_ea_seal, e_ene_gf * u_se_gf + e_nnw_gf * (v_ea_a + 0.02),
                e_ene_gf * u_se_gf + e_nnw_gf * (v_ea_b - 0.02), -e_ene_gf)
    _walk2_obj('wall-gf-east-alcove', mb_ea, F_ea_gf, extra=mb_ea_seal)

    def _add_gf_diamond_door(obj_id, F_door, w_d, h_d, mat_leaf, has_surround_green=False, has_prive_plaque=True):
        """Build a closed interior ground-floor plank door with recessed diamond glass cutout, PRIVÉ plaque & iron hardware."""
        mb_d = MeshBuilder()
        # Door leaf proud on inner wall face (y = +0.008..+0.036 -> <= 8 mm off wall & clean flush frame!)
        y_lf = +0.022
        mb_d.box((w_d, 0.028, h_d), center=(0.0, y_lf, 0.5 * h_d + 0.004), m=F_door, mat=mat_leaf)
        # Slim casing jambs & lintel framing the door leaf (+6 mm clear of leaf!)
        for sgn_j in (-1.0, 1.0):
            mb_d.box((0.046, 0.036, h_d + 0.02), center=(sgn_j * (w_d * 0.5 + 0.029), y_lf, 0.5 * h_d + 0.014), m=F_door, mat='post-timber')
        mb_d.box((w_d + 0.10, 0.036, 0.052), center=(0.0, y_lf, h_d + 0.052), m=F_door, mat='post-timber')
        # Diamond cutout window (rotated 45 deg around local Y!) + iron strap hinges, latch & PRIVÉ placard (Pass D!)
        F_dia = F_door @ translate((0.0, y_lf + 0.020, h_d * 0.72)) @ Matrix.Rotation(math.radians(45.0), 4, 'Y')
        mb_d.box((0.21, 0.010, 0.21), center=(0.0, 0.0, 0.0), m=F_dia, mat='wood-dark')
        mb_d.box((0.15, 0.006, 0.15), center=(0.0, +0.010, 0.0), m=F_dia, mat='window-glass')
        if has_prive_plaque:
            mb_d.box((0.16, 0.008, 0.07), center=(0.0, y_lf + 0.020, h_d * 0.56), m=F_door, mat='paint-light')
        for z_hg in (0.36, h_d - 0.36):
            mb_d.box((0.28, 0.008, 0.028), center=(-w_d * 0.5 + 0.16, y_lf + 0.020, z_hg), m=F_door, mat='iron')
        mb_d.box((0.10, 0.014, 0.022), center=(+w_d * 0.5 - 0.10, y_lf + 0.022, 0.96), m=F_door, mat='iron')
        _walk2_obj(obj_id, mb_d, F_door)

    # (c) East wall doors (exact pixel-solved on f0689/f0695/f0751/f0766!):
    #     - Bright apple-green PRIVÉ diamond door on NE TV wall (s=-1.91, w=0.72, h=1.92)
    #     - Full-height cream/frosted-glass ENTREE door on East Alcove wall u=+5.92 (v=-4.06, w=0.76, h=2.26)
    #     - Varnished brown PRIVÉ diamond door on East Alcove wall u=+5.92 inside apple-green bay (v=-5.62, w=0.66, h=2.06)
    F_d_grn = frame(_east_origin(-1.91), (0, 0, 1), x_hint=tuple(et_e_gf))
    _add_gf_diamond_door('door-gf-east-green-diamond', F_d_grn, 0.72, 1.92, 'paint-weeg', has_surround_green=False, has_prive_plaque=True)

    p_d_ent = e_ene_gf * u_se_gf + e_nnw_gf * (-4.06) + Vector((0, 0, z0))
    F_d_ent = frame(p_d_ent, (0, 0, 1), x_hint=tuple(e_nnw_gf))
    mb_ent = MeshBuilder()
    w_ent, h_ent = 0.76, 2.26
    # Full-height cream frosted-glass ENTREE door with slim outer stiles/rails (0-pixel locked on f0689/f0695, 3 mm off wall!)
    for sgn_e in (-1.0, 1.0):
        mb_ent.box((0.068, 0.036, h_ent), center=(sgn_e * (w_ent * 0.5 - 0.034), +0.021, 0.5 * h_ent + 0.004), m=F_d_ent, mat='wood-dark')
    mb_ent.box((w_ent - 0.144, 0.036, 0.10), center=(0.0, +0.021, 0.054), m=F_d_ent, mat='wood-dark')
    mb_ent.box((w_ent - 0.144, 0.036, 0.10), center=(0.0, +0.021, h_ent - 0.046), m=F_d_ent, mat='wood-dark')
    mb_ent.box((w_ent - 0.144, 0.014, h_ent - 0.22), center=(0.0, +0.013, 0.5 * h_ent + 0.004), m=F_d_ent, mat='paint-light')
    mb_ent.box((w_ent - 0.144, 0.006, h_ent - 0.22), center=(0.0, +0.029, 0.5 * h_ent + 0.004), m=F_d_ent, mat='window-glass')
    _walk2_obj('door-gf-east-entree-frosted', mb_ent, F_d_ent)

    # (d) NE wooden visitor bench standing in front of numbered TV wall (s=+0.68, d_in=1.25 m, edge-locked on IMG_2053 f000751!)
    F_bne = frame(_east_origin(+0.68) + Vector((-et_e_gf.y, et_e_gf.x, 0.0)) * 1.25, (0, 0, 1), x_hint=tuple(et_e_gf))
    mb_bne = MeshBuilder()
    mb_bne.box((1.85, 0.38, 0.042), center=(0.0, 0.0, 0.420), m=F_bne, mat='wood')
    for sx_b in (-0.78, +0.78):
        mb_bne.box((0.055, 0.34, 0.394), center=(sx_b, 0.0, 0.201), m=F_bne, mat='wood')
    mb_bne.box((1.496, 0.036, 0.080), center=(0.0, 0.0, 0.340), m=F_bne, mat='wood')
    _walk2_obj('bench-gf-ne-tv-wall', mb_bne, F_bne)

    # (e) NE corner 'Souvenirs shop / Exit' door on North shed inner wall back-to-back with obj:door-shed-north
    p_ne_door = _p_north_at(4.58) - n_out * 0.102 + Vector((0, 0, z0))  # +2 mm clear of North gable inner lining (0.100 m)!
    F_d_souv = frame(p_ne_door, (0, 0, 1), x_hint=tuple(-n_gable_tan))  # +X=-n_gable_tan, +Y=-n_out (inward), +Z=up (det=+1)
    mb_sv = MeshBuilder()
    mb_sv.box((0.90, 0.036, 2.02), center=(0.0, +0.022, 1.014), m=F_d_souv, mat='wood')
    for sgn_sv in (-1.0, 1.0):
        mb_sv.box((0.055, 0.044, 2.04), center=(sgn_sv * 0.484, +0.022, 1.024), m=F_d_souv, mat='post-timber')
    mb_sv.box((1.02, 0.044, 0.060), center=(0.0, +0.022, 2.078), m=F_d_souv, mat='post-timber')
    mb_sv.box((0.36, 0.008, 0.36), center=(+0.04, +0.048, 1.48), m=F_d_souv, mat='prop-apron-yellow')
    mb_sv.box((0.26, 0.008, 0.16), center=(+0.04, +0.048, 1.08), m=F_d_souv, mat='paint-light')
    shed_objs.append(('door-gf-ne-souvenir-exit', mb_sv, F_d_souv))

    # (e2) Short wooden picket fence directly beneath the North 4-circle window with white 'Exit' sign
    p_nfence = _p_north_at(3.15) - n_out * 0.24 + Vector((0, 0, z0))
    F_nfence = frame(p_nfence, (0, 0, 1), x_hint=tuple(-n_gable_tan))
    mb_nf = MeshBuilder()
    w_nf, h_nf = 1.24, 0.94
    for z_nr in (0.18, 0.74):
        mb_nf.box((w_nf, 0.026, 0.065), center=(0.0, -0.020, z_nr), m=F_nfence, mat='wood-dusted')
    for k_sl in range(9):
        x_sl = -0.56 + k_sl * 0.14
        mb_nf.box((0.088, 0.020, h_nf), center=(x_sl, +0.010, 0.5 * h_nf + 0.004), m=F_nfence, mat='wood-dusted')
    mb_nf.box((0.22, 0.008, 0.11), center=(-0.35, +0.028, 0.78), m=F_nfence, mat='paint-light')
    shed_objs.append(('fence-gf-ne-picket', mb_nf, F_nfence))

    # (f) Brown diamond PRIVÉ door on East Alcove wall + flush PRIVÉ door on South wall
    F_d_brn = frame(e_ene_gf * u_se_gf + e_nnw_gf * (-5.62) + Vector((0, 0, z0)), (0, 0, 1), x_hint=tuple(e_nnw_gf))
    _add_gf_diamond_door('door-gf-south-brown-diamond', F_d_brn, 0.66, 2.06, 'wood', has_surround_green=False, has_prive_plaque=True)

    F_d_prv = frame(_south_origin(+0.18), (0, 0, 1), x_hint=tuple(e_ene_gf))
    mb_prv = MeshBuilder()
    mb_prv.box((0.72, 0.016, 1.72), center=(0.0, +0.011, 0.864), m=F_d_prv, mat='wood-dark')
    mb_prv.box((0.24, 0.008, 0.10), center=(0.0, +0.027, 1.43), m=F_d_prv, mat='paint-light')
    F_plq = F_d_prv @ translate((-0.60, +0.009, 1.46)) @ Matrix.Rotation(math.radians(45.0), 4, 'Y')
    mb_prv.box((0.20, 0.012, 0.20), center=(0.0, 0.0, 0.0), m=F_plq, mat='wood-dusted')
    _walk2_obj('door-gf-south-prive', mb_prv, F_d_prv)

    # (g) South SE built-in plinth flush in SE corner under figurine against angled SE South wall
    p_pl_c = p_se_a.lerp(p_se_b, 0.875) + Vector((0, 0, z0))
    F_pl = frame(p_pl_c, (0, 0, 1), x_hint=tuple(t_se_s))
    mb_pl = MeshBuilder()
    mb_pl.box((0.62, 0.36, 0.85), center=(0.0, +0.190, 0.429), m=F_pl, mat='wall-interior')
    mb_pl.box((0.64, 0.38, 0.028), center=(0.0, +0.194, 0.870), m=F_pl, mat='wood')
    _walk2_obj('cabinet-gf-south-plinth-shelf', mb_pl, F_pl)

    # (h) South wall 3-bay illuminated glass display cabinet (u=-1.15..-3.45, z=0.75..1.92 m, d=0.30 m; pixel-locked on b5f8b7a f001057 & f001108!)
    F_c3 = frame(_south_origin(-2.30), (0, 0, 1), x_hint=tuple(e_ene_gf))
    mb_c3 = MeshBuilder()
    wc3, hc3, zc3 = 2.30, 1.17, 0.75
    # Dark oak carcass: top/bottom span y=0.024..0.324; vertical dividers strictly between top/bottom & clear of back/front glass!
    mb_c3.box((wc3, 0.300, 0.044), center=(0.0, 0.174, zc3 + 0.022), m=F_c3, mat='wood-dark')
    mb_c3.box((wc3, 0.300, 0.044), center=(0.0, 0.174, zc3 + hc3 - 0.022), m=F_c3, mat='wood-dark')
    c3_div_xs = (-wc3 * 0.5 + 0.022, -wc3 / 6.0, +wc3 / 6.0, +wc3 * 0.5 - 0.022)
    for x_st in c3_div_xs:
        mb_c3.box((0.040, 0.292, hc3 - 0.096), center=(x_st, 0.174, zc3 + hc3 * 0.5), m=F_c3, mat='wood-dark')
    # Warm golden lit backing (y=0.008..0.018 -> +6 mm clear of dividers!) + 2 interior glass shelves + 3 clear glass doors (strictly inside each bay!)
    mb_c3.box((wc3 - 0.104, 0.010, hc3 - 0.100), center=(0.0, 0.013, zc3 + hc3 * 0.5), m=F_c3, mat='lamp-glass')  # 8.5 mm off the carcass (x walk2's 1.053 stays under 10)
    for x_lo_b, x_hi_b in zip(c3_div_xs[:-1], c3_div_xs[1:]):
        bay_x = 0.5 * (x_lo_b + x_hi_b)
        bay_w = (x_hi_b - x_lo_b) - 0.056  # >= 8 mm clear of BOTH adjacent 40 mm stiles!
        for z_sh in (zc3 + 0.39, zc3 + 0.78):
            mb_c3.box((bay_w, 0.260, 0.010), center=(bay_x, 0.174, z_sh), m=F_c3, mat='window-glass')
        mb_c3.box((bay_w, 0.008, hc3 - 0.104), center=(bay_x, 0.330, zc3 + hc3 * 0.5), m=F_c3, mat='window-glass')
    _walk2_obj('cabinet-gf-south-3bay-lit', mb_c3, F_c3)

    # (i) South wall windmill scale-model acrylic display case on green/white shelf (u=-3.94..-4.50, z=1.12..1.78 m, b5f8b7a f001057!)
    F_wm = frame(_south_origin(-4.22), (0, 0, 1), x_hint=tuple(e_ene_gf))
    mb_wm = MeshBuilder()
    mb_wm.box((0.56, 0.44, 0.034), center=(0.0, 0.228, 1.120), m=F_wm, mat='paint-weeg')  # 8 mm off the wall
    mb_wm.box((0.56, 0.012, 0.036), center=(0.0, 0.460, 1.120), m=F_wm, mat='paint-light')
    mb_wm.box((0.50, 0.008, 0.62), center=(0.0, 0.436, 1.452), m=F_wm, mat='window-glass')
    for sx_w in (-0.246, +0.246):
        mb_wm.box((0.008, 0.38, 0.62), center=(sx_w, 0.238, 1.452), m=F_wm, mat='window-glass')
    mb_wm.box((0.50, 0.39, 0.008), center=(0.0, 0.240, 1.768), m=F_wm, mat='window-glass')
    _walk2_obj('display-case-gf-south-windmill-model', mb_wm, F_wm)

    # (j) Tall red-painted 2-door glass-fronted apothecary pigment-jar cabinet on SW West inner wall facing ENE down the South aisle
    #     (u=o_w+0.120, v=-5.25..-4.15, z=0..2.22 m; clear of SW garland window/post & pixel-locked on b5f8b7a IMG_2053 f001057!)
    p_red_c = e_ene_gf * (o_w + 0.120) + e_nnw_gf * (-4.70) + Vector((0, 0, z0))
    F_red = frame(p_red_c, (0, 0, 1), x_hint=tuple(-e_nnw_gf))  # +X=SSE, +Y=ENE (inward into room), +Z=up (det=+1)
    mb_rc = MeshBuilder()
    wrc, hrc = 1.10, 2.04
    # Red painted carcass: plinth/cornice y=0.052..0.412, dividers strictly between y=0.054..0.408 (clear of backing & glass!)
    mb_rc.box((wrc, 0.360, 0.080), center=(0.0, 0.232, 0.044), m=F_red, mat='paint-red')
    mb_rc.box((wrc + 0.04, 0.380, 0.060), center=(0.0, 0.232, hrc - 0.026), m=F_red, mat='paint-red')
    rc_div_xs = (-wrc * 0.5 + 0.024, 0.0, +wrc * 0.5 - 0.024)
    for x_sr in rc_div_xs:
        mb_rc.box((0.044, 0.352, hrc - 0.148), center=(x_sr, 0.232, 0.086 + (hrc - 0.148) * 0.5), m=F_red, mat='paint-red')
    # Warm lit backing (y=0.036..0.046 -> +8 mm clear of dividers!) + 5 wood shelves + 2 clear glass doors strictly inside each bay!
    mb_rc.box((wrc - 0.112, 0.010, hrc - 0.160), center=(0.0, 0.041, 0.088 + (hrc - 0.156) * 0.5), m=F_red, mat='lamp-glass')
    for x_lo_r, x_hi_r in zip(rc_div_xs[:-1], rc_div_xs[1:]):
        bay_x = 0.5 * (x_lo_r + x_hi_r)
        bw_r = (x_hi_r - x_lo_r) - 0.060  # >= 8 mm clear of BOTH adjacent 44 mm stiles!
        for k_sh in range(5):
            z_sh = 0.36 + k_sh * 0.33
            mb_rc.box((bw_r, 0.320, 0.018), center=(bay_x, 0.232, z_sh), m=F_red, mat='wood')
        mb_rc.box((bw_r, 0.008, hrc - 0.164), center=(bay_x, 0.422, 0.088 + (hrc - 0.164) * 0.5), m=F_red, mat='window-glass')
    # White "VERFMOLEN DE KAT" header pediment board above cornice
    mb_rc.box((wrc - 0.04, 0.024, 0.16), center=(0.0, 0.400, hrc + 0.088), m=F_red, mat='paint-light')
    shed_objs.append(('cabinet-gf-sw-red-apothecary', mb_rc, F_red))

    # Slim vertical oak backing battens on part:shed (floor-0 to 3.154 m flat ceiling, strictly clear of north door/window!)
    # supporting R11-verified prop-gf-north-ne-cabinets-and-signs flush <= 6 mm in place with 0 clashes!
    _z0_sh = floors['floor-0']
    _rot_sh = math.radians(V['octagon.rotation_deg'])
    _e_ene_sh = Vector((math.cos(_rot_sh), math.sin(_rot_sh), 0.0))
    _e_nnw_sh = Vector((-math.sin(_rot_sh), math.cos(_rot_sh), 0.0))
    def _npt_r11(u_v, d_i, z_v):
        return _e_ene_sh * u_v + _e_nnw_sh * (3.80 - d_i) + Vector((0.0, 0.0, z_v))
    # 3 vertical backing battens behind u=+4.65 (stops 6 mm below ne_top box!), u=+4.16 (green box), u=+3.66 (tall dark cabinet)
    for _u_bat, _d_back, _z_top in (
        (+4.65, 0.14 - 0.007 - 0.015, _z0_sh + 2.394),
        (+4.16, 0.22 - 0.080 - 0.015, z_shed_ceil - 0.006),
        (+3.66, 0.14 - 0.050 - 0.015, z_shed_ceil - 0.006),
    ):
        _p_bot = _npt_r11(_u_bat, _d_back, _z0_sh + 0.005)
        _p_top = _npt_r11(_u_bat, _d_back, _z_top)
        mb.beam(tuple(_p_bot), tuple(_p_top), 0.018, 0.018, up=tuple(_e_ene_sh), mat='post-timber')

    M.obj('shed', mb, Matrix.Identity(4), space='world',
          props=dict(dims=f"{(o_e - o_w):.2f} x {(s_hi - s_lo):.2f} m, ridge {ridge:.2f} m", confidence='measured'))
    for cid, cmb, cF in shed_objs:
        M.obj(cid, cmb, cF, parent='part:shed', space='world', prefix='obj:')

    # the down-stair's raked rails, built here because they stop where they would meet the shed too (mill/drive_down.py)
    mb_hr = MeshBuilder()
    down.rails(mb_hr)
    M.obj('stair-0-1-down-rails', mb_hr, frame(down.at(0.0, 0.0, down.z1), (0, 0, 1), x_hint=tuple(-down.down)),
          parent='part:stair-0-1', space='world', prefix='obj:')

    # drying shed: closed CCW solid walls, thick gables, thick roof slabs, and water-facing slatted chalk racks
    dfp = V['drying_shed.footprint']
    c4 = [Vector((*dfp[0], 0)), Vector((*dfp[2], 0)), Vector((*dfp[3], 0)), Vector((*dfp[5], 0))]
    if signed_area([(p.x, p.y) for p in c4]) < 0:
        c4 = list(reversed(c4))
    e01, e12 = c4[1] - c4[0], c4[2] - c4[1]
    mb = MeshBuilder()
    dz_e, dz_r = V['drying_shed.eaves_z'], V['drying_shed.ridge_z']
    if e01.length > e12.length:
        c4 = c4[1:] + c4[:1]
    g0 = (c4[0] + c4[1]) / 2
    g1 = (c4[2] + c4[3]) / 2
    d_long = (g1 - g0).normalized()
    mb.prism_polygon([(p.x, p.y) for p in c4], -0.014, dz_e - 0.004, mat='shed', caps=True)
    # Water-facing open-bay white chalk drying racks (1:1 planar UV seated 3 mm outside the WSW long wall)
    long_edges = [(c4[3], c4[0]), (c4[1], c4[2])]
    w_edge = min(long_edges, key=lambda pair: (pair[0].x + pair[1].x))
    ea_r, eb_r = w_edge[0], w_edge[1]
    ed_r = (eb_r - ea_r).normalized()
    out_r = Vector((ed_r.y, -ed_r.x, 0.0))
    if out_r.x > 0:
        ea_r, eb_r = eb_r, ea_r
        ed_r = -ed_r
        out_r = -out_r
    p0_r = ea_r.lerp(eb_r, 0.06) + out_r * 0.003
    p1_r = ea_r.lerp(eb_r, 0.94) + out_r * 0.003
    q0_r = p0_r + out_r * 0.032
    q1_r = p1_r + out_r * 0.032
    z_ra, z_rb = 0.14, dz_e - 0.16
    # CCW from above: (q0_r, q1_r, p1_r, p0_r) -> front face (0,1,5,4) faces out_r
    c_racks = [
        (q0_r.x, q0_r.y, z_ra), (q1_r.x, q1_r.y, z_ra), (p1_r.x, p1_r.y, z_ra), (p0_r.x, p0_r.y, z_ra),
        (q0_r.x, q0_r.y, z_rb), (q1_r.x, q1_r.y, z_rb), (p1_r.x, p1_r.y, z_rb), (p0_r.x, p0_r.y, z_rb),
    ]
    uvs_r = [
        [(0, 0), (0, 0.03), (1, 0.03), (1, 0)],
        [(0, 0.97), (1, 0.97), (1, 1), (0, 1)],
        [(0, 0), (1, 0), (1, 1), (0, 1)],  # front face (0,1,5,4): q0_r=(0,0), q1_r=(1,0), q1_r_top=(1,1), q0_r_top=(0,1)
        [(0.97, 0), (1, 0), (1, 1), (0.97, 1)],
        [(1, 0), (0, 0), (0, 1), (1, 1)],
        [(0, 0), (0.03, 0), (0.03, 1), (0, 1)],
    ]
    mb.hexa(c_racks, None, 'drying-racks', uvs=uvs_r, raw_uvs=True)
    # Closed 8 cm thick roof slopes with exact true-slope metric UVs (zero cos(pitch) pantile stretching!)
    for ea, eb in ((c4[0], c4[3]), (c4[1], c4[2])):
        bot_s = [(ea.x, ea.y, dz_e + 0.004), (eb.x, eb.y, dz_e + 0.004), (g1.x, g1.y, dz_r + 0.004), (g0.x, g0.y, dz_r + 0.004)]
        top_s = [(x, y, z + 0.08) for x, y, z in bot_s]
        L_eave = (eb - ea).length
        L_slope = (Vector(bot_s[3]) - Vector(bot_s[0])).length
        uv_ds = [(0.0, 0.0), (L_eave, 0.0), (L_eave, L_slope), (0.0, L_slope)]
        uvs_ds = [
            [uv_ds[k] for k in (0, 3, 2, 1)],
            [uv_ds[k] for k in (0, 1, 2, 3)],
            [(0.0, 0.0), (L_eave, 0.0), (L_eave, 0.08), (0.0, 0.08)],
            [(0.0, 0.0), (L_slope, 0.0), (L_slope, 0.08), (0.0, 0.08)],
            [(L_eave, 0.0), (0.0, 0.0), (0.0, 0.08), (L_eave, 0.08)],
            [(L_slope, 0.0), (0.0, 0.0), (0.0, 0.08), (L_slope, 0.08)],
        ]
        mb.hexa(bot_s + top_s, None, 'roof', uvs=uvs_ds)
    # Closed 10 cm thick gable triangles (extruded inward along +/- d_long) + Zaans-green gable bargeboards +
    # OPEN SOUTH GABLE WHITE CHALK DRYING RACKS facing IMG_2065 (with 3D slatted chalk trays & dark bay posts!)
    for pa, pb, gp, step_in in ((c4[0], c4[1], g0, d_long * 0.10), (c4[2], c4[3], g1, -d_long * 0.10)):
        v_g = [
            (pa.x, pa.y, dz_e - 0.002), (pb.x, pb.y, dz_e - 0.002), (gp.x, gp.y, dz_r - 0.006),
            (pa.x + step_in.x, pa.y + step_in.y, dz_e - 0.002),
            (pb.x + step_in.x, pb.y + step_in.y, dz_e - 0.002),
            (gp.x + step_in.x, gp.y + step_in.y, dz_r - 0.006),
        ]
        mb.add(v_g, [(0, 1, 2), (3, 5, 4), (0, 3, 4, 1), (1, 4, 5, 2), (2, 5, 3, 0)], None, 'shed')
        # Zaans-green gable bargeboards 5 cm proud of gable ends (visible on IMG_2065!)
        out_gb = (-step_in).normalized()
        for pe_b in (pa, pb):
            mb.beam(pe_b + out_gb * 0.045 + Vector((0, 0, dz_e + 0.03)),
                    gp + out_gb * 0.045 + Vector((0, 0, dz_r + 0.03)), 0.042, 0.14, up=(0, 0, 1), mat='paint')
        # South gable (facing IMG_2065 camera at y = -68.9): open bay filled with white chalk drying racks!
        if out_gb.y < -0.5:
            ea_s, eb_s = (pa, pb) if pa.x < pb.x else (pb, pa)
            p0_s = ea_s.lerp(eb_s, 0.05) + out_gb * 0.004
            p1_s = ea_s.lerp(eb_s, 0.95) + out_gb * 0.004
            q0_s, q1_s = p0_s + out_gb * 0.028, p1_s + out_gb * 0.028
            c_sracks = [
                (q0_s.x, q0_s.y, z_ra), (q1_s.x, q1_s.y, z_ra), (p1_s.x, p1_s.y, z_ra), (p0_s.x, p0_s.y, z_ra),
                (q0_s.x, q0_s.y, z_rb), (q1_s.x, q1_s.y, z_rb), (p1_s.x, p1_s.y, z_rb), (p0_s.x, p0_s.y, z_rb),
            ]
            mb.hexa(c_sracks, None, 'drying-racks', uvs=uvs_r, raw_uvs=True)
            # 3D white horizontal chalk-drying tray slats (4 tiers below gable beam per R12 2065/ext-2068 pick-sheet audit!) + dark vertical bay posts
            for z_sl in (0.48, 0.94, 1.40, 1.86):
                mb.beam(ea_s.lerp(eb_s, 0.04) + out_gb * 0.052 + Vector((0, 0, z_sl)),
                        ea_s.lerp(eb_s, 0.98) + out_gb * 0.052 + Vector((0, 0, z_sl)), 0.028, 0.11, up=(0, 0, 1), mat='paint-light')
            for f_post in (0.04, 0.36, 0.67, 0.98):
                pp_s = ea_s.lerp(eb_s, f_post) + out_gb * 0.092
                mb.beam(pp_s + Vector((0, 0, 0.006)), pp_s + Vector((0, 0, dz_e - 0.06)), 0.048, 0.048, up=tuple(out_gb), mat='wood-dark')
    M.obj('drying-shed', mb, Matrix.Identity(4), space='world',
          props=dict(dims=f"eaves {dz_e:.2f} m, ridge {dz_r:.2f} m (3D BAG)", confidence='measured'))

    # ------------------------------------------------------------------ site: ground with the dyke, water, dock, crane
    ext = V['site.ground_half_extent']
    gz = -0.05
    dx, dcz, pz = V['site.dyke_x'], V['site.dyke_crest_z'], V['site.polder_z']
    knots = [(-1e9, gz), (dx - 3.0, gz), (dx - 1.5, dcz), (dx + 1.5, dcz), (dx + 4.5, pz), (1e9, pz)]

    def ground_z(x):
        for (x0, z0), (x1, z1) in zip(knots, knots[1:]):
            if x0 <= x <= x1:
                return lerp(z0, z1, (x - x0) / (x1 - x0))
        return pz

    def clip_x(poly, lo, hi):
        for bound, keep_below in ((lo, False), (hi, True)):
            out = []
            for i in range(len(poly)):
                p, q = poly[i], poly[(i + 1) % len(poly)]
                pin = (p[0] <= bound) if keep_below else (p[0] >= bound)
                qin = (q[0] <= bound) if keep_below else (q[0] >= bound)
                if qin:
                    if not pin:
                        t = (bound - p[0]) / (q[0] - p[0])
                        out.append((bound, p[1] + t * (q[1] - p[1])))
                    out.append(q)
                elif pin:
                    t = (bound - p[0]) / (q[0] - p[0])
                    out.append((bound, p[1] + t * (q[1] - p[1])))
            poly = out
            if len(poly) < 3:
                return []
        return poly

    land = V.get('site.land_polygon') or ([(x, y) for x, y in V['site.bank_line']] + [(ext, ext), (ext, -ext)])
    if signed_area(land) < 0:
        land = list(reversed(land))
    # True surface arc-length along the dyke cross-section x -> exact metric UVs (0% stretch on embankments!)
    def _ground_s_x(x):
        s_acc = 0.0
        for (x0, z0), (x1, z1) in zip(knots, knots[1:]):
            if x <= x0:
                break
            xa = max(x0, -ext)
            xb = min(x, x1)
            if xb > xa:
                za = lerp(z0, z1, (xa - x0) / (x1 - x0)) if x1 > x0 else z0
                zb = lerp(z0, z1, (xb - x0) / (x1 - x0)) if x1 > x0 else z1
                s_acc += math.hypot(xb - xa, zb - za)
        return s_acc

    wz = V['site.water_z']
    sys.path.insert(0, os.path.join(HERE, 'surroundings'))
    import surroundings as SURR  # noqa: E402
    beschoeiing = SURR.generate_shore_beschoeiing(land, ground_z, wz)

    mb = MeshBuilder()
    xs = [k[0] for k in knots[1:-1]]
    for lo, hi in zip([-ext - 1] + xs, xs + [ext + 1]):
        is_path = (abs(lo - (dx - 1.5)) < 1e-4 and abs(hi - (dx + 1.5)) < 1e-4)
        # 4 mm separation kerb between Kalverringdijk dyke path crown and grass shoulders -> zero internal multi-mat overlap!
        lo_c = lo + 0.004 if is_path else lo
        hi_c = hi - 0.004 if is_path else hi
        band_poly = clip_x([tuple(p) for p in land], lo_c, hi_c)
        if len(band_poly) >= 3:
            if signed_area(band_poly) < 0:
                band_poly = list(reversed(band_poly))
            gmat = 'dyke-path' if is_path else 'ground'
            uv_band = [(_ground_s_x(x), y) for x, y in band_poly]
            mb.add([(x, y, ground_z(x)) for x, y in band_poly], [tuple(range(len(band_poly)))], None, gmat, uvs=[uv_band])
    # Inland / far-boundary vertical skirts stay on part:ground; waterfront edges become wet timber beschoeiing on part:quay!
    for verts_sk, uv_sk in beschoeiing['grass_skirt_quads']:
        mb.add(verts_sk, [(0, 1, 2, 3)], None, 'ground', uvs=[uv_sk])
    M.obj('ground', mb, Matrix.Identity(4), space='world',
          props=dict(dims=f"yard {gz:.2f} m, Kalverringdijk crown {dcz:.2f} m at x {dx:.0f} m, polder {pz:.2f} m",
                     confidence=M.conf('site.land_polygon', 'site.dyke_x') if 'site.land_polygon' in M.meta else 'measured'))
    mb = MeshBuilder()
    wx0, wx1 = -224.0, dx - 1.5
    wy0, wy1 = -224.0, 224.0
    nx_w, ny_w = 12, 16
    for iy in range(ny_w):
        ya = lerp(wy0, wy1, iy / ny_w)
        yb = lerp(wy0, wy1, (iy + 1) / ny_w)
        for ix in range(nx_w):
            xa = lerp(wx0, wx1, ix / nx_w)
            xb = lerp(wx0, wx1, (ix + 1) / nx_w)
            mb.add([(xa, ya, wz), (xb, ya, wz), (xb, yb, wz), (xa, yb, wz)], [(0, 1, 2, 3)], None, 'water')
    M.obj('water', mb, Matrix.Identity(4), space='world', props=dict(dims=f"level {wz:.2f} m, extent 224 m", confidence='estimated'))

    # Bank reed beds (WP-21d / R3 volumetric irregular clumps from blender/surroundings/surroundings.py,
    # 4 varied crossed alpha MASK cards per clump, exact metric UVs for [1.4, 1.6] tile division!)
    # Filter & seat cleanly above ground/water/sloped-beschoeiing apron and clear of mill-yard pilings/cap-beams!
    dcx_s, dcy_s = V['dock.centre']
    dsx_s, dsy_s = V['dock.size']
    dfp_s = V['drying_shed.footprint']

    def _pt_near_poly(px, py, poly_pts, pad):
        if point_in_polygon(Vector((px, py, 0.0)), poly_pts):
            return True
        for k_p in range(len(poly_pts)):
            x0p, y0p = poly_pts[k_p]
            x1p, y1p = poly_pts[(k_p + 1) % len(poly_pts)]
            dxp, dyp = x1p - x0p, y1p - y0p
            l2 = dxp * dxp + dyp * dyp
            t_p = max(0.0, min(1.0, ((px - x0p) * dxp + (py - y0p) * dyp) / max(l2, 1e-8)))
            if math.hypot(px - (x0p + dxp * t_p), py - (y0p + dyp * t_p)) < pad:
                return True
        return False

    def _pt_near_dock(px, py, pad):
        dv = Vector((px - dcx_s, py - dcy_s, 0.0))
        return abs(dv.dot(ax)) < dsx_s * 0.5 + pad and abs(dv.dot(nn)) < dsy_s * 0.5 + pad

    def _pt_near_building(px, py, pad):
        return _pt_near_poly(px, py, fp, pad) or _pt_near_poly(px, py, dfp_s, pad) or _pt_near_dock(px, py, pad)

    # Filter beschoeiing elements cleanly outside shed, drying-shed, and dock footprints (0 quay x floor-0/dock/drying-shed!)
    quay_timber_skirts = []
    for verts_ts, uvs_ts in beschoeiing['timber_skirt_quads']:
        # Sample 9 points along the top edge (v3 -> v2) to catch long segments crossing buildings or dock pilings!
        v_a, v_b = verts_ts[3], verts_ts[2]
        hits_dock = any(_pt_near_dock(lerp(v_a[0], v_b[0], k / 8.0), lerp(v_a[1], v_b[1], k / 8.0), 0.36) for k in range(9))
        if hits_dock:
            continue
        hits_bldg = any(
            _pt_near_poly(lerp(v_a[0], v_b[0], k / 8.0), lerp(v_a[1], v_b[1], k / 8.0), fp, 0.32)
            or _pt_near_poly(lerp(v_a[0], v_b[0], k / 8.0), lerp(v_a[1], v_b[1], k / 8.0), dfp_s, 0.32)
            for k in range(9)
        )
        if hits_bldg:
            # Under buildings keep skirt strictly below floor-0 (-0.080) & drying-shed (0.00)
            v_cl = [(vx, vy, min(vz, -0.095)) for (vx, vy, vz) in verts_ts]
            if max(v[2] for v in v_cl) - min(v[2] for v in v_cl) > 0.05:
                quay_timber_skirts.append((v_cl, uvs_ts))
        else:
            quay_timber_skirts.append((verts_ts, uvs_ts))
    quay_cap_beams = []
    for p0_cb, p1_cb, w_cb, h_cb in beschoeiing['cap_beams']:
        if any(_pt_near_building(lerp(p0_cb[0], p1_cb[0], k / 6.0), lerp(p0_cb[1], p1_cb[1], k / 6.0), 0.32) for k in range(7)):
            continue
        quay_cap_beams.append((p0_cb, p1_cb, w_cb, h_cb))
    quay_pilings = []
    for sz_pb, ctr_pb, yaw_pb in beschoeiing['piling_boxes']:
        if _pt_near_building(ctr_pb[0], ctr_pb[1], 0.36):
            continue
        quay_pilings.append((sz_pb, ctr_pb, yaw_pb))

    # Build 2D exclusion segments for quay timber skirts, cap beams & pilings so reed cards never cross part:quay!
    def _reed_hits_quay(cx, cy, rad):
        for (sz_pb, ctr_pb, _yaw) in quay_pilings:
            if math.hypot(cx - ctr_pb[0], cy - ctr_pb[1]) < rad + max(sz_pb[0], sz_pb[1]) * 0.75:
                return True
        for (p0_cb, p1_cb, w_cb, _h_cb) in quay_cap_beams:
            dx_c, dy_c = p1_cb[0] - p0_cb[0], p1_cb[1] - p0_cb[1]
            l2 = dx_c * dx_c + dy_c * dy_c
            t_c = max(0.0, min(1.0, ((cx - p0_cb[0]) * dx_c + (cy - p0_cb[1]) * dy_c) / max(l2, 1e-8)))
            if math.hypot(cx - (p0_cb[0] + dx_c * t_c), cy - (p0_cb[1] + dy_c * t_c)) < rad + w_cb * 0.6:
                return True
        for (verts_ts, _uvs_ts) in quay_timber_skirts:
            va, vb = verts_ts[3], verts_ts[2]
            dx_c, dy_c = vb[0] - va[0], vb[1] - va[1]
            l2 = dx_c * dx_c + dy_c * dy_c
            t_c = max(0.0, min(1.0, ((cx - va[0]) * dx_c + (cy - va[1]) * dy_c) / max(l2, 1e-8)))
            if math.hypot(cx - (va[0] + dx_c * t_c), cy - (va[1] + dy_c * t_c)) < rad + 0.14:
                return True
        return False

    def _clean_reeds(raw_pts):
        cleaned = []
        for (cx, cy, cz, w_r, h_r) in raw_pts:
            hw = 0.5 * w_r
            # Keep every reed clump strictly west of dyke slope (x <= dx - 3.05 - margin)
            max_rx = dx - 3.05 - (hw * 1.45 + 0.25)
            if cx > max_rx:
                cx = max_rx
            if _reed_hits_quay(cx, cy, hw * 1.45 + 0.35):
                if not _reed_hits_quay(cx - 0.85, cy, hw * 1.45 + 0.35) and not _pt_near_building(cx - 0.85, cy, hw * 1.2 + 0.22):
                    cx -= 0.85
                else:
                    continue
            if _pt_near_building(cx, cy, hw * 1.2 + 0.22):
                continue
            r_rad = hw * 1.15
            all_land = all(point_in_polygon(Vector((cx + sx, cy + sy, 0.0)), land) for sx in (-r_rad, r_rad) for sy in (-r_rad, r_rad))
            any_land = any(point_in_polygon(Vector((cx + sx, cy + sy, 0.0)), land) for sx in (-r_rad, r_rad) for sy in (-r_rad, r_rad))
            if all_land:
                z_safe = ground_z(cx) + 0.004
            elif not any_land:
                z_safe = wz + 0.004
            else:
                # Straddling bank edge -> shift slightly into water so cards sit cleanly 4 mm above water with 0 land clip!
                cx_w = cx - (r_rad + 0.25)
                if _reed_hits_quay(cx_w, cy, hw * 1.45 + 0.35) or _pt_near_building(cx_w, cy, hw * 1.2 + 0.22):
                    continue
                if any(point_in_polygon(Vector((cx_w + sx, cy + sy, 0.0)), land) for sx in (-r_rad, r_rad) for sy in (-r_rad, r_rad)):
                    continue
                cx = cx_w
                z_safe = wz + 0.004
            cleaned.append((cx, cy, z_safe, w_r, h_r))
        return cleaned

    south_pts_raw, north_pts_raw = SURR.generate_organic_reed_placements(V, ground_z)
    south_pts = _clean_reeds(south_pts_raw)
    north_pts = _clean_reeds(north_pts_raw)

    def _build_reeds_part(pid, placements, seed_val):
        mb_r = MeshBuilder()
        cards = SURR.generate_reed_clump_cards(placements, seed=seed_val, cards_per_clump=4, metric_uvs=True)
        for verts_c, uvs_c in cards:
            mb_r.add(verts_c, [(0, 1, 2, 3)], None, 'reeds', uvs=[uvs_c])
        M.obj(pid, mb_r, Matrix.Identity(4), space='world',
              props=dict(dims=f"{len(placements)} organic reed clumps, 4 varied crossed cards each", confidence='measured'))

    _build_reeds_part('reeds-south', south_pts, 20651)
    _build_reeds_part('reeds-north', north_pts, 20581)

    # Full 360-deg Zaanse Schans horizon skyline panorama (Release 7 — 4 distinct compass quadrants from the 4K footage:
    # 0=N De Zoeker [2065], 0.25=E Zaanse Schans village [2051], 0.50=S Zaan bridge/silos [2058], 0.75=W far-bank mills [2042]).
    mb_sky = MeshBuilder()
    rad_sky = 228.0
    segs_sky = 96
    z_sky_bot = wz + 0.02
    z_sky_top = 60.0
    az_off = 0.0
    u_rep = 1.0
    v_bot_sky, v_top_sky = 0.02, 0.96
    for ks in range(segs_sky):
        a0 = az_off + TAU * (ks / segs_sky)
        a1 = az_off + TAU * ((ks + 1) / segs_sky)
        x0s, y0s = rad_sky * math.sin(a0), rad_sky * math.cos(a0)
        x1s, y1s = rad_sky * math.sin(a1), rad_sky * math.cos(a1)
        u0s = (ks / segs_sky) * u_rep
        u1s = ((ks + 1) / segs_sky) * u_rep
        # Inward-facing quad: (bot0, top0, top1, bot1)
        mb_sky.add(
            [(x0s, y0s, z_sky_bot), (x0s, y0s, z_sky_top), (x1s, y1s, z_sky_top), (x1s, y1s, z_sky_bot)],
            [(0, 1, 2, 3)], None, 'skyline',
            uvs=[[(u0s, v_bot_sky), (u0s, v_top_sky), (u1s, v_top_sky), (u1s, v_bot_sky)]],
            raw_uvs=True,
        )
    sky_name = M.obj('skyline-backdrop', mb_sky, Matrix.Identity(4), space='world',
                     props=dict(dims=f"radius {rad_sky:.0f} m, horizon band z {z_sky_bot:.2f}..{z_sky_top:.1f} m", confidence='measured'))
    M.objs[sky_name].visible_shadow = False
    M.objs[sky_name].visible_diffuse = False
    # quays: stop 4 mm below raised floor-0 bottom (z0-0.084) & tucked 52 mm inside outer shed cladding so zero quay x shed/floor-0 clash!
    mb = MeshBuilder()
    mb.prism_polygon(fp_shed_inner, -1.05, z0 - 0.084, mat='quay-timber')
    mb.prism_polygon(V['drying_shed.footprint'], -1.05, -0.02, mat='quay-timber')
    # South gable waterfront timber boardwalk lip & row of pilings standing cleanly in front of south wall (clear of shed & dock)
    dcx, dcy = V['dock.centre']
    dsx, dsy = V['dock.size']
    dock_o = Vector((dcx, dcy, 0.0)).dot(nn)
    s_wharf = s_hi + 0.44
    for ow_p in (-4.72, -3.52, -2.32, -1.12, 0.08, 1.28, 2.48, 3.68, 4.88, 6.08, 7.28, 8.48, 9.68):
        if abs(ow_p - dock_o) < dsy * 0.5 + 0.25:
            continue
        p_pil = ax * (s_wharf + 0.34) + nn * ow_p
        mb.box((0.20, 0.20, 1.00), center=(p_pil.x, p_pil.y, -0.60), m=rot_z(brg), mat='quay-timber')
    # Horizontal timber wharf apron beam along the south piling line (20 mm above pilings, clear of dock & shed!)
    for oa_w, ob_w in ((o_w + 0.18, dock_o - dsy * 0.5 - 0.18), (dock_o + dsy * 0.5 + 0.18, o_e - 0.10)):
        if ob_w > oa_w + 0.3:
            mb.beam(ax * (s_wharf + 0.34) + nn * oa_w + Vector((0, 0, -0.02)),
                    ax * (s_wharf + 0.34) + nn * ob_w + Vector((0, 0, -0.02)), 0.72, 0.12, up=(0, 0, 1), mat='quay-timber')
    # Waterfront timber beschoeiing, deksloof cap beams & staggered vertical pilings from surroundings.py (R3!)
    for verts_ts, uvs_ts in quay_timber_skirts:
        mb.add(verts_ts, [(0, 1, 2, 3)], None, 'quay-timber', uvs=[uvs_ts])
    for p0_cb, p1_cb, w_cb, h_cb in quay_cap_beams:
        mb.beam(Vector(p0_cb), Vector(p1_cb), w_cb, h_cb, up=(0, 0, 1), mat='quay-timber')
    for sz_pb, ctr_pb, yaw_pb in quay_pilings:
        mb.box(sz_pb, center=(0, 0, 0), m=translate(ctr_pb) @ rot_z(yaw_pb), mat='quay-timber')
    M.obj('quay', mb, Matrix.Identity(4), space='world',
          props=dict(nl='beschoeiing', en='quay', what='Timber edging, waterfront beschoeiing pilings and platforms where the shed and the drying shed stand over the water.',
                     dims='footprints from 3D BAG + waterfront timber beschoeiing', confidence='estimated'))
    F_dock = Matrix((
        (ax.x, nn.x, 0.0, dcx),
        (ax.y, nn.y, 0.0, dcy),
        (0.0,  0.0,  1.0, 0.0),
        (0.0,  0.0,  0.0, 1.0),
    ))
    mb = MeshBuilder()
    # Final Release-11 Datum A dock deck top at +0.35 m (+0.88 m above -0.53 m water, 4-clip lock; pilings stop 4 mm below deck bottom +0.206 m!)
    mb.box((dsx, dsy, 0.14), center=(0.0, 0.0, 0.28), m=F_dock, mat='quay-timber')
    for x in (-dsx / 2 + 0.2, dsx / 2 - 0.2):
        for y in (-dsy / 2 + 0.4, -dsy / 6, dsy / 6, dsy / 2 - 0.4):
            mb.box((0.20, 0.20, 1.35), center=(x, y, 0.206 - 0.675), m=F_dock, mat='quay-timber')
    M.obj('dock', mb, Matrix.Identity(4), space='world', props=dict(dims=f"{dsx:.1f} x {dsy:.1f} m", confidence=M.conf('dock.centre', 'dock.size')))
    # Jib crane on the south wharf (overlay-locked to 4K IMG_2065): sits cleanly on +0.35 m dock (+0.354 m), jib top kept locked to 2065!
    # crane: south-dock white-and-green jib crane (IMG_2065 4-point features + ext-2068, R11):
    # - White horizontal base beam seated on +0.35 m dock (z=0.358..0.598 m)
    # - White vertical post shifted +0.20 m along jib (+18 cm E), base at z=0.604 m (+33 cm vs R10) to top z=2.80 m (-62 cm vs R10)
    # - Green jib beam lowered -60 cm (ch=2.72 m -> jib-L top 3.06 m, jib-tip-R top 3.30 m, clear of ext-2068 south wall light!)
    # - Hoist wheel kept at exact Datum-A height (z=1.704 m)
    mb = MeshBuilder()
    ch = V['dock.crane_height'] - 0.28
    cp = Vector((dcx, dcy, 0.354)) + nn * 0.25
    jdir = (nn * 0.85 + ax * 0.52).normalized()
    jperp = Vector((0, 0, 1)).cross(jdir)
    cp_post = cp + jdir * 0.20
    # White horizontal base beam sitting cleanly on +0.354 m dock (z = 0.358..0.598 m, clear of post & struts)
    mb.beam(cp - jdir * 0.30 + Vector((0, 0, 0.124)), cp + jdir * 1.15 + Vector((0, 0, 0.124)), 0.22, 0.24, up=(0, 0, 1), mat='paint-light')
    # White vertical crane post seated 6 mm above base beam (z = 0.604 .. 2.804 m, cleanly below jib underside!)
    mb.cylinder(0.18, 0.250, ch - 0.27, n=12, m=translate(cp_post), mat='paint-light')
    # Jib beam sits cleanly above post top (zero crane x crane clash) + rectified 'DE KAT' sign along south face (IMG_2065!)
    mb.beam(cp - jdir * 0.55 + Vector((0, 0, ch - 0.12)), cp + jdir * 2.10 + Vector((0, 0, ch + 0.12)), 0.16, 0.22, up=(0, 0, 1), mat='paint')
    # 'DE KAT' painted fascia board on south-facing side of crane jib (4 mm proud of 0.16 m beam!)
    n_jb = jperp if jperp.y < 0 else -jperp
    r_jb = Vector((-n_jb.y, n_jb.x, 0.0)).normalized()
    jb_c = cp + jdir * 0.55 + n_jb * 0.086 + Vector((0, 0, ch - 0.02))
    p0j, p1j = jb_c - r_jb * 0.68, jb_c + r_jb * 0.68
    q0j, q1j = p0j + n_jb * 0.020, p1j + n_jb * 0.020
    uvs_jb = [
        [(0, 0), (0, 0.03), (1, 0.03), (1, 0)],
        [(0, 0.97), (1, 0.97), (1, 1), (0, 1)],
        [(0, 0), (1, 0), (1, 1), (0, 1)],
        [(0.97, 0), (1, 0), (1, 1), (0.97, 1)],
        [(1, 0), (0, 0), (0, 1), (1, 1)],
        [(0, 0), (0.03, 0), (0.03, 1), (0, 1)],
    ]
    mb.hexa([
        (q0j.x, q0j.y, jb_c.z - 0.13), (q1j.x, q1j.y, jb_c.z - 0.13), (p1j.x, p1j.y, jb_c.z - 0.13), (p0j.x, p0j.y, jb_c.z - 0.13),
        (q0j.x, q0j.y, jb_c.z + 0.13), (q1j.x, q1j.y, jb_c.z + 0.13), (p1j.x, p1j.y, jb_c.z + 0.13), (p0j.x, p0j.y, jb_c.z + 0.13),
    ], None, 'dekat-sign', uvs=uvs_jb, raw_uvs=True)
    for frac, z_sb in ((0.55, 0.258), (0.90, 0.272)):
        mb.beam(cp_post + jdir * (0.28 + frac * 0.48) + Vector((0, 0, z_sb)),
                cp + jdir * (frac * 2.0) + Vector((0, 0, ch - 0.16)), 0.11, 0.13, mat='paint')
    wc = cp - jdir * 0.45 + jperp * 0.34 + Vector((0, 0, 1.35))
    # Horizontal iron axle & support arm tying the 8-spoke hoist wheel cleanly back to the vertical crane post (<= 6 mm!)
    mb.beam(cp_post + Vector((0, 0, 1.35)) - jdir * 0.180, wc - jperp * 0.34, 0.075, 0.075, up=(0, 0, 1), mat='paint')
    mb.cylinder(0.032, -0.298, -0.074, n=10, m=frame(wc, jperp, (0, 0, 1)), mat='iron')
    F_cw_crane = frame(wc, jperp, (0, 0, 1))
    mb.cylinder(0.45, -0.07, 0.07, n=16, m=F_cw_crane, mat='paint')
    for k in range(8):
        ang = TAU * k / 8
        mb.beam((0.451 * math.cos(ang), 0.451 * math.sin(ang), 0), (1.05 * math.cos(ang), 1.05 * math.sin(ang), 0), 0.05, 0.06, up=(0, 0, 1), m=F_cw_crane, mat='paint')
    M.obj('crane', mb, Matrix.Identity(4), space='world', props=dict(dims=f"{ch:.1f} m jib crane with 8-spoke wheel", confidence=M.conf('dock.crane_height')))


# ---------------------------------------------------------------------------------------------- main

def _clean_projected_texcoords(glb_path, strip_placeholder_uv1=True):
    """Per docs/contract.md: keep TEXCOORD_2 (grain UVs) ONLY on *-projected primitives so non-projected
    primitives sharing a Blender mesh (e.g. paint/iron on part:stage) never emit stray TEXCOORD_2.
    For the shipped grey GLB, also strip placeholder TEXCOORD_1 (the area bakes add real lightmap TEXCOORD_1);
    for the PBR bake-source GLB (mill.glb), keep TEXCOORD_1 so Blender imports UV layers in exact [0, 1, 2] order."""
    import struct
    raw = open(glb_path, 'rb').read()
    magic, ver, _ = struct.unpack_from('<III', raw, 0)
    if magic != 0x46546C67:
        return
    jlen, jtype = struct.unpack_from('<II', raw, 12)
    doc = json.loads(raw[20:20 + jlen].decode('utf-8'))
    rest = raw[20 + jlen:]
    mats = doc.get('materials', [])
    changed = False
    for mesh in doc.get('meshes', []):
        for prim in mesh.get('primitives', []):
            attrs = prim.get('attributes', {})
            mi = prim.get('material')
            mat_id = ''
            if mi is not None and mi < len(mats):
                lib = (mats[mi].get('extras') or {}).get('library') or {}
                mat_id = str(lib.get('material') or '')
            is_proj = mat_id.endswith('-projected')
            if not is_proj:
                if 'TEXCOORD_2' in attrs:
                    del attrs['TEXCOORD_2']
                    changed = True
                if 'TEXCOORD_1' in attrs:
                    del attrs['TEXCOORD_1']
                    changed = True
            elif strip_placeholder_uv1 and 'TEXCOORD_1' in attrs:
                del attrs['TEXCOORD_1']
                changed = True
    for nd in doc.get('nodes', []):
        nm = nd.get('name', '')
        if '__cloth:' in nm:
            nd['name'] = 'cloth:' + nm.split('__cloth:', 1)[1]
            changed = True
    if not changed:
        return
    jbytes = json.dumps(doc, separators=(',', ':')).encode('utf-8')
    pad = (-len(jbytes)) % 4
    jbytes += b' ' * pad
    total = 12 + 8 + len(jbytes) + len(rest)
    out = struct.pack('<III', magic, ver, total) + struct.pack('<II', len(jbytes), jtype) + jbytes + rest
    with open(glb_path, 'wb') as f:
        f.write(out)


def main():
    a = parse_args()
    with open(a.dims) as f:
        full = json.load(f)['dims']
    with open(DRIVE) as f:
        drive = json.load(f)
    V = {k: v['value'] for k, v in full.items()}
    for kv in a.set:
        k, _, val = kv.partition('=')
        if k not in V:
            sys.exit(f'--set: unknown dimension {k}')
        V[k] = json.loads(val)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.unit_settings.system = 'METRIC'
    sc.unit_settings.scale_length = 1.0
    M, layout = build(V, full, drive, mat_mode=a.materials, tex_res=a.tex_res)
    bpy.context.view_layer.update()
    # Enforce single-sided backface culling on every closed solid material (including materials created in prop/sail modules);
    # ONLY genuine two-sided single-sheet cards (sailcloth, reed cards, skyline backdrop) export doubleSided=true!
    for _m in bpy.data.materials:
        _mn = _m.name.lower()
        _is_sheet = (
            any(_k in _mn for _k in ('sail', 'reeds', 'skyline'))
            and 'lattice' not in _mn
            and 'rope' not in _mn
        )
        _m.use_backface_culling = not _is_sheet
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=a.out, export_format='GLB', export_yup=True, export_extras=True, export_apply=False,
        export_cameras=False, export_lights=False, export_animations=False, export_skins=False, export_morph=False,
        use_selection=False, export_materials='EXPORT', export_texcoords=True, export_normals=True,
        export_image_format='NONE',
        export_attributes=False, export_draco_mesh_compression_enable=False)
    _clean_projected_texcoords(a.out, strip_placeholder_uv1=(a.materials != 'pbr'))
    blend = a.out[:-4] + '.blend'
    bpy.ops.wm.save_as_mainfile(filepath=blend, compress=True)
    report = dict(out=a.out, blend=blend, triangles=M.tris, nodes=len(M.order),
                  parts=[n for n in M.order if n.startswith('part:')], anchors=[n for n in M.order if n.startswith('anchor:')],
                  layout={k: ([round(x, 4) for x in v] if isinstance(v, list) and v and isinstance(v[0], float) else
                              (round(v, 4) if isinstance(v, float) else v)) for k, v in layout.items()})
    with open(a.out[:-4] + '.report.json', 'w') as f:
        json.dump(report, f, indent=1)
    print(f"BUILT {a.out}: {M.tris} triangles, {len(M.order)} nodes")


if __name__ == '__main__':
    main()

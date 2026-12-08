"""Render Phase 4 PBR hero stills & side-by-side gate stills from mill.blend (Cycles Metal GPU).

Run headless through gpu.py (--kind stills):
    blender -b --factory-startup -P blender/render_hero.py -- blender/out/mill.blend --out-dir review/model \
        [--cameras blender/out/match_cameras.json] [--only name1,name2]
"""
import json
import math
import os
import sys

import bpy
from mathutils import Matrix, Vector

argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
BLEND = argv[0]
OUT = os.path.abspath(argv[argv.index('--out-dir') + 1]) if '--out-dir' in argv else None
ONLY = set(argv[argv.index('--only') + 1].split(',')) if '--only' in argv else None
CAM_JSON = os.path.abspath(argv[argv.index('--cameras') + 1]) if '--cameras' in argv else None
if not OUT or not OUT.rstrip('/').endswith(os.path.join('review', 'model')):
    sys.exit('refusing: --out-dir must be review/model')
os.makedirs(OUT, exist_ok=True)

bpy.ops.wm.open_mainfile(filepath=BLEND)
sc = bpy.context.scene
sc.render.engine = 'CYCLES'
sc.cycles.samples = 48
sc.cycles.use_adaptive_sampling = True
sc.cycles.adaptive_threshold = 0.025
sc.cycles.use_denoising = True
sc.cycles.max_bounces = 6
sc.cycles.diffuse_bounces = 3
sc.cycles.glossy_bounces = 3

used_gpu = False
try:
    prefs = bpy.context.preferences.addons['cycles'].preferences
    prefs.compute_device_type = 'METAL'
    prefs.get_devices()
    for d in prefs.devices:
        d.use = (d.type == 'METAL')
        if d.use:
            used_gpu = True
    if used_gpu:
        sc.cycles.device = 'GPU'
except Exception:
    sc.cycles.device = 'CPU'
print(f"Hero Cycles device: {'METAL GPU' if used_gpu else 'CPU'}")

sc.view_settings.view_transform = 'AgX'
try:
    sc.view_settings.look = 'AgX - Base Contrast'
except Exception:
    pass
sc.view_settings.exposure = 0.0
sc.render.resolution_x, sc.render.resolution_y = 1440, 960
sc.render.image_settings.file_format = 'PNG'

# Soft overcast Dutch daylight world
world = bpy.data.worlds.new('hero_world')
try:
    world.use_nodes = True
except AttributeError:
    pass
bg = world.node_tree.nodes.get('Background')
if bg:
    bg.inputs['Color'].default_value = (0.72, 0.76, 0.80, 1.0)
    bg.inputs['Strength'].default_value = 1.15
sc.world = world

# Key + fill area lights for crisp mechanical shading
def add_light(name, ltype, loc, rot_target, energy, color=(1.0, 0.96, 0.90), size=2.5):
    ld = bpy.data.lights.new(name, type=ltype)
    ld.energy = energy
    ld.color = color
    if ltype == 'AREA':
        ld.size = size
    elif ltype == 'SUN':
        ld.angle = 0.45
    lo = bpy.data.objects.new(name, ld)
    sc.collection.objects.link(lo)
    lo.location = Vector(loc)
    lo.rotation_euler = (Vector(rot_target) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
    return lo

sun = add_light('sun', 'SUN', (20, -25, 35), (0, 0, 8), 2.2, color=(0.98, 0.98, 1.0))
key_drive = add_light('key_drive', 'AREA', (-2.4, -3.2, 7.6), (0.0, 0.0, 5.5), 420.0, color=(1.0, 0.91, 0.78), size=2.2)
fill_drive = add_light('fill_drive', 'AREA', (3.0, 1.5, 5.5), (0.0, 0.0, 5.5), 200.0, color=(0.86, 0.91, 0.98), size=2.5)
key_cap = add_light('key_cap', 'AREA', (-1.8, -3.0, 17.8), (0.4, 0.0, 16.5), 360.0, color=(1.0, 0.93, 0.82), size=2.0)

def set_lights(mode):
    if mode == 'interior':
        sun.hide_render = False
        sun.data.energy = 1.6
        key_drive.hide_render = False
        fill_drive.hide_render = False
        key_cap.hide_render = True
        if bg:
            bg.inputs['Color'].default_value = (0.62, 0.60, 0.56, 1.0)
            bg.inputs['Strength'].default_value = 0.65
    elif mode == 'cap':
        sun.hide_render = False
        sun.data.energy = 1.8
        key_drive.hide_render = True
        fill_drive.hide_render = True
        key_cap.hide_render = False
        if bg:
            bg.inputs['Color'].default_value = (0.72, 0.76, 0.80, 1.0)
            bg.inputs['Strength'].default_value = 0.85
    else:  # exterior overcast Dutch daylight (no interior lamp bleed!)
        sun.hide_render = False
        sun.data.energy = 1.4
        key_drive.hide_render = True
        fill_drive.hide_render = True
        key_cap.hide_render = True
        if bg:
            bg.inputs['Color'].default_value = (0.76, 0.79, 0.83, 1.0)
            bg.inputs['Strength'].default_value = 1.15

cam = bpy.data.objects.new('hero_cam', bpy.data.cameras.new('hero_cam'))
sc.collection.objects.link(cam)
sc.camera = cam

objs = [o for o in bpy.data.objects if o.type == 'MESH']
SHELL = {'part:shed', 'part:base', 'part:thatch', 'part:weeg', 'part:stage', 'part:cap', 'part:drying-shed', 'part:red-room', 'part:quay'}
SITE = {'part:ground', 'part:water', 'part:dock', 'part:crane'}
CAP_TREE = set()
for o in bpy.data.objects:
    p = o
    while p is not None:
        if p.name == 'part:cap':
            CAP_TREE.add(o.name)
            break
        p = p.parent

def show(pred):
    for o in objs:
        o.hide_render = not pred(o.name)

def shoot(name, loc, target, lens=35.0, res=(1440, 960)):
    if ONLY and name not in ONLY:
        return
    sc.render.resolution_x, sc.render.resolution_y = res
    cam.data.sensor_width = 36.0
    cam.data.sensor_fit = 'HORIZONTAL'
    cam.location = Vector(loc)
    cam.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
    cam.data.lens = lens
    cam.data.clip_start = 0.05
    cam.data.clip_end = 500.0
    sc.render.filepath = os.path.join(OUT, name + '.png')
    bpy.ops.render.render(write_still=True)
    print('HERO', sc.render.filepath)

def shoot_ypr(name, pos, ypr, f_mm, res=(1440, 1080)):
    if ONLY and name not in ONLY:
        return
    yaw_deg, pitch_deg, roll_deg = ypr
    yb, pt, rl = math.radians(yaw_deg), math.radians(pitch_deg), math.radians(roll_deg)
    fwd = Vector((math.sin(yb) * math.cos(pt), math.cos(yb) * math.cos(pt), math.sin(pt))).normalized()
    right0 = fwd.cross(Vector((0.0, 0.0, 1.0))).normalized()
    up0 = right0.cross(fwd).normalized()
    c, s = math.cos(rl), math.sin(rl)
    right = c * right0 + s * up0
    up = -s * right0 + c * up0
    M = Matrix((
        (right.x, up.x, -fwd.x, pos[0]),
        (right.y, up.y, -fwd.y, pos[1]),
        (right.z, up.z, -fwd.z, pos[2]),
        (0.0,     0.0,   0.0,   1.0),
    ))
    sc.render.resolution_x, sc.render.resolution_y = res
    cam.data.sensor_width = 36.0
    cam.data.sensor_fit = 'HORIZONTAL'
    cam.matrix_world = M
    cam.data.lens = f_mm
    cam.data.clip_start = 0.1
    cam.data.clip_end = 800.0
    sc.render.filepath = os.path.join(OUT, name + '.png')
    bpy.ops.render.render(write_still=True)
    print('HERO', sc.render.filepath)

# 1. Lantern + both keyed 80-cog stone wheels close-up (like Commons schijfloop steenwielen)
set_lights('interior')
show(lambda n: n not in SHELL and n not in SITE and n not in ('part:floor-2', 'part:floor-0'))
shoot('hero-lantern-stone-wheels', (-1.65, -2.15, 6.75), (-0.15, -0.25, 5.85), 34)

# 2. Lower wallower + keyed 47-cog cam wheel + iron-banded camshaft close-up
shoot('hero-lower-wallower-cam', (2.35, -0.55, 5.05), (0.55, 0.15, 4.95), 36)

# 3. Drive-floor gate still matched to IMG_2037 (top-right frame: cam wheel bottom-left,
#    lower wallower + lantern center, chalk-dusted oak stone wheel + diagonal braces upper-right)
show(lambda n: n not in SITE and n not in ('part:shed', 'part:drying-shed', 'part:thatch', 'part:weeg', 'part:stage', 'part:cap', 'part:red-room', 'part:quay', 'part:floor-2'))
key_drive.location = Vector((2.6, -2.0, 5.8))
key_drive.data.energy = 340.0
fill_drive.location = Vector((-2.2, 2.2, 6.2))
fill_drive.data.energy = 240.0
shoot('render-drive-2037', (2.45, -0.85, 4.82), (-0.15, 0.35, 5.65), 24, res=(1440, 810))

# 4. Cap brake wheel (65 keyed face cogs + splice plates) + wallower (32 cogs + wedges) close-up
set_lights('cap')
show(lambda n: (n in CAP_TREE and n not in ('part:cap', 'part:brake-blocks', 'part:brake-lever', 'part:cap-frame', 'part:tail')
                and not n.startswith('part:sail')) or n in ('part:wallower', 'part:upright-shaft'))
shoot('hero-brake-wallower', (-1.15, -2.45, 16.35), (0.45, 0.0, 16.45), 32)

# 5. Exterior PBR mill from south-west across the Zaan (rest pose, pure overcast daylight)
set_lights('exterior')
show(lambda n: True)
shoot('hero-exterior-pbr', (-26, -34, 6.5), (0.0, -2.0, 9.0), 32)

# 6. Exterior gate still matched to IMG_2065 (exact solved camera + cap/sail pose)
if CAM_JSON and os.path.isfile(CAM_JSON):
    with open(CAM_JSON) as f:
        cams = json.load(f)
    if '2065' in cams:
        c2065 = cams['2065']
        cap_ob = bpy.data.objects.get('part:cap')
        ws_ob = bpy.data.objects.get('part:windshaft')
        if cap_ob is not None:
            cap_ob.rotation_euler = (0.0, 0.0, math.radians(c2065['cap_yaw_deg']))
        if ws_ob is not None:
            ws_ob.matrix_basis = ws_ob.matrix_basis @ Matrix.Rotation(math.radians(c2065['sail_roll_deg']), 4, 'Z')
        bpy.context.view_layer.update()
        shoot_ypr('render-exterior-2065', c2065['pos'], c2065['ypr'], c2065['f_mm'], res=(1440, 1080))

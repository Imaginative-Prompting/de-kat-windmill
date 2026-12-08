"""Review stills of the grey mill, rendered from the exported GLB (what the app gets). Headless, through the GPU queue:

    blender -b --factory-startup -P blender/render_stills.py -- blender/out/mill-grey.glb --out-dir review/model [--only name,...]

Views: the outside from three sides (matching the photos' viewpoints), each floor with the shell hidden, the cap with its
roof off, the whole drive train, and the meshing points close up.
"""
import math
import os
import sys

import bpy
from mathutils import Vector

argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
GLB = argv[0]
OUT = os.path.abspath(argv[argv.index('--out-dir') + 1]) if '--out-dir' in argv else None
ONLY = set(argv[argv.index('--only') + 1].split(',')) if '--only' in argv else None
if not OUT or not OUT.rstrip('/').endswith(os.path.join('review', 'model')):
    sys.exit('refusing: --out-dir must be the review/model folder')
os.makedirs(OUT, exist_ok=True)

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=GLB)
sc = bpy.context.scene
sc.render.engine = 'BLENDER_WORKBENCH'
sh = sc.display.shading
sh.light = 'STUDIO'
sh.color_type = 'MATERIAL'
sh.show_cavity = True
sh.cavity_type = 'BOTH'
sh.show_shadows = True
sh.shadow_intensity = 0.35
sc.display.light_direction = (0.45, -0.35, 0.82)
world = bpy.data.worlds.new('w')
world.color = (0.80, 0.83, 0.86)
sc.world = world
sc.render.resolution_x, sc.render.resolution_y = 1600, 1000
sc.render.image_settings.file_format = 'PNG'
sc.view_settings.view_transform = 'Standard'

cam = bpy.data.objects.new('cam', bpy.data.cameras.new('cam'))
sc.collection.objects.link(cam)
sc.camera = cam
bpy.context.view_layer.update()

objs = [o for o in bpy.data.objects if o.type == 'MESH']


def bbox_z(o):
    zs = [(o.matrix_world @ Vector(c)).z for c in o.bound_box]
    return min(zs), max(zs)


ZB = {o.name: bbox_z(o) for o in objs}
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


def band(z0, z1, extra_hide=()):
    def pred(n):
        if n in SHELL or n in SITE or n in extra_hide:
            return False
        lo, hi = ZB[n]
        return hi > z0 and lo < z1
    return pred


def shoot(name, loc, target, lens=28.0, clip=0.1):
    if ONLY and name not in ONLY:
        return
    cam.location = Vector(loc)
    d = Vector(target) - Vector(loc)
    cam.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()
    cam.data.lens = lens
    cam.data.clip_start = clip
    cam.data.clip_end = 600
    sc.render.filepath = os.path.join(OUT, name + '.png')
    bpy.ops.render.render(write_still=True)
    print('STILL', sc.render.filepath)


ALL = lambda n: True  # noqa: E731
show(ALL)
shoot('exterior-water-side', (-36, -18, 3.5), (0, 0, 10), 24)
shoot('exterior-dyke-nne-like-IMG_2058', (20, 50, 1.6), (0, 0, 9.5), 26)
shoot('exterior-south-like-IMG_2065', (13, -70, 1.5), (0, 0, 9.5), 40)
shoot('exterior-aerial', (-26, -34, 34), (0, -3, 6), 26)
show(band(-0.5, 3.25))
shoot('floor-0-ground-floor', (-7.5, -9.5, 8.0), (0.3, 0.2, 0.6), 22)
show(band(3.55, 6.6, extra_hide=('part:floor-0',)))
shoot('floor-1-drive-floor', (-6.0, -7.5, 9.5), (0.3, 0.0, 4.6), 22)
show(band(6.95, 9.9, extra_hide=('part:floor-0', 'part:floor-1')))
shoot('floor-2-stage-floor', (-5.0, -6.0, 12.0), (0, 0, 7.3), 22)
show(band(10.3, 15.0, extra_hide=('part:floor-0', 'part:floor-1', 'part:floor-2')))
shoot('floors-3-4-upper', (-4.5, -5.5, 17.5), (0, 0, 11.8), 22)
show(lambda n: (n in CAP_TREE and n != 'part:cap' and not n.startswith('part:sail')) or n in ('part:curb', 'part:upright-shaft', 'part:wallower'))
shoot('cap-inside-roof-off', (-4.0, -6.0, 20.5), (0.5, 0, 17.0), 24)
show(lambda n: n not in SHELL and n not in SITE and not n.startswith('part:floor') and not n.startswith('part:stair')
     and not n.startswith('part:ladder'))
shoot('drive-train-whole', (-17, -21, 12), (0.5, 0, 9.5), 30)
show(lambda n: n not in SHELL and n not in SITE and n != 'part:floor-2' and n != 'part:floor-0')
shoot('mesh-lantern-stone-wheels', (-1.8, -2.6, 6.6), (0.0, 0.0, 5.75), 30)
shoot('mesh-lower-wallower-cam-wheel', (2.6, -0.2, 4.7), (0.43, 0.19, 5.05), 32)
show(lambda n: (n in CAP_TREE and n not in ('part:cap', 'part:brake-blocks', 'part:brake-lever', 'part:cap-frame', 'part:tail')
                and not n.startswith('part:sail')) or n in ('part:wallower', 'part:upright-shaft'))
shoot('mesh-brake-wheel-wallower', (-1.2, -2.6, 15.4), (0.55, 0, 16.0), 30)
show(lambda n: n not in SHELL and n not in SITE and n not in ('part:floor-1', 'part:floor-2', 'part:floor-3'))
shoot('runners-and-kapperij', (5.5, -6.0, 4.6), (0.3, 0.3, 1.2), 24)

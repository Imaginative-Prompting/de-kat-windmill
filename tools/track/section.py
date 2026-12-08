"""Horizontal sections through the project GLB, the registered sparse cloud and camera path."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from decode import ROOT, TRACK

sys.path.insert(0, str(TRACK / "lib"))
import trimesh


def section(scene, z):
    segments = []
    for node in scene.graph.nodes_geometry:
        matrix, key = scene.graph[node]
        mesh = scene.geometry[key]
        # glTF y-up corresponds to model +Z; glTF +Z is model south.
        corners = trimesh.transform_points(mesh.bounding_box.vertices, matrix)
        if corners[:,1].min() >= z or corners[:,1].max() <= z:
            continue
        lines = trimesh.intersections.mesh_plane(mesh,
            plane_normal=matrix[:3,:3].T @ [0.,1.,0.],
            plane_origin=(np.linalg.inv(matrix) @ [0.,z,0.,1.])[:3])
        if len(lines):
            vertices = trimesh.transform_points(lines.reshape(-1,3), matrix)
            segments.extend((vertices[:,[0,2]] * [1,-1]).reshape(-1,2,2))
    return np.array(segments)


def draw_plan(clip, xyz, rows, glb=None, output=None):
    glb = Path(glb or ROOT / "blender/out/mill.glb")
    scene = trimesh.load_scene(glb, process=False, skip_materials=True)
    layers = [(0., "Ground floor")] if clip=="2053" else [(3.7, "Drive floor"), (7.1, "Stage")]
    n = len(layers)
    size, margin, header = 940, 70, 113
    canvas = Image.new("RGB", (n*size, size+header+45), "white")
    draw = ImageDraw.Draw(canvas)
    font = lambda s: ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", s)
    draw.text((30,18), f"IMG_{clip}   |   Walk and model section", font=font(32), fill="#172126")
    draw.text((32,65), "Blue: reconstructed surfaces     Orange: camera path     Grey: model section",
              fill="#1b2d39",font=font(21))
    pose = [(r["frame"],np.asarray(r["pos"]),r["model_id"]) for r in rows if r.get("pos") and r.get("reliable",True)]
    for j,(z,label) in enumerate(layers):
        x0 = size*j
        half = 9 if clip=="2053" else 12
        pts = xyz[(xyz[:,2] >= z+.2) & (xyz[:,2] <= z+2.)]
        def pixels(xy):
            return (xy * [1,-1]) * ((size-2*margin)/(2*half)) + [x0+size/2,header+size/2]
        draw.text((x0+margin,header-10), f"{label}    |    cloud Z {z+.2:.1f}–{z+2:.1f} m    |    model Z {z+1.1:.1f} m",
                  font=font(20), fill="#172126")
        for v in range(-half,half+1):
            for a,b in [([v,-half],[v,half]),([-half,v],[half,v])]:
                draw.line([tuple(pixels(np.array(a))),tuple(pixels(np.array(b)))], fill="#e8edef")
            if v%2==0:
                xx,yy = pixels(np.array([v,-half]))
                draw.text((xx-8,yy+9),str(v),font=font(15),fill="#475a64")
                xx,yy = pixels(np.array([-half,v]))
                draw.text((xx-34,yy-8),str(v),font=font(15),fill="#475a64")
        # Clip to the panel (context meshes and remote backprojections can extend far beyond it).
        for seg in section(scene, z+1.1):
            if np.abs(seg).max() < half:
                draw.line(list(map(tuple,pixels(seg))), fill="#8b8e91",width=2)
        pts = pts[(np.abs(pts[:,:2]) < half).all(axis=1)]
        draw.point(list(map(tuple,pixels(pts[:,:2]))), fill="#0072b2")
        for (f,p,m),(g,q,o) in zip(pose,pose[1:]):
            if g-f>1 or m!=o or max(abs(p[2]-z-1.5),abs(q[2]-z-1.5))>2.15 or np.abs([p[:2],q[:2]]).max()>=half:
                continue
            draw.line(list(map(tuple,pixels(np.array([p[:2],q[:2]])))), fill="#d55e00", width=3)
        draw.text((x0+size//2-35,header+size-margin+37), "East (m)", font=font(17),fill="#33444c")
        draw.text((x0+8,header+22), "N ↑", font=font(19), fill="#33444c")
    dest = ROOT/f"review/audit/{clip}-track-plan.png"
    dest.parent.mkdir(exist_ok=True,parents=True)
    canvas.save(output or dest)
    return dict(path=str(dest.relative_to(ROOT)), model_glb=str(glb.relative_to(ROOT)),
                glb_sha256=sha256(glb.read_bytes()).hexdigest())

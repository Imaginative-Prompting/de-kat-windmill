"""Queue via gpu.py. Project verified source observations onto local UVs of the unchanged runner-area GLB."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import bpy
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(HERE))
from runner_uv import assign, samples, TARGETS, GROUP, LAYER


def support(polygons, holes, size):
    """Conservative photo masks. A pixel must lie at least two annotation pixels inside the trace."""
    w,h=size
    yy,xx=np.mgrid[:h,:w]+.5
    def polygon(poly):
        hit=np.zeros((h,w),bool)
        for (x,y),(a,b) in zip(poly,poly[1:]+poly[:1]):
            if y!=b:
                hit ^= ((y>yy)!=(b>yy)) & (xx<(a-x)*(yy-y)/(b-y)+x)
        return hit
    mask=np.zeros((h,w),bool)
    for p in polygons: mask |= polygon(p)
    for p in holes: mask &= ~polygon(p)
    for _ in range(2):
        mask &= (np.roll(mask,1,0)&np.roll(mask,-1,0)&np.roll(mask,1,1)&np.roll(mask,-1,1))
    mask[[0,-1],:]=False
    mask[:,[0,-1]]=False
    return mask


def world_tree(cached, eye, R, K, w, h):
    """Build a first-hit BVH including indoor and outdoor occluders that intersect the view."""
    verts=[]; faces=[]; names=[]; offset=0
    for obj,points,triangles in cached:
        matrix=np.array(obj.matrix_world)
        world=points@matrix[:3,:3].T+matrix[:3,3]
        q=(world-eye)@R.T
        # Conservative plane tests: keep triangles spanning any view/near boundary.
        nx=q[:,0]*K[0,0]+q[:,2]*K[0,2]
        ny=q[:,1]*K[1,1]+q[:,2]*K[1,2]
        good=np.ones(len(triangles),bool)
        for signed in (q[:,2]-.005,nx,w*q[:,2]-nx,ny,h*q[:,2]-ny):
            good &= ~(signed[triangles]<0).all(axis=1)
        tri=triangles[good]
        if not len(tri): continue
        ids,idx=np.unique(tri,return_inverse=True)
        verts.extend(world[ids].tolist())
        faces.extend((offset+idx.reshape(-1,3)).tolist())
        names.extend([obj.name]*len(tri))
        offset+=len(ids)
    return BVHTree.FromPolygons(verts,faces,all_triangles=True), names


def rotation(vec):
    theta=float(np.linalg.norm(vec))
    return np.array(Matrix.Rotation(theta,3,Vector(vec).normalized())) if theta else np.eye(3)


def camera_samples(obj, name, texels, f, K, frame_size, trace, traces_size, bvh, names, directory):
    idx,local,normals,groups=texels
    mx=np.array(obj.matrix_world)
    world=local@mx[:3,:3].T+mx[:3,3]
    world_n=normals@np.linalg.inv(mx[:3,:3])
    world_n/=np.linalg.norm(world_n,axis=1)[:,None]
    R=rotation(f["rvec"]); t=np.array(f["tvec"])
    eye=-R.T@t
    ray=world-eye
    distance=np.linalg.norm(ray,axis=1)
    cosine=np.einsum("ij,ij->i",world_n,-ray)/distance
    cam=world@R.T+t
    near=cam[:,2]>.005
    pix=(cam@K.T)[:,:2]/np.where(near,cam[:,2],1)[:,None]
    is_runner=name.startswith("runner-")
    if is_runner:
        centre=np.array(f["faceCentrePx"])
        pix=centre+(pix-(centre-np.array(f["faceShiftPx"])))@np.array(f["faceLinear"]).T
    xy=np.floor(pix*traces_size/frame_size).astype(np.int64)
    w,h=traces_size
    ok=(near & (cosine>.13) & (xy[:,0]>=0) & (xy[:,0]<w) & (xy[:,1]>=0) & (xy[:,1]<h))
    candidates=np.flatnonzero(ok)
    if name == "bed-n":
        chart_masks = {
            "bedTop": ["bed-top"],
            "bedWall": ["bed-wall"],
            "curb": ["curb-top", "curb-outer", "curb-inner"],
        }
    else:
        key = "face" if is_runner else {"base":"posts", "floor-0":"floor"}[name]
        chart_masks = {key: ["runner-face" if is_runner else key]}
    accepted = np.zeros(len(candidates), bool)
    for key, charts in chart_masks.items():
        holes = trace["faceHoles"] if key == "face" else []
        mask = support(trace[key], holes, traces_size)
        accepted |= (np.isin(groups[candidates], [GROUP[g] for g in charts]) &
                     mask[xy[candidates,1], xy[candidates,0]])
    candidates = candidates[accepted]
    visible=[]
    source=Vector(eye)
    for i in candidates:
        target=Vector(world[i])
        point,_,face,_=bvh.ray_cast(source,target-source,float(distance[i]+.002))
        if point is not None and names[face]==obj.name and (point-target).length_squared<.002**2:
            visible.append(i)
    seen=np.asarray(visible,dtype=int)
    np.savez_compressed(directory/f"{name}-{f['frame']}.npz",idx=idx[seen].astype(np.int32),
        uv=pix[seen].astype(np.float32),weight=(cosine[seen]**2*f["sharpness"]).astype(np.float32),
        group=groups[seen])
    print(f"{name}, frame {f['frame']}: {len(seen)} visible of {len(candidates)} photo-supported texels",flush=True)
    return len(seen)


def run(args):
    digest=hashlib.sha256(args.glb.read_bytes()).hexdigest()
    motion=json.loads((args.frames/"motion.json").read_text())
    cameras=json.loads((args.frames/"cameras.json").read_text())
    traces=json.loads((ROOT/"tools/projection/runner_surfaces.json").read_text())
    K=np.array(cameras["K"])
    dims={k:v["value"] for k,v in json.loads((ROOT/"blender/dimensions.json").read_text())["dims"].items()}
    args.out.mkdir(parents=True,exist_ok=True)
    cache=args.out/"observations";cache.mkdir(exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(args.glb.resolve()))
    bpy.context.view_layer.update()
    scene=bpy.context.scene
    parts={name:bpy.data.objects["part:"+name] for name in TARGETS}
    spindle=bpy.data.objects["part:spindle-n"]
    spin_basis=spindle.matrix_basis.copy()
    wheels={n:parts[f"runner-n-{n}"] for n in (1,2)}
    wheel_basis={n:o.matrix_basis.copy() for n,o in wheels.items()}
    pivot=spindle.matrix_world.translation
    delta=wheels[2].matrix_world.translation-pivot
    rest_bearing=math.degrees(math.atan2(delta.x,delta.y))
    angles=np.radians(dims["octagon.rotation_deg"]+22.5+45*np.arange(8))
    corners=dims["octagon.base_flat_r"]/math.cos(math.pi/8)*np.column_stack((np.cos(angles),np.sin(angles)))
    geometry=dict(centre=np.array(pivot[:2]), runner_r=dims["runners.n"]["diameter"]/2, corners=corners,
        post_top=dims["octagon.stage_z"], bed=(dims["beds.top_z"],dims["beds.diameter"]/2,
        *dims["beds.curb"],dims["beds.thickness"]))
    meshes=[]
    for obj in scene.objects:
        if obj.type!="MESH" or obj.hide_render: continue
        mesh=obj.data; mesh.calc_loop_triangles()
        points=np.array([tuple(v.co) for v in mesh.vertices])
        triangles=np.array([tuple(t.vertices) for t in mesh.loop_triangles],dtype=np.int32)
        if len(triangles): meshes.append((obj,points,triangles))
    maps={}
    for name,obj in parts.items():
        points,uv,groups=assign(obj,name,geometry)
        maps[name]=samples(obj.data,points,uv,groups,args.size)
        # Companion UV transfer keyed to this source mesh. Includes the original per-loop vertex positions for validation.
        np.savez_compressed(args.out/(name+"-uv.npz"),uv=uv,
            loopVertices=np.array([l.vertex_index for l in obj.data.loops],np.int32),
            vertexPositions=points.astype(np.float32))
        print(f"chart {name}: {len(maps[name][0])} addressable texels",flush=True)
    # Save before posing; all original geometry, materials, pivots and UV0 are retained.
    bpy.context.preferences.filepaths.save_version=0
    bpy.ops.wm.save_as_mainfile(filepath=str((args.out/"runner-uv.blend").resolve()),copy=True,compress=True)
    counts={}
    for f in motion:
        stamp=time.monotonic()
        spindle.matrix_basis=spin_basis@Matrix.Rotation(math.radians(f["runner_n2_bearing_deg"]-rest_bearing),4,"Z")
        for n,wheel in wheels.items():
            roll=f["rollDeg"] if n==f["runner"] else 0.0
            wheel.matrix_basis=wheel_basis[n]@Matrix.Rotation(math.radians(roll),4,"Z")
        bpy.context.view_layer.update()
        R=rotation(f["rvec"]);eye=-R.T@f["tvec"]
        frame_size=np.array([cameras["width"],cameras["height"]])
        bvh,names=world_tree(meshes,eye,R,K,*frame_size)
        counts[f["frame"]]={}
        for name,obj in parts.items():
            if name.startswith("runner-") and not name.endswith(str(f["runner"])): continue
            counts[f["frame"]][name]=camera_samples(obj,name,maps[name],f,K,frame_size,
                traces["frames"][str(f["frame"])],np.array(traces["size"]),bvh,names,cache)
        print("elapsed seconds",round(time.monotonic()-stamp,1),flush=True)
    manifest={"sourceGlb":str(args.glb),"sourceSha256":digest,"uvLayer":LAYER,"size":args.size,
        "frames":motion,"samples":counts,"groups":GROUP,"targets":list(TARGETS),
        "addressableTexels":{k:len(v[0]) for k,v in maps.items()}}
    (args.out/"geometry.json").write_text(json.dumps(manifest,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--glb",type=Path,default=ROOT/"blender/out/mill.glb")
    p.add_argument("--frames",type=Path,default=ROOT/"local/projection/2036")
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--size",type=int,default=1024)
    run(p.parse_args(sys.argv[sys.argv.index("--")+1:]))

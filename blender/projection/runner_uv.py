"""Object-space projection charts on the source GLB. UV0 stays available for tiled material detail."""
import math

import numpy as np

LAYER = "UVMap_Footage"
TARGETS = ("runner-n-1", "runner-n-2", "bed-n", "base", "floor-0")
GROUP = {"runner-face":1,"bed-top":2,"bed-wall":3,"pedestal":4,"curb-top":5,"curb-outer":6,
         "curb-inner":7,"posts":8,"floor":9}


def wall_uv(xy, z, low, high, band):
    angles = np.arctan2(xy[:, 1], xy[:, 0])/(2*math.pi)
    angles %= 1
    if np.ptp(angles) > .5:
        angles[angles < .5] += 1
    return np.column_stack((.012 + .976*angles, band[0] + (z-low)/(high-low)*(band[1]-band[0])))


def chart(name, local, world, normal, material, g):
    xy = world[:,:2] - g["centre"]
    z = world[:,2]
    if name.startswith("runner-"):
        # Blender imports the runner's outward axle as local +Z, with +X up at rest.
        is_face = (("granite" in material or "proj_runner" in material or "runner-n-face" in material) and "rim" not in material)
        if not is_face or normal[2] < .995:
            return None
        return "runner-face", .5 + .475*local[:,[1,0]]/g["runner_r"]
    if name == "floor-0":
        if normal[2] < .995:
            return None
        # A six-metre world crop around the bed. Sample only inside [0,1]; no wrapping.
        return "floor", .5 + xy/6.
    if name == "bed-n":
        top, radius, curb_w, curb_h, thickness = g["bed"]
        outer = radius + curb_w
        bottom = top-thickness
        is_stone = ("hardstone" in material or "chalk_bed" in material or "bed-stone" in material)
        if normal[2] > .99:
            if is_stone and abs(z.mean()-top)<.01:
                return "bed-top", [.253,.747] + .235*xy/outer
            if not is_stone and abs(z.mean()-(top+curb_h))<.01:
                return "curb-top", [.747,.747] + .235*xy/outer
        if abs(normal[2]) > .03:
            return None
        r = np.linalg.norm(xy,axis=1).mean()
        if r < radius*.8:  # bored eye
            return None
        if is_stone:
            return "bed-wall", wall_uv(xy,z,bottom,top,(.016,.19))
        if z.mean() < bottom:
            return "pedestal", wall_uv(xy,z,0,bottom,(.205,.24))
        if r > radius + curb_w*.5:
            return "curb-outer", wall_uv(xy,z,top-.20,top+curb_h,(.255,.394))
        return "curb-inner", wall_uv(xy,z,top-.20,top+curb_h,(.409,.489))
    if name == "base":
        if ("weathered_oak" not in material and "runner_post" not in material and "post" not in material) or abs(normal[2])>.03:
            return None
        centroid=world[:,:2].mean(axis=0)
        corner=int(np.argmin(np.linalg.norm(g["corners"]-centroid,axis=1)))
        pivot=g["corners"][corner]
        if np.max(np.linalg.norm(world[:,:2]-pivot,axis=1))>.35:
            return None
        radial=pivot/np.linalg.norm(pivot)
        tangent=np.array([-radial[1],radial[0]])
        axes=np.stack((radial,tangent,-radial,-tangent))
        face=int(np.argmax(axes@normal[:2]))
        along=(world[:,:2]-pivot)@axes[(face+1)%4]
        # Give the identified foreground post most of the chart. Remaining seven posts retain separate addresses.
        start, span = (0,.65) if corner==1 else (.65+.05*([0,2,3,4,5,6,7].index(corner)),.05)
        u=start+span*(face+np.clip(.5+along/.35,.01,.99))/4
        return "posts", np.column_stack((u,.01+.98*z/g["post_top"]))
    raise ValueError(name)


def assign(obj, name, geometry):
    mesh=obj.data
    layer=mesh.uv_layers.get(LAYER) or mesh.uv_layers.new(name=LAYER, do_init=False)
    local=np.array([tuple(v.co) for v in mesh.vertices])
    matrix=np.array(obj.matrix_world)
    world=local@matrix[:3,:3].T+matrix[:3,3]
    uv=np.zeros((len(mesh.loops),2),np.float32)
    groups=np.zeros(len(mesh.polygons),np.uint8)
    for poly in mesh.polygons:
        ids=list(poly.vertices)
        # Bed, floor and post objects use world-oriented mesh axes. Handle importer basis transforms.
        n=np.array(poly.normal)
        if not name.startswith("runner-"):
            n=np.linalg.inv(matrix[:3,:3]).T@n
            n/=np.linalg.norm(n)
        mat=mesh.materials[poly.material_index].name
        item=chart(name,local[ids],world[ids],n,mat,geometry)
        if item:
            kind,coords=item
            uv[list(poly.loop_indices)]=coords
            groups[poly.index]=GROUP[kind]
    layer.data.foreach_set("uv",uv.ravel())
    mesh.update()
    return local,uv,groups


def samples(mesh, local, uv, groups, size):
    """Interpolate local texel centres on the original triangulation, retaining physical face normals."""
    mesh.calc_loop_triangles()
    pixels=[]; positions=[]; normals=[]; labels=[]
    seen=np.zeros(size*size,bool)
    for tri in mesh.loop_triangles:
        group=groups[tri.polygon_index]
        if not group:
            continue
        coords=uv[np.array(tri.loops)].astype(float)
        coords[:,1]=1.-coords[:,1]
        t=size*coords-.5
        lo=np.maximum(0,np.ceil(t.min(axis=0)).astype(int))
        hi=np.minimum(size-1,np.floor(t.max(axis=0)).astype(int))
        if np.any(lo>hi):
            continue
        M=(t[1:]-t[0]).T
        if abs(np.linalg.det(M))<1e-8:
            continue
        yy,xx=np.mgrid[lo[1]:hi[1]+1,lo[0]:hi[0]+1]
        v=(np.column_stack((xx.ravel(),yy.ravel()))-t[0])@np.linalg.inv(M).T
        inside=(v[:,0]>=-1e-7)&(v[:,1]>=-1e-7)&(v.sum(axis=1)<=1+1e-7)
        idx=yy.ravel()*size+xx.ravel()
        inside &= ~seen[idx]
        idx=idx[inside]
        if not len(idx):
            continue
        seen[idx]=True
        vv=v[inside]; vertices=local[np.array(tri.vertices)]
        pixels.append(idx)
        positions.append(vertices[0]+vv@(vertices[1:]-vertices[0]))
        normals.append(np.tile(np.array(tri.normal),(len(idx),1)))
        labels.append(np.full(len(idx),group,np.uint8))
    if not pixels:
        raise ValueError(f"No valid triangles on {mesh.name}")
    return tuple(np.concatenate(array) for array in (pixels,positions,normals,labels))

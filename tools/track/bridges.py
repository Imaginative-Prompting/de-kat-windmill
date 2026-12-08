"""Select weak temporal links, then import verified learned correspondences into a separate SfM database."""
import argparse
import itertools
import json
from pathlib import Path
import sqlite3
import subprocess

import numpy as np
import pycolmap as pc
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from decode import TRACK, write_json


def select(clip, cuts=(), focus_spans=(), precomputed=0):
    root = TRACK / clip
    with sqlite3.connect(root/"sift.db") as conn:
        names = {i:int(n[1:-4]) for i,n in conn.execute("SELECT image_id,name FROM images")}
        edges = [(names[p//2147483647],names[p%2147483647],n)
                 for p,n in conn.execute("SELECT pair_id,rows FROM two_view_geometries WHERE rows>=15")]
    size = len(names)
    a,b,n = np.array(edges).T
    labels = connected_components(coo_matrix((n,(a,b)),shape=(size,size)),directed=False)[1]
    adjacent = dict((min(i,j),count) for i,j,count in edges if abs(i-j)==1)
    weak = {i for i in range(size-1) if labels[i]!=labels[i+1] or adjacent.get(i,0)<35}
    weak.update(cuts)
    # Retain the whole interval on both sides; at least two well-separated stable frames
    # from each side give the new learned tracks a baseline in the existing model.
    pairs = set()
    for _, group in itertools.groupby(enumerate(sorted(weak)),lambda p:p[1]-p[0]):
        run = [i for _,i in group]
        lo,hi = run[0],run[-1]+1
        sample = sorted({i for i in [lo-20,lo-12,lo-7,lo-4,lo-2,*range(lo,hi+1),hi+2,hi+4,hi+7,hi+12,hi+20] if 0<=i<size})
        for i,j in itertools.combinations(sample,2):
            if j-i<=25:
                pairs.add((i,j))
    pairs = sorted(pairs)
    if focus_spans:
        reused = set(pairs[:precomputed])
        focused = set()
        for lo, hi in focus_spans:
            indices = [lo-10,lo-6,lo-3,lo-1,*range(lo,hi+1),hi+1,hi+3,hi+6,hi+10]
            sample = sorted({i for i in indices if 0 <= i < size})
            for i,j in itertools.combinations(sample,2):
                if j-i in (1,2,4,8,12) or (i in (lo-6,lo-3,lo-1) and j in (hi+1,hi+3,hi+6)):
                    focused.add((i,j))
        pairs = sorted(reused) + sorted(focused-reused)
    write_json(root/"bridge-pairs.json",pairs)
    print("Weak links:",sorted(weak),"pairs:",len(pairs),flush=True)


def augment(clip, base="sift.db", output="hybrid.db", available=False, pair_limit=None):
    root = TRACK / clip
    src = root/base
    stage = root/(Path(output).stem+"-building.db")
    # Copy-on-write on APFS. The source database is closed and checkpointed by COLMAP.
    if (root/(base+"-wal")).exists() and (root/(base+"-wal")).stat().st_size:
        raise RuntimeError("Wait for the SIFT database to checkpoint before copying")
    subprocess.run(["cp","-c",str(src),str(stage)],check=True)
    pairs = json.loads((root/"bridge-pairs.json").read_text())[:pair_limit]
    dest = root/"learned"
    if available:
        pairs = [(i,j) for i,j in pairs if (dest/f"m{i:06d}-{j:06d}.npy").is_file()]
    stats = []
    with pc.Database.open(stage) as db:
        ids = {int(im.name[1:-4]):im.image_id for im in db.read_all_images()}
        cam, = db.read_all_cameras()
        xy, maps = {}, {}
        for i in sorted({i for pair in pairs for i in pair}):
            keypoints = db.read_keypoints(ids[i])
            with np.load(dest/f"f{i:06d}.npz") as data:
                pts = (data["keypoints"] + .5) * [cam.width/960,cam.height/540]
            dist,index = cKDTree(keypoints[:,:2]).query(pts) if len(keypoints) else (np.full(len(pts),np.inf),np.zeros(len(pts),int))
            new = dist>2.0
            index[new] = len(keypoints)+np.arange(new.sum())
            maps[i] = index
            # SIFT rows stay untouched; geometrically coincident features attach to their existing tracks.
            extended = np.zeros((new.sum(),keypoints.shape[1]),np.float32)
            extended[:,:2] = pts[new]
            if extended.shape[1] == 6:
                extended[:,2] = extended[:,5] = 1.
            joined = np.vstack((keypoints,extended))
            db.update_keypoints(ids[i],joined)
            xy[i] = joined[:,:2].astype(np.float64)
        opt = pc.TwoViewGeometryOptions(compute_relative_pose=True)
        opt.ransac.max_error = 3.
        for i,j in pairs:
            learned = np.load(dest/f"m{i:06d}-{j:06d}.npy")
            matches = np.column_stack([maps[i][learned[:,0]],maps[j][learned[:,1]]]).astype(np.uint32)
            a,b = ids[i],ids[j]
            old = db.read_matches(a,b) if db.exists_matches(a,b) else np.empty((0,2),np.uint32)
            prior = db.read_two_view_geometry(a,b) if db.exists_two_view_geometry(a,b) else None
            merged = np.unique(np.vstack((old,matches)),axis=0)
            if len(merged)<15:
                continue
            geom = pc.estimate_two_view_geometry(cam,xy[i],cam,xy[j],merged,opt)
            size = len(geom.inlier_matches)
            if size < 15 or (prior is not None and size < len(prior.inlier_matches)):
                continue
            if db.exists_matches(a,b):
                db.delete_matches(a,b)
            db.write_matches(a,b,merged)
            if prior is None:
                db.write_two_view_geometry(a,b,geom)
            else:
                db.update_two_view_geometry(a,b,geom)
            stats.append((i,j,size))
    stage.replace(root/output)
    write_json(root/("bridge-verification.json" if output=="hybrid.db" else Path(output).stem+"-verification.json"),dict(requested=len(pairs),accepted=len(stats),pairs=stats))
    print(f"{len(stats)} verified learned pairs from {len(pairs)}",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip")
    parser.add_argument("step",choices=["select","augment"])
    parser.add_argument("--cuts",type=int,nargs="*",default=[])
    parser.add_argument("--span",nargs=2,type=int,action="append",default=[],metavar=("FIRST","LAST"))
    parser.add_argument("--precomputed",type=int,default=0,help="Retain a completed prefix of the broad match schedule")
    parser.add_argument("--base",default="sift.db");parser.add_argument("--out",default="hybrid.db")
    parser.add_argument("--available",action="store_true",help="Import only pairs whose tickets have finished")
    args = parser.parse_args()
    if args.step == "select":
        select(args.clip,args.cuts,args.span,args.precomputed)
    else:
        augment(args.clip,args.base,args.out,args.available)

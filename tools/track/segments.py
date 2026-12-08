"""Split at measured weak joins and keep only points actually observed in each local reconstruction."""
import argparse
import json
from pathlib import Path

import pycolmap as pc

from decode import TRACK, write_json


def split(clip, source, out, cuts):
    root=TRACK/clip
    count=len(json.loads((root/"frames.json").read_text())["frames"])
    edges=[0,*cuts,count]
    if edges!=sorted(set(edges)):raise ValueError("Cuts must be unique interior frame ordinals")
    manifest=[]
    for path in sorted((root/source).glob("*/images.bin")):
        for lo,hi in zip(edges,edges[1:]):
            model=pc.Reconstruction(path.parent)
            registered=[(int(im.name[1:-4]),im.frame_id) for im in model.images.values() if im.has_pose]
            kept=[f for f,_ in registered if lo<=f<hi]
            if not kept:continue
            manager=pc.ObservationManager(model)
            for f,frame_id in registered:
                if not lo<=f<hi:manager.deregister_frame(frame_id)
            model.update_point_3d_errors()
            dest=root/out/str(len(manifest));dest.mkdir(exist_ok=True,parents=True);model.write(dest)
            manifest.append(dict(id=dest.name,first=lo,last=hi-1,source_stage=source,source_model=path.parent.name,registered=len(kept),points=model.num_points3D()))
    write_json(root/f"{out}-segments.json",manifest)
    print(manifest)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("clip");p.add_argument("source");p.add_argument("out");p.add_argument("--cuts",type=int,nargs="+",required=True)
    a=p.parse_args();split(a.clip,a.source,a.out,a.cuts)

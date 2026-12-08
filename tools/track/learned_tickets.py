"""Run bounded local MPS tickets sequentially. Each ticket ends after a fixed pair batch."""
import argparse
import json
import os
import subprocess
import sys

from decode import ROOT, TRACK


def tickets(clip,count=160,device="mps",first=0,stop=None,match_keypoints=640):
    pairs = json.loads((TRACK/clip/"bridge-pairs.json").read_text())
    for start in range(first,min(stop or len(pairs),len(pairs)),count):
        batch = pairs[start:min(start+count,stop or len(pairs))]
        if all((TRACK/clip/"learned"/f"m{i:06d}-{j:06d}.npy").is_file() for i,j in batch):
            continue
        worker = [sys.executable,str(ROOT/"tools/track/learned.py"),clip,"--start",str(start),"--count",str(len(batch)),"--device",device,"--match-keypoints",str(match_keypoints)]
        if device=="mps":
            worker = ["python3",str(ROOT.parent/"pipelines/lyric-video/tools/gpu.py"),"run","--mac","--kind","stills",
                      "--est","2","--who","the tracking work","--label",f"windmill {clip} learned pairs {start}-{start+len(batch)-1}","--",*worker]
        subprocess.run(worker,check=True,env=dict(os.environ,PYTHONDONTWRITEBYTECODE="1"))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("clip")
    p.add_argument("--pairs-per-ticket",type=int,default=160)
    p.add_argument("--device",choices=["mps","cpu"],default="mps")
    a=p.parse_args()
    tickets(a.clip,a.pairs_per_ticket,a.device)

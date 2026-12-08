"""Propose cross-visit loop closures using a per-clip SIFT visual-word index and sharp, spaced views."""
import argparse
import json
import sqlite3

import cv2
import numpy as np

from decode import TRACK, write_json


def select(clip, cuts, budget=300, step=14, weak=()):
    root = TRACK / clip
    records = json.loads((root / "frames.json").read_text())["frames"]
    names = []
    for i in range(0, len(records), step):
        names.append(max(records[i:i+step], key=lambda r: r["sharpness"])["frame"])
    cv2.setNumThreads(1)
    with sqlite3.connect(root / "sift.db") as db:
        desc = {}
        for f in names:
            n, data = db.execute("SELECT rows,data FROM descriptors JOIN images USING(image_id) WHERE name=?",
                                 (records[f]["name"],)).fetchone()
            desc[f] = np.sqrt(np.frombuffer(data,np.uint8).reshape(n,128).astype(np.float32)/512.)
    rng = np.random.default_rng(17)
    bank = np.concatenate([d[rng.choice(len(d),min(45,len(d)),replace=False)] for d in desc.values() if len(d)])
    vocabulary = np.ascontiguousarray(bank[rng.choice(len(bank),min(4096,len(bank)),replace=False)])
    index = cv2.flann_Index(vocabulary,dict(algorithm=1,trees=4))
    hist = []
    for f in names:
        d = desc[f]
        words, _ = index.knnSearch(np.ascontiguousarray(d[::max(1,len(d)//1200)]),1,params=dict(checks=28))
        hist.append(np.bincount(words.ravel(),minlength=len(vocabulary)))
    hist = np.array(hist,dtype=float)
    hist = np.sqrt(hist)*np.log(1+len(hist)/(1+(hist>0).sum(axis=0)))
    hist /= np.maximum(1e-10,np.linalg.norm(hist,axis=1,keepdims=True))
    sim = hist @ hist.T
    groups = np.searchsorted(cuts,names)
    candidates = []
    for k,f in enumerate(names):
        found=[]
        for j in np.argsort(-sim[k]):
            g=names[j]
            if abs(f-g)<step*4 or groups[k]==groups[j] or any(abs(g-old)<step*2 for old in found):
                continue
            found.append(g)
            candidates.append((sim[k,j],min(f,g),max(f,g)))
            if len(found)==3:
                break
    pairs=set()
    accepted=[]
    for score,f,g in sorted(set(candidates),reverse=True):
        if any(abs(f-a)<step and abs(g-b)<step for a,b in accepted):
            continue
        accepted.append((f,g))
        # A second look on both sides permits multi-view triangulation of a loop.
        for a,b in [(f,g),(f+3,g),(f,g+3),(f,f+3),(g,g+3)]:
            if b<len(records):
                pairs.add((a,b))
        if len(pairs)>=budget:
            break
    for f in weak:
        for k in (-8,-4,-2,-1,1,2,4,8):
            if 0<=f+k<len(records):
                pairs.add(tuple(sorted((f,f+k))))
    path=root/"bridge-pairs.json"
    original=json.loads(path.read_text()) if path.exists() else []
    existing=set(map(tuple,original))
    write_json(path,original+sorted(pairs-existing))
    write_json(root/"loop-candidates.json",dict(sample_step=step,cuts=cuts,selected=accepted,new_pairs=len(pairs-existing)))
    print("Loop candidates",len(accepted),"added pairs",len(pairs-existing),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("clip");p.add_argument("--cuts",nargs="+",type=int,required=True)
    p.add_argument("--budget",type=int,default=300);p.add_argument("--step",type=int,default=14)
    p.add_argument("--weak",nargs="*",type=int,default=[])
    a=p.parse_args();select(a.clip,a.cuts,a.budget,a.step,a.weak)

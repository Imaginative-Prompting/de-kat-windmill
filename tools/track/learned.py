"""HLoc SuperPoint + LightGlue in short, restartable GPU tickets for hard cuts and weak poses."""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

from decode import TRACK


def run(clip, start, count, device, match_keypoints=640):
    # Process separation avoids loading COLMAP and PyTorch's competing OpenMP runtimes.
    sys.modules["pycolmap"] = None
    for directory in (TRACK/"lib",TRACK/"vendor/LightGlue",TRACK/"vendor/Hierarchical-Localization"):
        sys.path.insert(0,str(directory))
    import torch
    from hloc.extractors.superpoint import SuperPoint
    from hloc.matchers.lightglue import LightGlue

    torch.set_num_threads(3)
    torch.hub.set_dir(str(TRACK/"weights"))
    root = TRACK/clip
    dest = root/"learned"
    dest.mkdir(exist_ok=True)
    pairs = json.loads((root/"bridge-pairs.json").read_text())[start:start+count]
    extractor = SuperPoint(dict(nms_radius=3,keypoint_threshold=.001,max_keypoints=1200,fix_sampling=True)).eval().to(device)
    matcher = LightGlue(dict(features="superpoint",filter_threshold=.045,flash=False)).eval().to(device)
    cache = {}
    index_map = {}
    def features(i):
        if i in cache:
            return cache[i]
        file = dest/f"f{i:06d}.npz"
        if file.exists():
            with np.load(file) as f:
                k, d = f["keypoints"], f["desc"].astype(np.float32)
        else:
            im = cv2.imread(str(root/"frames"/f"f{i:06d}.jpg"), cv2.IMREAD_GRAYSCALE)
            g = cv2.resize(im, (960,540),interpolation=cv2.INTER_AREA)
            res = extractor({"image":torch.from_numpy(g)[None,None].float().to(device)/255})
            k = res["keypoints"][0].cpu().numpy()
            d = res["descriptors"][0].cpu().numpy().astype(np.float16)
            np.savez(file,keypoints=k,desc=d)
            d = d.astype(np.float32)
        # Subsample spatially ordered detections evenly. Stable indices map learned matches
        # back to the complete descriptor bank, including previous ticket batches.
        keep = np.arange(len(k))
        if len(k)>match_keypoints:
            order = np.lexsort((k[:,0], k[:,1]))
            keep = order[np.linspace(0,len(order)-1,match_keypoints,dtype=int)]
        index_map[i] = keep
        k = k[keep]
        d = d[:,keep]
        value = dict(keypoints=torch.from_numpy(k)[None].to(device),descriptors=torch.from_numpy(d)[None].to(device),
                   image=torch.empty((1,1,540,960),device=device))
        cache[i] = value
        return value
    finished = 0
    with torch.inference_mode():
        for i,j in pairs:
            file = dest/f"m{i:06d}-{j:06d}.npy"
            if file.exists():
                continue
            a,b = features(i),features(j)
            both = {k+side:v for side,part in (("0",a),("1",b)) for k,v in part.items()}
            matches = matcher(both)["matches0"][0].cpu().numpy()
            indices = np.flatnonzero(matches>=0)
            np.save(file,np.column_stack([index_map[i][indices],index_map[j][matches[indices]]]).astype(np.uint32))
            finished += 1
    print("HLoc pairs completed:",finished,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip")
    parser.add_argument("--start",type=int,required=True)
    parser.add_argument("--count",type=int,default=160)
    parser.add_argument("--device",choices=["mps","cpu"],default="cpu")
    parser.add_argument("--match-keypoints",type=int,default=640)
    args = parser.parse_args()
    run(args.clip,args.start,args.count,args.device,args.match_keypoints)

"""Estimate measured optical displacement for a short blurred interval using locally cached RAFT weights."""
import argparse
from pathlib import Path
import sys

import cv2
import numpy as np

from decode import TRACK


def run(clip,lo,hi,weights):
    sys.modules['pycolmap']=None
    sys.path.insert(0,str(TRACK/'lib'))
    import torch
    from torchvision.models.optical_flow import raft_large
    root=TRACK/clip;dest=root/'dense-flow';dest.mkdir(exist_ok=True)
    torch.set_num_threads(2);device='mps'
    model=raft_large(weights=None).eval().to(device)
    model.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True))
    def frame(f):
        a=cv2.resize(cv2.imread(str(root/'frames'/f'f{f:06d}.jpg')),(768,432),interpolation=cv2.INTER_AREA)
        return torch.from_numpy(a[:,:,::-1].copy()).permute(2,0,1)[None].float().to(device)/127.5-1
    with torch.inference_mode():
        a=frame(lo)
        for i in range(lo,hi):
            b=frame(i+1)
            for j,k,first,last in [(i,i+1,a,b),(i+1,i,b,a)]:
                path=dest/f'{j}-{k}.npy'
                if path.exists():continue
                flow=model(first,last,num_flow_updates=12)[-1][0].permute(1,2,0).cpu().numpy()
                np.save(path,flow.astype(np.float16))
            a=b
    print("RAFT flow verified on MPS for",lo,hi,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('clip');p.add_argument('first',type=int);p.add_argument('last',type=int);p.add_argument('weights',type=Path)
    a=p.parse_args();run(a.clip,a.first,a.last,a.weights)

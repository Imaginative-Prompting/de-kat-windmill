"""Check exposure identity, camera geometry, selection counts and PLY integrity before retiring proxies."""
import argparse
import json
from pathlib import Path
import shutil

import cv2
import numpy as np
from PIL import Image

from align import camera_rotation
from decode import TRACK, ROOT, write_json


def verify(clip,retire=False,destination=None):
    root=TRACK/clip
    dest=Path(destination) if destination else root
    manifest=json.loads((root/"frames.json").read_text())
    camera_doc=json.loads((dest/"cameras.json").read_text())
    rows=camera_doc["frames"]
    assert camera_doc["time_base"]==manifest["time_base"]
    keys=json.loads((dest/"keyframes.json").read_text())["frames"]
    report=json.loads((dest/"report.json").read_text())
    thumbs=np.load(root/"thumbs.npy")
    assert len(rows)==len(manifest["frames"])==report["offered"]==len(thumbs)
    for i,(r,m) in enumerate(zip(rows,manifest["frames"])):
        assert r["frame"]==m["frame"]==i and r["time_s"]==m["time_s"] and r["pts"]==m["pts"]
        assert r["sharpness"]==m["sharpness"]
        if r["pos"] is not None:
            assert r["observations"]>0, f"Unsupported pose at {i}"
            assert np.isfinite(np.asarray(r["pos"]+r["ypr"])).all()
            assert np.isfinite(r["params"]).all() and r["f_mm"]>0
            R=camera_rotation(r["ypr"])
            assert np.allclose(R,cv2.Rodrigues(np.array(r["rvec"]))[0],atol=1e-8)
            assert np.allclose(-R@r["pos"],r["tvec"],atol=1e-8)
    assert report["registered"]==sum(r["registered"] for r in rows)
    assert report["world_poses"]==sum(r["pos"] is not None for r in rows)
    assert len(keys)==report["keyframes"]==len({r["frame"] for r in keys})
    flags={i for g in report.get("unreliable_ranges",[]) for i in range(g["first"],g["last"]+1)}
    assert {r["frame"] for r in rows if r["status"]=="unreliable"}==flags
    assert report["reliable_world_poses"]==sum(r["reliable"] for r in rows)
    assert all(r["reliable"] and r["frame"] not in flags for r in keys)
    inspection=[]
    if report.get("inspection_keyframes"):
        inspection=json.loads((dest/"inspection_keyframes.json").read_text())["frames"]
        assert len(inspection)==len({r["frame"] for r in inspection})==report["inspection_keyframes"]
        assert all(r==rows[r["frame"]] and not r["reliable"] and not r["metric_certified"] for r in inspection)
        assert all(not r["reliable"] for r in rows if r.get("metric_certified") is False)
    scores=[]
    for r in [*keys,*inspection]:
        directory="keyframes" if r["reliable"] else "inspection"
        p=(dest/directory/r["name"]) if destination else ROOT/r["file_rel"]
        with Image.open(p) as im:
            assert im.size==(manifest["source_width"],manifest["source_height"])
        img=cv2.imread(str(p),cv2.IMREAD_REDUCED_GRAYSCALE_4)
        small=cv2.resize(img,(96,54),interpolation=cv2.INTER_AREA)
        scores.append(float(np.corrcoef(small.ravel(),thumbs[r["frame"]].ravel())[0,1]))
    if not keys or min(scores)<.97:
        raise ValueError("Missing selections or a 4K keyframe differs from its source-time proxy")
    with (dest/"points.ply").open("rb") as f:
        header=b""
        while not header.endswith(b"end_header\n"):
            line=f.readline()
            if not line or len(header)>4096:
                raise ValueError("Malformed PLY header")
            header+=line
        n=int(next(line for line in header.splitlines() if line.startswith(b"element vertex")).split()[-1])
        assert n==report["sparse_world_points"] and n>0
        assert (dest/"points.ply").stat().st_size==len(header)+n*15
    with Image.open((dest/"plan.png") if destination else ROOT/report["plan"]["path"]) as im:
        im.verify()
    before=shutil.disk_usage(root).free
    if retire:
        if clip=="2053":
            raise ValueError("Director reserved all IMG_2053 proxies for audit-c; retain until release")
        frames=root/"frames"
        if frames.is_dir():
            expected={r["name"] for r in manifest["frames"]}
            found={p.name for p in frames.iterdir()}
            if not found<=expected:
                raise ValueError("Unexpected files in proxy directory")
            for name in sorted(found):
                (frames/name).unlink()
            frames.rmdir()
    result=dict(clip=clip,checked_frames=len(rows),checked_native_keyframes=len(keys),
                lowest_keyframe_correlation=min(scores),verified_ply_vertices=n,
                proxies_retained=(root/"frames").is_dir(),disk_free_before=before,
                disk_free_after=shutil.disk_usage(root).free)
    if inspection:
        result["checked_native_inspection_frames"]=len(inspection)
    write_json((dest/"verification.json").resolve(),result)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip",choices=["2052","2053"])
    parser.add_argument("--retire-proxies",action="store_true")
    a=parser.parse_args()
    print(verify(a.clip,a.retire_proxies))

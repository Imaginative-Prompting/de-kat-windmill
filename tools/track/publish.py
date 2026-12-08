"""Expose a verified version through stable paths shared by the audit consumers."""
import os
import tempfile
from pathlib import Path

from decode import ROOT, TRACK
from verify import verify


def publish(clip, candidate):
    root=TRACK/clip
    candidate=Path(candidate).resolve()
    if candidate==root or not candidate.is_relative_to(root):
        raise ValueError("A release must be a version directory below its clip")
    checked=verify(clip,destination=candidate)
    import json
    report=json.loads((candidate/"report.json").read_text())
    if report["world_poses"]!=report["offered"]:
        raise ValueError("World alignment is missing for one or more exposures")
    public=root/"release-current"
    links=[(root/name,public/name) for name in
           ("keyframes","keyframes.json","points.ply","report.json","verification.json")]
    if report.get("inspection_keyframes"):
        links.extend((root/name,public/name) for name in ("inspection","inspection_keyframes.json"))
    links.append((ROOT/f"review/audit/{clip}-track-plan.png",public/"plan.png"))
    links.append((root/"cameras.json",public/"cameras.json"))
    for link,target in links:
        if link.is_symlink() and link.readlink()==Path(os.path.relpath(target,link.parent)):
            continue
        if link.exists() or link.is_symlink():
            raise ValueError(f"Existing output at {link} is owned by a different release")
    if public.exists() and not public.is_symlink():
        raise ValueError(f"Release pointer is occupied: {public}")
    with tempfile.TemporaryDirectory(dir=root,prefix=".release-") as d:
        pointer=Path(d)/"next"
        pointer.symlink_to(candidate.relative_to(root))
        os.replace(pointer,public)
    for link,target in links:
        if not link.is_symlink():
            link.parent.mkdir(parents=True,exist_ok=True)
            link.symlink_to(os.path.relpath(target,link.parent))
    return checked

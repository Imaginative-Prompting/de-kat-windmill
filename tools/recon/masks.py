"""Fusion masks for a workspace: visitors (Apple Vision person segmentation, tools/track/people.swift) are masked out.

  local/venv/bin/python tools/recon/masks.py <workspace> [--dilate 15]

Writes <workspace>/masks/<image name>.png in COLMAP's convention (0 = ignore this pixel in fusion, 255 = use) and
masks.json (person fraction per image). Vision needs the GPU: run it outside any sandbox that hides it.
"""
import argparse
import json
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("workspace")
    ap.add_argument("--dilate", type=int, default=15, help="px grown around each person (motion blur, hair, edges)")
    a = ap.parse_args()
    ws = Path(a.workspace)
    raw = ws / "people-raw"
    raw.mkdir(exist_ok=True)
    subprocess.check_call([str(ROOT / "local/bin/people"), str(ws / "images"), str(raw)])
    out = ws / "masks"
    out.mkdir(exist_ok=True)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * a.dilate + 1, 2 * a.dilate + 1))
    stats = {}
    for img in sorted((ws / "images").glob("*.jpg")):
        p = cv2.imread(str(raw / (img.stem + ".png")), cv2.IMREAD_GRAYSCALE)
        if p is None:
            raise SystemExit(f"no person mask for {img.name}")
        im_h, im_w = cv2.imread(str(img)).shape[:2]
        p = cv2.resize(p, (im_w, im_h), interpolation=cv2.INTER_NEAREST)
        person = cv2.dilate((p > 127).astype(np.uint8), k) > 0
        cv2.imwrite(str(out / (img.name + ".png")), np.where(person, 0, 255).astype(np.uint8))
        stats[img.name] = float(person.mean())
    shutil.rmtree(raw)
    (ws / "masks.json").write_text(json.dumps(dict(dilate_px=a.dilate, person_fraction=stats), indent=1) + "\n")
    print(f"{len(stats)} masks; images with people: {sum(v > 0 for v in stats.values())}")


if __name__ == "__main__":
    main()

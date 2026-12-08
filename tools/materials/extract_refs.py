#!/usr/bin/env python3
"""Extract crisp 4K reference frames from the 30 Nov footage for material colour sampling & side-by-side QA.

Run through gpu.py:
  python3 ../pipelines/lyric-video/tools/gpu.py run --who the material library \
    --label "windmill extract material ref frames" --kind stills -- \
    python3 tools/materials/extract_refs.py
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "capture-2026-11-30"
OUT = ROOT / "local" / "material-refs"

# (output_name, source_mov, timestamp_sec, note)
EXTRACTS = [
    ("ref_2036_runners.png", "IMG_2036.mov", 1.0, "Open granite edge runners, chalk dust on ground floor, bed curb"),
    ("ref_2037_drive.png", "IMG_2037.mov", 8.0, "Drive floor: weathered oak wheels, wrought iron lantern staves, worn pine"),
    ("ref_2042_stage_rope.png", "IMG_2042.mov", 1.5, "Stage deck, winding rope (kruireep), green & white stage rails"),
    ("ref_2045_winding_wheel.png", "IMG_2045.mov", 1.0, "Winding wheel close-up: dark Zaans green, red rim, light green skirt, rope"),
    ("ref_2046_thatch_net.png", "IMG_2046.mov", 0.5, "Reed thatch with green netting band at stage, light green skirt"),
    ("ref_2046_thatch_upper.png", "IMG_2046.mov", 3.0, "Weathered olive-brown reed thatch on octagon body, dark green struts"),
    ("ref_2051_sails_close.png", "IMG_2051.mov", 1.0, "Brown cotton sailcloth and dark painted sail lattice wood close-up"),
    ("ref_2053_kapperij.png", "IMG_2053.mov", 95.0, "Chopping tub (kapperij): red pigment stain, oak staves, iron hoops, ropes"),
    ("ref_2053_redroom.png", "IMG_2053.mov", 16.0, "Red Room edge runners (ochre/red earth pigment stain through glass)"),
]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    meta = []
    for out_name, mov_name, ts, note in EXTRACTS:
        src = DATA / mov_name
        dst = OUT / out_name
        if not src.exists():
            raise FileNotFoundError(f"Missing footage file: {src}")
        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-ss", f"{ts:.2f}",
            "-i", str(src),
            "-frames:v", "1",
            "-q:v", "2",
            str(dst),
        ]
        subprocess.run(cmd, check=True)
        meta.append({"file": out_name, "source": mov_name, "timestamp_s": ts, "note": note})
        print(f"Extracted {dst.name} from {mov_name} @ {ts:.2f}s")

    # Record direct photo references (we read them straight from data/capture-2026-11-30/)
    photos = [
        ("IMG_2056.jpeg", "Weathered oak cog wheel, wrought iron straps/bolts, worn pine floor boards"),
        ("IMG_2058.jpeg", "Exterior dyke side: black-tarred boarding, red pantiles, brown sailcloth, thatch, Zaans greens"),
        ("IMG_2065.jpeg", "Exterior water side: black-tarred boarding, red pantiles, brown sailcloth, drying shed, greens"),
    ]
    (OUT / "refs_index.json").write_text(
        json.dumps({"video_frames": meta, "photos": [{"source": p, "note": n} for p, n in photos]}, indent=2) + "\n"
    )
    print(f"Done. Wrote {len(meta)} frames and refs_index.json to {OUT}")


if __name__ == "__main__":
    main()

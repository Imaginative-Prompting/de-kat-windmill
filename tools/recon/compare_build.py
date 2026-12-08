"""One command: a lane build against the video at the four 2052 views (door, stair head, drive floor, 53 s).

  local/venv/bin/python tools/recon/compare_build.py --glb blender/out/mill-grey.glb --dist app/dist
      --out review/compare

  --glb    the build's SOURCE glb (blender/out): its shapes are measured (ray cast), nothing is rendered from it
  --dist   the built app (npm run build in app/): the "our model" panel. Or --renders <dir> with renders already
           made by app/tools/track-render.mjs at these cameras (then --dist is not needed).
  --out    the four full-size sheets, compare-overview.png, compare.json (work files go to <out>/work)
Its steps (prepare, ray cast in Blender, app stills, sheets) run one after another; run it in the background.

TRUE metres: the build is measured against the footage put into the model's own coordinates by truemetres.py (v4 x 1.026,
turned onto map north, the upright at x = y = 0; local/recon/2052-door-drive/v4-true, built once by that tool). The model
is taken as it is.

Reads (never writes) that copy (the splat's views and depths, the cameras, the dense stereo points), the people masks and
the measured turning shafts. The sheet's rules are in splat_check.py (depth_difference): coloured only where the stereo
points confirm the splat's depth.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]                       # the repo root
BLENDER = os.environ.get("BLENDER") or next((p for p in ("/Applications/Blender.app/Contents/MacOS/Blender",
                                                 shutil.which("blender")) if p and Path(p).exists()), "blender")
TRUE = ROOT / "local/recon/2052-door-drive/v4-true"              # truemetres.py build
JOB = TRUE / "splat-job"
MEDIAN = TRUE / "median"
CAMERAS_APP = TRUE / "cameras.json"
CAMERAS = TRUE / "cameras-common.json"
PEOPLE = ROOT / "local/track/2052/people"
MOTION = ROOT / "review/recon/splat/motion.json"
POINTS = TRUE / "points.ply"
# the cap and sails as that day had them (the same pose the release-12 renders used)
CAP_YAW, SAIL_DEG = "-102", "30"


def step(label, est, cmd):
    """One step, here and now (about est minutes)."""
    print(f"compare build: {label} (~{est} min)", flush=True)
    subprocess.run([str(c) for c in cmd], cwd=ROOT, check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--glb", required=True, type=Path)
    ap.add_argument("--dist", type=Path)
    ap.add_argument("--renders", type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    if not (a.dist or a.renders):
        raise SystemExit("give --dist (built app) or --renders (track-render output at the v4 cameras)")
    glb, out = a.glb.resolve(), a.out.resolve()
    missing = [str(p) for p in (glb, JOB / "out" / "renders", MEDIAN / "out" / "renders", CAMERAS_APP, CAMERAS, MOTION,
                                POINTS, JOB / "raycast" / "views-view.json") if not p.exists()]
    if missing:
        raise SystemExit("missing: " + ", ".join(missing))
    work = out / "work"
    work.mkdir(parents=True, exist_ok=True)
    py = ROOT / "local/venv/bin/python"
    here = Path(__file__).parent
    views = json.loads((JOB / "raycast" / "views-view.json").read_text())["views"]
    step("triangles", 1, [py, here / "raycast_blender.py", "prep", glb, work / "tris.npz"])
    step("ray cast", 8,
           [BLENDER, "-b", "--factory-startup", "--python", here / "raycast_blender.py", "--", "cast", work / "tris.npz",
            JOB / "raycast" / "views-view.json", work / "raycast"])
    renders = a.renders.resolve() if a.renders else work / "renders"
    if not a.renders:
        frames = ",".join(str(v["frame"]) for v in sorted(views, key=lambda v: v["frame"]))
        step("app stills", 4,
               ["node", ROOT / "app/tools/track-render.mjs", a.dist.resolve(), "2052", renders, frames, "--cameras", CAMERAS_APP,
                "--cap-yaw", CAP_YAW, "--sail-deg", SAIL_DEG, "--sequence"])
    name = glb.parents[2].name if glb.parent.name == "out" else glb.stem
    step("sheets", 2,
           [py, here / "splat_check.py", "compare", JOB, "--renders", renders, "--cameras", CAMERAS, "--median", MEDIAN,
            "--raycast", work / "raycast", "--people", PEOPLE, "--glb", glb, "--motion", MOTION, "--points", POINTS,
            "--model-name", name, "--out", out])
    print(f"done: {out / 'compare-overview.png'}")


if __name__ == "__main__":
    main()

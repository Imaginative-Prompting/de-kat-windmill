"""Score the already captured JS comparison, keeping the GPU free.

From the load lane: python3 tools/perf/opening-analysis/score-startup-pixels.py RUN_DIR
The detached CPU job prints its result to run.log and writes its exit code to DONE.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

POSES = ("forward", "back", "left", "right", "up", "down", "rail")


def read(path):
    return json.loads(path.read_text())


def same_look(out, row):
    # Exact captures already prove all regions. This slower path reuses the
    # release colour pipeline when RGB differs in otherwise valid captures.
    import numpy as np
    from PIL import Image
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "app/tools/opening-proof"))
    from appearance import BLOCK, SIZE, deltaE_ciede2000, lab, measures

    before, after = (lab(out / "pixels" / Path(path).name) for path in row["files"])
    dl = np.abs(before[:, :, 0] - after[:, :, 0])
    de = np.empty_like(dl)
    for y in range(0, SIZE[1], 128):
        de[y:y+128] = deltaE_ciede2000(before[y:y+128], after[y:y+128])
    def passes(x):
        return x["meanAbsL"] <= 2 and x["de2000p95"] <= 3
    for y in range(0, SIZE[1], BLOCK):
        for x in range(0, SIZE[0], BLOCK):
            if not passes(measures(dl[y:y+BLOCK, x:x+BLOCK], de[y:y+BLOCK, x:x+BLOCK])):
                return f"block failed at {x},{y}"
    if dl.max() <= 2 and de.max() <= 3:
        return "pass"  # every possible region is bounded
    track = row["id"]
    masks = list((out.parent / "surface-corrections/colour" / track / "masks").glob("*-mask-*.png"))
    if not masks:
        masks = list((out.parent / "roof-v6-comparison/colour-1024").glob(f"*/{track}/masks/*-mask-*.png"))
    if row["name"] != "forward" or not masks:
        return "named-region masks needed for this pose"
    for path in masks:
        with Image.open(path) as image:
            mask = np.asarray(image.convert("L")) > 200
        if mask.any() and not passes(measures(dl[mask], de[mask])):
            return f"region failed at {path.stem}"
    return "pass"


def drawing_buffer(file):
    from PIL import Image
    with Image.open(file) as img:
        if img.format != "PNG" or img.mode != "RGBA" or img.size != (780, 1688):
            raise ValueError(f"Invalid drawing buffer format or size: {file}")
        extrema = img.getextrema()
        if extrema[3][1] == 0 or all(lo == hi for lo, hi in extrema[:3]):
            raise ValueError(f"Empty or spatially constant drawing buffer: {file}")
        return img.copy()


def score(out):
    from PIL import ImageChops
    import numpy as np

    full, selected = [read(out / f"packets-{name}/index.json") for name in ("full", "selected")]
    model = read(out / "revisions.json")["model"]
    tracks = full["tracks"]
    if (full["model"] != model or selected["model"] != model or len(tracks) != 12
            or tracks.keys() != selected["tracks"].keys()):
        raise ValueError("Incomplete or mismatched route catalogs")
    for track, entry in tracks.items():
        if selected["tracks"][track]["url"] != entry["url"]:
            raise ValueError(f"{track} also changed the scene packet; capture JS alone")

    frames = read(out / "pixels/frames.json")
    expected = {(track, pose) for track in tracks for pose in POSES}
    if len(frames) != len(expected) or {(r["id"], r["name"]) for r in frames} != expected:
        raise ValueError("Expected seven distinct camera poses on each of twelve tracks")
    for row in frames:
        track, pose = row["id"], row["name"]
        images = []
        for side, recorded in zip(("before", "after"), row["files"], strict=True):
            file = out / "pixels" / f"{track}-{pose}-{side}.png"
            if Path(recorded).name != file.name:
                raise ValueError(f"Unexpected {side} image for {track} {pose}")
            images.append(drawing_buffer(file))
        delta = ImageChops.difference(*images)
        rgb = delta.convert("RGB")
        extrema = delta.getextrema()
        row["maximum"] = max(hi for _, hi in extrema[:3])
        row["alphaMaximum"] = extrema[3][1]
        if not row["maximum"] and not row["alphaMaximum"]:
            row.update(p99=0, changedPixels=0, sameLook="pass")
        else:
            rgb_delta = np.asarray(rgb)
            row.update(p99=float(np.quantile(rgb_delta, .99, method="higher")),
                       changedPixels=int(np.any(np.asarray(delta) != 0, axis=2).sum()))
            row["sameLook"] = ("alpha changed; composited comparison needed" if row["alphaMaximum"]
                               else same_look(out, row))
    # Identical RGBA buffers prove zero error in every blurred block and named region.
    # If the buffers differ, retain the measurements and leave same-look to its appearance gate.
    exact = sum(r["changedPixels"] == 0 for r in frames)
    largest = max(r["maximum"] for r in frames)
    worst = max(r["p99"] for r in frames)
    passed = sum(r["sameLook"] == "pass" and r["p99"] <= 3 for r in frames)
    conclusion = ("All blurred block and region differences are zero." if exact == len(frames)
                  else f"{passed}/{len(frames)} views pass the pixel and same-look gates.")
    report = (f"# Deferred JavaScript at the opening\n\nModel `{model[:8]}`. "
              f"{exact}/{len(frames)} native RGBA pairs are pixel-identical. "
              f"Worst RGB p99 {worst:g}, maximum {largest}. {conclusion}\n")
    for name, content in (("pixel-comparison.json", json.dumps(frames, indent=2) + "\n"),
                          ("pixel-comparison.md", report)):
        dest = out / name
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(content)
        tmp.replace(dest)
    print(report, end="")
    return 0 if passed == len(frames) else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--score", action="store_true", help="inside a Forge CPU lease")
    args = parser.parse_args()
    out = args.run_dir.resolve()
    if not (out / "pixels/frames.json").is_file():
        parser.error("The run needs its completed pixels/frames.json capture")
    if args.score:
        return score(out)
    lane = Path(__file__).resolve().parents[3]
    ticket = Path(tempfile.mkdtemp(prefix="windmill-js-pixels-"))
    label = "com.imaginativeprompting." + ticket.name
    argv = [sys.executable, str(lane / "../../../pipelines/lyric-video/tools/gpu.py"),
            "run", "--mac", "--class", "cpu", "--cores", "1", "--est", "0.5",
            "--who", "the load work", "--label", "windmill score stored startup pixels", "--",
            sys.executable, str(Path(__file__).resolve()), "--score", str(out)]
    runner = ticket / "job.sh"
    runner.write_text('''#!/bin/bash
label=$1 ticket=$2 lane=$3
shift 3
if [[ ! -f "$ticket/DONE" ]]; then
  (cd "$lane" && "$@")
  status=$?
  echo "$status" > "$ticket/DONE.tmp" && mv "$ticket/DONE.tmp" "$ticket/DONE"
fi
/bin/launchctl remove "$label"
''')
    log = str(ticket / "run.log")
    subprocess.run(["/bin/launchctl", "submit", "-l", label, "-o", log, "-e", log, "--",
                    "/bin/bash", str(runner), label, str(ticket), str(lane), *argv], check=True)
    print(ticket / "DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())

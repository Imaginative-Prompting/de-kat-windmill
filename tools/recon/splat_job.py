"""Stage a Gaussian-splat training job for a CUDA machine from a camera file: IMG_2052 door -> stair -> drive floor.

  local/venv/bin/python tools/recon/splat_job.py --candidate local/track/2052/world-candidate-r13-v4
      --a-ws $D/A/ws --b-ws $D/B/ws --a-points $D/A/points-A.ply --b-points $D/B/points-B.ply
      --views door:594,stair-head:643,drive-floor:1500,at-53s:1180 --out local/recon/splat/2052-v4
      --slice floor1:top:5.27:-3.5,0.5,-1.5,2.5 --slice join-plan:top:6.75:-3.5,-1.0,-1.2,1.5
      --slice join-north:north:-0.25:-3.5,-1.0,6.0,7.7 --slice join-east:east:-1.75:-1.2,1.5,6.0,7.7

Writes <out>/ticket.json and <out>/in/ (the job folder: copy in/ to a Windows machine with a CUDA GPU
and run .\run.ps1 there; BRUSH_APP names Brush's executable, GSPLAT_PYTHON a Python with torch and gsplat): data/ in
COLMAP layout, run.ps1 (Brush v0.3.0 with our recipe, then splat_render.py with gsplat), cameras.json.
Cameras: the poses of --candidate/cameras.json (the cameras to be promoted) with each workspace's undistorted pinhole
intrinsics, frames the candidate calls reliable only. Initial points: both dense clouds in the candidate's frame (the drive
cloud through candidate.json's transform), voxel-thinned. Renders asked back: the --views at full size with colour, the
images Brush holds out for its own score (to check this renderer against Brush's), and depth of every other training view
at half size (for the model-to-splat distances).
"""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import pycolmap

from plyio import read_ply
from reproject import world_cameras

EVAL_EVERY = 12   # our recipe holds out every 50th of ~1100 views (22); here that would be 6, so every 12th
BRUSH = ["--total-steps", "30000", "--max-splats", "2500000", "--max-resolution", "1440", "--refine-every", "200",
         "--growth-stop-iter", "18000", "--growth-select-fraction", "0.10", "--sh-degree", "3", "--eval-split-every",
         str(EVAL_EVERY), "--eval-every", "10000", "--eval-save-to-disk", "--export-every", "10000"]
RUN_PS1 = r'''$ErrorActionPreference = "Continue"
$here = (Get-Location).Path
$out = Join-Path $here "out"
New-Item -Force -ItemType Directory $out | Out-Null
$brushApp = if ($env:BRUSH_APP) { $env:BRUSH_APP } else { "brush_app.exe" }
$python = if ($env:GSPLAT_PYTHON) { $env:GSPLAT_PYTHON } else { "python" }
$brushArgs = @("`"$here\data`"", @BRUSH_ARGS@, "--export-path", "`"$out`"", "--export-name", "splat_{iter}.ply")
$t0 = Get-Date
$p = Start-Process -FilePath $brushApp -ArgumentList $brushArgs -NoNewWindow -PassThru `
  -WorkingDirectory $here -RedirectStandardOutput "$out\brush.out" -RedirectStandardError "$out\brush.err"
$null = $p.Handle
$peak = 0
while (-not $p.HasExited) {
  Start-Sleep -Seconds 30
  $smi = nvidia-smi --query-gpu=memory.used,utilization.gpu,temperature.gpu --format=csv,noheader,nounits 2>$null
  if ($smi) {
    $used = [int](($smi.Split(",")[0]).Trim()); if ($used -gt $peak) { $peak = $used }
    Add-Content "$out\monitor.log" "$(Get-Date -Format HH:mm:ss) $smi"
  }
}
$line = "brush exit=$($p.ExitCode) minutes=$([Math]::Round(((Get-Date) - $t0).TotalMinutes, 1)) peak_vram_mib=$peak"
Add-Content "$out\monitor.log" $line
Write-Output $line
if (-not (Test-Path "$out\splat_30000.ply")) { Write-Output "no splat_30000.ply"; exit 1 }
& $python splat_render.py "$out\splat_30000.ply" cameras.json "$out\renders" *> "$out\render.log"
$code = $LASTEXITCODE
Write-Output "render exit=$code"
exit $code
'''


RENDER_PS1 = r'''$ErrorActionPreference = "Continue"
$here = (Get-Location).Path
$out = Join-Path $here "out"
New-Item -Force -ItemType Directory $out | Out-Null
$python = if ($env:GSPLAT_PYTHON) { $env:GSPLAT_PYTHON } else { "python" }
$os = Get-CimInstance Win32_OperatingSystem
"host RAM free before: $([Math]::Round($os.FreePhysicalMemory / 1MB, 1)) of $([Math]::Round($os.TotalVisibleMemorySize / 1MB, 1)) GB" | Out-File "$out\host.log"
& $python splat_render.py "@SPLAT@" cameras.json "$out\renders" *> "$out\render.log"
$code = $LASTEXITCODE
Write-Output "render exit=$code"
exit $code
'''


def rerender(argv):
    """A render-only job for an already trained splat: the same views, the renderer, the splat. For when training saved a
    splat but died before its renders (7 Dec: Brush ran out of host RAM after step 20,000)."""
    ap = argparse.ArgumentParser(description=rerender.__doc__)
    ap.add_argument("--rerender", required=True, help="the trained splat .ply")
    ap.add_argument("--job", required=True, help="the training job folder (for its cameras.json)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    ply, out = Path(a.rerender), Path(a.out)
    job = out / "in"
    if job.exists():
        raise SystemExit(f"{job} exists: move it away first")
    job.mkdir(parents=True)
    try:
        os.link(ply, job / ply.name)
    except OSError:
        shutil.copyfile(ply, job / ply.name)
    shutil.copyfile(Path(a.job) / "in" / "cameras.json", job / "cameras.json")
    shutil.copyfile(Path(__file__).with_name("splat_render.py"), job / "splat_render.py")
    (job / "run.ps1").write_bytes(RENDER_PS1.replace("@SPLAT@", ply.name).replace("\n", "\r\n").encode("ascii"))
    label = f"windmill splat IMG_2052 render-only of {ply.name} (follow-up of {Path(a.job).name})"
    (out / "ticket.json").write_text(json.dumps(dict(label=label, outputs=["out"], timeout_s=1800), indent=1) + "\n")
    n = len(json.loads((job / "cameras.json").read_text())["views"])
    print(f"{job}: {ply.name} ({ply.stat().st_size / 1e6:.0f} MB), {n} views")


def write_scripts(job):
    """run.ps1 and the renderer into an existing job folder."""
    shutil.copyfile(Path(__file__).with_name("splat_render.py"), job / "splat_render.py")
    brush = ", ".join(f'"{x}"' for x in BRUSH)
    (job / "run.ps1").write_bytes(RUN_PS1.replace("@BRUSH_ARGS@", brush).replace("\n", "\r\n").encode("ascii"))


def viewmat(R, C):
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = -R @ C
    return M


def slice_view(spec, mm=4.0, dist=8.0, half=0.1):
    """A near-orthographic render of a 20 cm slab, 4 mm a pixel, to see doubled surfaces where two walks overlap.
    spec: name:top|north|east:level:a0,a1,b0,b1  (top: level = z, a = x, b = y, north up; north: looking north through
    y = level, a = x, b = z; east: looking east through x = level, a = y (north on the left), b = z)."""
    name, kind, level, box = spec.split(":")
    level = float(level)
    a0, a1, b0, b1 = map(float, box.split(","))
    am, bm = (a0 + a1) / 2, (b0 + b1) / 2
    R, C = {"top": ([[1, 0, 0], [0, -1, 0], [0, 0, -1]], [am, bm, level + dist]),
            "north": ([[1, 0, 0], [0, 0, -1], [0, 1, 0]], [am, level - dist, bm]),
            "east": ([[0, -1, 0], [0, 0, -1], [1, 0, 0]], [level - dist, am, bm])}[kind]
    W, H, f = int(round((a1 - a0) * 1000 / mm)), int(round((b1 - b0) * 1000 / mm)), dist * 1000 / mm
    return dict(name=f"slice-{name}", frame=None, rgb=True, viewmat=viewmat(np.array(R, float), np.array(C)).tolist(),
                K=[[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]], width=W, height=H, near=dist - half, far=dist + half,
                spec=spec, mm_per_px=mm)


def thin(P, rgb, voxel, cap, seed=0):
    key = np.floor(P / voxel).astype(np.int64)
    _, first = np.unique(key, axis=0, return_index=True)
    if len(first) > cap:
        first = np.random.default_rng(seed).choice(first, cap, replace=False)
    return P[first], rgb[first]


def cloud(path, s, R, t):
    d = read_ply(path)
    keep = d["confidence"] >= 0.3 if "confidence" in d else np.ones(len(d["x"]), bool)
    P = np.stack([d["x"], d["y"], d["z"]], 1).astype(np.float64)[keep]
    rgb = np.stack([d["red"], d["green"], d["blue"]], 1)[keep]
    return s * P @ R.T + t, rgb


def main():
    if "--rerender" in sys.argv:
        return rerender(sys.argv[1:])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("candidate", "a-ws", "b-ws", "a-points", "b-points", "views", "out"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--slice", action="append", default=[], help="see slice_view")
    a = ap.parse_args()
    cand = Path(a.candidate)
    rows = {r["frame"]: r for r in json.loads((cand / "cameras.json").read_text())["frames"]}
    T = json.loads((cand / "candidate.json").read_text())["drive_to_candidate"]
    s, R, t = float(T.get("scale", 1.0)), np.array(T["R"]), np.array(T["t"])
    out = Path(a.out)
    job = out / "in"
    if job.exists():
        raise SystemExit(f"{job} exists: move it away first")
    images, sparse = job / "data" / "images", job / "data" / "sparse" / "0"
    images.mkdir(parents=True)
    sparse.mkdir(parents=True)

    # the views: workspace image + intrinsics, candidate pose
    identity = out / "identity.json"
    identity.write_text(json.dumps(dict(scale=1.0, R=np.eye(3).tolist(), t=[0, 0, 0])))
    views = {}
    for ws in (a.a_ws, a.b_ws):
        for f, c in world_cameras(ws, identity).items():
            r = rows.get(f)
            if not r or not r.get("reliable"):
                continue
            views[f] = dict(name=c["name"], K=c["K"], w=c["w"], h=c["h"], src=Path(ws) / "images" / c["name"],
                            R=cv2.Rodrigues(np.array(r["rvec"], float))[0], C=np.array(r["pos"], float))
    identity.unlink()
    frames = sorted(views)
    intr = sorted({(tuple(np.round(v["K"], 4)), v["w"], v["h"]) for v in views.values()})
    cam_id = {key: i + 1 for i, key in enumerate(intr)}
    lines_c = [f"{i} PINHOLE {w} {h} {K[0]} {K[1]} {K[2]} {K[3]}" for (K, w, h), i in cam_id.items()]
    lines_i = []
    for n, f in enumerate(frames, 1):
        v = views[f]
        q = pycolmap.Rotation3d(v["R"]).quat  # x y z w
        tv = -v["R"] @ v["C"]
        cid = cam_id[(tuple(np.round(v["K"], 4)), v["w"], v["h"])]
        lines_i += [f"{n} {q[3]} {q[0]} {q[1]} {q[2]} {tv[0]} {tv[1]} {tv[2]} {cid} {v['name']}", ""]
        shutil.copyfile(v["src"], images / v["name"])

    PA, cA = cloud(a.a_points, 1.0, np.eye(3), np.zeros(3))
    PB, cB = cloud(a.b_points, s, R, t)
    PA, cA = thin(PA, cA, 0.015, 90000)
    PB, cB = thin(PB, cB, 0.015, 210000)
    P, C = np.concatenate([PA, PB]), np.concatenate([cA, cB])
    lines_p = [f"{n} {x:.5f} {y:.5f} {z:.5f} {r} {g} {b} 0.5" for n, ((x, y, z), (r, g, b)) in enumerate(zip(P, C), 1)]
    text = job / "data" / "sparse" / "text"
    text.mkdir()
    (text / "cameras.txt").write_text("\n".join(lines_c) + "\n")
    (text / "images.txt").write_text("\n".join(lines_i) + "\n")
    (text / "points3D.txt").write_text("\n".join(lines_p) + "\n")
    rec = pycolmap.Reconstruction(str(text))
    rec.write_binary(str(sparse))
    shutil.rmtree(text)
    check = pycolmap.Reconstruction(str(sparse))
    worst = 0.0
    for im in check.images.values():
        v = views[int(im.name[1:7])]
        worst = max(worst, float(np.linalg.norm(np.asarray(im.projection_center()) - v["C"])),
                    float(np.abs(im.cam_from_world().rotation.matrix() - v["R"]).max()))
    if worst > 1e-6 or check.num_images() != len(frames) or check.num_points3D() != len(P):
        raise SystemExit(f"the written model does not read back: worst {worst}, {check.num_images()} images")

    # renders asked back
    ask = []

    def add(name, f, rgb, div):
        v = views[f]
        fx, fy, cx, cy = v["K"]
        K = [[fx / div, 0, cx / div], [0, fy / div, cy / div], [0, 0, 1]]
        ask.append(dict(name=name, frame=f, rgb=rgb, viewmat=viewmat(v["R"], v["C"]).tolist(), K=K,
                        width=v["w"] // div, height=v["h"] // div))

    for item in a.views.split(","):
        name, f = item.split(":")
        f = int(f)
        if f not in views:
            f = min(frames, key=lambda g: abs(g - f))
        add(f"view-{name}-f{f:06d}", f, True, 1)
    by_name = sorted(frames, key=lambda f: views[f]["name"])
    for f in by_name[::EVAL_EVERY]:
        add(f"eval-f{f:06d}", f, True, 1)
    for f in frames[::2]:
        add(f"depth-f{f:06d}", f, False, 2)
    ask += [slice_view(spec) for spec in a.slice]
    (job / "cameras.json").write_text(json.dumps(dict(views=ask)))
    write_scripts(job)
    ticket = dict(label=f"windmill splat IMG_2052 door-stair-drive ({cand.name})", outputs=["out"], timeout_s=5400)
    (out / "ticket.json").write_text(json.dumps(ticket, indent=1) + "\n")
    (out / "views.json").write_text(json.dumps(dict(candidate=str(cand), frames=frames,
                                                    asked=[v["name"] for v in ask]), indent=1) + "\n")
    size = sum(p.stat().st_size for p in job.rglob("*") if p.is_file())
    print(f"{job}: {len(frames)} views ({sum(f < 976 for f in frames)} door/stair + {sum(f >= 976 for f in frames)} drive), "
          f"{len(P)} initial points, {len(intr)} camera model(s), {len(ask)} renders asked, {size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()

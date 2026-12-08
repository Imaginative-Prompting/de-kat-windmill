"""Reconstruct a local space with the capture-to-tour workflow."""
import argparse
import json
import math
from pathlib import Path
import sys
import subprocess

from jsonschema import Draft202012Validator

TOOL = Path(__file__).resolve().parent


def unique(values, label):
    if len(values) != len(set(values)):
        raise ValueError(f"Duplicate {label}")
    return set(values)


def load_project(arg):
    path = arg / "capture.json" if arg.is_dir() else arg
    cfg = json.loads(path.read_text())
    schema = json.loads((TOOL / "capture.schema.json").read_text())
    for error in Draft202012Validator(schema).iter_errors(cfg):
        raise ValueError(f"{error.json_path}: {error.message}")
    media = cfg["clips"] + cfg["photos"]
    if not media:
        raise ValueError("List at least one clip or photo")
    unique([m["id"].casefold() for m in media], "media id")
    ids = {m["id"] for m in media}
    floors = unique([f["id"] for f in cfg["floors"]], "floor id")
    unique([a["id"] for a in cfg["anchors"]], "anchor id")
    unique([d["id"] for d in cfg["knownDimensions"]], "dimension id")
    root = (path.parent / cfg["mediaRoot"]).resolve(strict=True)
    work = path.parent.resolve() / ".capture"
    if not root.is_dir() or root.is_relative_to(work):
        raise ValueError("mediaRoot must be a source directory outside .capture")
    paths = []
    for item in media:
        relative = Path(item["file"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"{relative}: expected a path within mediaRoot")
        source = (root / relative).resolve(strict=True)
        if not source.is_relative_to(root) or source.is_relative_to(work) or not source.is_file():
            raise ValueError(f"{relative}: expected a source file within mediaRoot")
        paths.append(source)
    unique(paths, "source file")
    clips = {m["id"] for m in cfg["clips"]}
    for floor in cfg["floors"]:
        if missing := set(floor["media"]) - ids:
            raise ValueError(f"{floor['id']}: unknown media {sorted(missing)}")
    for a in cfg["anchors"]:
        if a["floor"] not in floors:
            raise ValueError(f"{a['id']}: unknown floor {a['floor']}")
        for o in a["observations"]:
            if o["media"] not in ids or any((o["media"] in clips) != (k in o) for k in ("frame","pts","timeS")):
                raise ValueError(f"{a['id']}: identify a photo or a clip by frame, pts and timeS")
    return cfg, root, work


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path, help="project directory or capture.json")
    sub = parser.add_subparsers(dest="stage", required=True)
    sub.add_parser("plan")
    sub.add_parser("ingest")
    sub.add_parser("frames").add_argument("--clip", action="append", default=[])
    sheets_cli = sub.add_parser("sheets")
    sheets_cli.add_argument("--clip", action="append", default=[], help="clip ID to build contact sheets + native grids for")
    sheets_cli.add_argument("--photo", action="append", default=[], help="still photo ID to EXIF-transpose and grid")
    sheets_cli.add_argument("--floor", help="build watching aids for every clip and photo on a configured floor")
    sheets_cli.add_argument("--fps", type=float, default=2.0, help="canonical sampling rate for contact sheets (default 2 fps)")
    sheets_cli.add_argument("--every-frame", action="store_true", help="include every decoded frame in contact sheets (exhaustive pass C/D mode)")
    sheets_cli.add_argument("--cols", type=int, default=3, help="contact sheet columns (default 3)")
    sheets_cli.add_argument("--rows", type=int, default=4, help="contact sheet rows (default 4)")
    sheets_cli.add_argument("--tile-width", type=int, default=640, help="contact sheet tile width in px (default 640)")
    sheets_cli.add_argument("--grid-window", type=float, default=5.0, help="seconds per auto-selected sharpest native grid frame (default 5 s)")
    sheets_cli.add_argument("--grid-frames", help="comma-separated explicit zero-based frame ordinals for native grids")
    sheets_cli.add_argument("--grid-step", type=int, default=200, help="major native-pixel grid spacing (default 200 px)")
    sheets_cli.add_argument("--minor-grid", type=int, default=100, help="minor native-pixel grid spacing (default 100 px)")
    sheets_cli.add_argument("--grid-view-width", type=int, default=1920, help="long-edge viewing width for grid JPEGs while preserving native labels")
    sheets_cli.add_argument("--no-grids", action="store_true", help="skip native 4K coordinate grids and render contact sheets only")
    world = sub.add_parser("world")
    world.add_argument("--input", type=Path, help="point correspondences (default project/world.json)")
    sub.add_parser("inventory").add_argument("--floor")
    solve_cli = sub.add_parser("solve")
    solve_cli.add_argument("--clip", action="append", required=True)
    solve_cli.add_argument("--vocab", type=Path, required=True, help="local loop-detection vocabulary")
    solve_cli.add_argument("--vocab-sha256")
    solve_cli.add_argument("--threads", type=int, default=14)
    solve_cli.add_argument("--overlap", type=int, default=21)
    solve_cli.add_argument("--quadratic-overlap", action="store_true")
    solve_cli.add_argument("--focal-px", type=float)
    sub.add_parser("materials").add_argument("--input",type=Path,required=True,help="filmed surface recipe")
    proj_cli = sub.add_parser("project")
    proj_cli.add_argument("--floor", required=True, help="configured floor to project footage onto fitted wall planes")
    proj_cli.add_argument("--input", type=Path, help="wall projection config (default project/project.json)")
    proj_cli.add_argument("--probes", type=Path, help="baked SH light-probe grid probes.json for irradiance de-lighting")
    proj_cli.add_argument("--bake-area", help="baked area id under .capture/bake/<area> to pull latest probes.json from")
    sub.add_parser("light").add_argument("--input",type=Path,required=True,help="light basis and observed fixtures")
    bake_cli = sub.add_parser("bake")
    bake_cli.add_argument("--area", required=True, help="configured room/area id to bake lightmaps & SH probes for")
    bake_cli.add_argument("--input", type=Path, help="room bake config (default project/bake.json)")
    bake_cli.add_argument("--steps", default="", help="comma-separated steps (plan,basis,fit,bake,probes,verify)")
    bake_cli.add_argument("--dry-run", action="store_true", help="validate config and print the exact bake commands without running them")
    bake_cli.add_argument("--who", default="", help="owner label passed to the project's queue (gpuQueue) as --who")
    sub.add_parser("placement")
    sub.add_parser("clash")
    sub.add_parser("floorplan").add_argument("--floor", required=True)
    geom_cli = sub.add_parser("geometry")
    geom_cli.add_argument("--floor", required=True, help="configured floor to fit walls and openings on")
    geom_cli.add_argument("--input", type=Path, help="wall/opening fit config (default project/fit.json)")
    shell_cli = sub.add_parser("shell")
    shell_cli.add_argument("--floor", required=True, help="configured floor to generate a starter 3D room shell for")
    shell_cli.add_argument("--input", type=Path, help="optional shell config (default project/shell.json if present)")
    shell_cli.add_argument("--plan", type=Path, help="explicit geometry plan.json (default latest .capture/geometry/<floor>/run-*/plan.json)")
    shell_cli.add_argument("--wall-thickness", type=float, default=None, help="wall thickness in metres (default 0.16)")
    shell_cli.add_argument("--ceiling-height", type=float, default=None, help="floor-to-ceiling height in metres (default >= 2.80)")
    shell_cli.add_argument("--slab-thickness", type=float, default=None, help="floor/ceiling slab thickness in metres (default 0.14)")
    shell_cli.add_argument("--span", choices=("corner-clamped", "observed", "extended"), default=None,
                           help="wall span policy (default corner-clamped)")
    shell_cli.add_argument("--max-extrapolation", type=float, default=None, help="max corner extrapolation in metres (default 1.5)")
    shell_cli.add_argument("--max-opening-residual", type=float, default=None, help="max opening wall residual in cm (default 25.0)")
    shell_cli.add_argument("--no-cabinets", action="store_true", help="omit fitted cabinet-front solids")
    shell_cli.add_argument("--no-floor", action="store_true", help="omit floor slab")
    shell_cli.add_argument("--no-ceiling", action="store_true", help="omit ceiling slab")
    reprojection = sub.add_parser("reprojection")
    reprojection.add_argument("--clip", required=True)
    reprojection.add_argument("--anchors", action="store_true", help="diagnostic on anchor poses")
    reprojection.add_argument("--legacy-px-gate", action="store_true",
                              help="use legacy strict cm+px per-frame gate instead of crossover px + object-median gate")
    sub.add_parser("tour").add_argument("--input", type=Path, help="tour config (default project/tour.json)")
    pkg = sub.add_parser("package")
    pkg.add_argument("--input", type=Path, help="delivery config (default project/delivery.json)")
    pkg.add_argument("--mode", choices=("static", "live", "full"), default="static",
                     help="static (CPU-only), live (muted-browser perf and loading checks), or full (+swap-proof)")
    run_cli = sub.add_parser("run")
    run_cli.add_argument("--input", type=Path, help="pipeline manifest (default project/pipeline.json)")
    run_cli.add_argument("--skip-slow", action="store_true", help="reuse latest clash report instead of re-sweeping all motion states")
    run_cli.add_argument("--package-mode", choices=("static", "live", "full"), default="static")
    sub.add_parser("checklist")
    args = parser.parse_args()
    cfg, root, work = load_project(args.project)
    if args.stage == "checklist":
        from pipeline import print_latest_checklist
        print_latest_checklist(cfg, work)
        return
    if args.stage == "run":
        from pipeline import run_pipeline
        run_pipeline(cfg, root, work, args.input, skip_slow=args.skip_slow, package_mode=args.package_mode)
        return
    if args.stage == "package":
        cmd = ["node", TOOL / "package.mjs", work.parent, work, args.mode]
        if args.input:
            cmd.append(args.input)
        sys.exit(subprocess.run(cmd).returncode)
    if args.stage == "tour":
        cmd = ["node", TOOL / "tour.mjs", work.parent, work]
        if args.input:
            cmd.append(args.input)
        sys.exit(subprocess.run(cmd).returncode)
    if args.stage == "light":
        from lighting import calibrate
        calibrate(cfg, root, work, args.input)
        return
    if args.stage == "bake":
        from bake_stage import run_bake_stage
        run_bake_stage(cfg, root, work, args.area, args.input,
                       steps=args.steps or None, dry_run=args.dry_run, who=args.who or None)
        return
    if args.stage == "materials":
        from materials import build_material
        build_material(cfg, root, work, args.input)
        return
    if args.stage == "project":
        if args.floor not in {f["id"] for f in cfg["floors"]}:
            parser.error("Choose a configured floor")
        from project import run_project_stage
        run_project_stage(cfg, root, work, args.floor, args.input,
                          probes_path=args.probes, bake_area=args.bake_area)
        return
    if args.stage == "geometry":
        if args.floor not in {f["id"] for f in cfg["floors"]}:
            parser.error("Choose a configured floor")
        from fit_geometry import run_geometry_fit
        run_geometry_fit(cfg, root, work, args.floor, args.input)
        return
    if args.stage == "shell":
        if args.floor not in {f["id"] for f in cfg["floors"]}:
            parser.error("Choose a configured floor")
        from shell import run_shell_stage
        overrides = {
            "wall_thickness_m": args.wall_thickness,
            "ceiling_height_m": args.ceiling_height,
            "slab_thickness_m": args.slab_thickness,
            "span_mode": args.span,
            "max_extrapolation_m": args.max_extrapolation,
            "max_opening_residual_cm": args.max_opening_residual,
        }
        if args.no_cabinets:
            overrides["include_cabinets"] = False
        if args.no_floor:
            overrides["include_floor"] = False
        if args.no_ceiling:
            overrides["include_ceiling"] = False
        run_shell_stage(cfg, root, work, args.floor, args.input, args.plan, overrides)
        return
    if args.stage in ("placement","clash","floorplan","reprojection"):
        selection = getattr(args, "floor", None) or getattr(args,"clip","")
        if args.stage == "floorplan" and selection not in {f["id"] for f in cfg["floors"]}:
            parser.error("Choose a configured floor")
        if args.stage == "reprojection" and selection not in {c["id"] for c in cfg["clips"]}:
            parser.error("Choose a configured clip")
        mode = "anchors" if getattr(args,"anchors", False) else "full"
        cmd = ["node", TOOL/"geometry.mjs", work.parent, work, args.stage, selection, mode]
        if getattr(args, "legacy_px_gate", False):
            cmd.append("--legacy-px-gate")
        sys.exit(subprocess.run(cmd).returncode)
    if args.stage == "inventory":
        from inventory import run_inventory
        run_inventory(cfg, work, args.floor)
        return
    if args.stage == "world":
        from world import run_world
        run_world(cfg, args.input or work.parent / "world.json", work)
        return
    if args.stage == "solve":
        if len(args.clip) != 1 or not args.vocab or args.threads < 1 or args.overlap < 2:
            parser.error("solve needs one --clip, --vocab, positive threads and overlap >= 2")
        if args.focal_px is not None and not (math.isfinite(args.focal_px) and args.focal_px > 0):
            parser.error("initial focal must be finite and positive")
        from solve import solve
        solve(cfg, root, work, args)
        return
    if args.stage == "frames":
        from frames import frame_stage
        frame_stage(cfg, root, work, args.clip)
        return
    if args.stage == "sheets":
        from sheets import run_sheets
        run_sheets(cfg, root, work, args)
        return
    if args.stage == "ingest":
        from ingest import ingest
        ingest(cfg, root, work)
        return
    print(f"{cfg['id']}: {len(cfg['clips'])} clips, {len(cfg['photos'])} photos, "
          f"{len(cfg['floors'])} areas, {len(cfg['anchors'])} anchors, {len(cfg['knownDimensions'])} dimensions")
    print(f"Local outputs: {work}")
    pending = [m["id"] for m in cfg["clips"] if "focal" not in m]
    print("Clips awaiting focal measurement:", ", ".join(pending) or "none")
    print("Runbook and stage gates:", TOOL / "WORKFLOW.md")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError) as error:
        sys.exit(str(error))

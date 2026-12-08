"""One-command room light-bake orchestrator with short gpu.py tickets and pre-GPU held-out light gate.

Wraps the generalized Cycles lightmap/probe baker and verifier in tool/bake/ (adapted from
the bake's WP-22 pipeline) into an atomic, SHA-pinned, queue-safe capture stage:
  1. plan   (CPU)        : pin source GLB SHA-256, validate area & real-only light sources.
  2. basis  (GPU ticket) : optional per-light linear basis renders (<=15 min).
  3. fit    (CPU)        : Stage 7 physical light fit + held-out camera check (EARLY STOP before bake!).
  4. bake   (GPU ticket) : Cycles Metal + OIDN diffuse+AO lightmap bake (--skip-probes --skip-ktx2, <=15 min).
  5. probes (GPU ticket) : 3D L2 SH light-probe grid + verification stills (--only-probes, <=15 min).
  6. verify (CPU)        : off-GPU UASTC KTX2 encode + basisu/GLB/TEXCOORD_1/SH/phone-budget gate.
"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from uuid import uuid4

from ingest import config_digest, digest, write_report
from lighting import calibrate as run_light


DEFAULT_STEPS = ("plan", "fit", "bake", "probes", "verify")
VALID_STEPS = ("plan", "basis", "fit", "bake", "probes", "verify")
BAKE_DIR = Path(__file__).resolve().parent / "bake"


def _find_blender(configured=None):
    if configured:
        return str(configured)
    for cand in (
        "/Applications/Blender.app/Contents/MacOS/Blender",
        shutil.which("blender"),
        shutil.which("Blender"),
    ):
        if cand and Path(cand).exists():
            return str(cand)
    return "blender"


def _resolve_gpu_queue(spec, spec_dir):
    if "gpuQueue" in spec:
        val = spec["gpuQueue"]
        if not val:
            return None
        return (spec_dir / val).resolve(strict=True)
    default_q = (Path(__file__).resolve().parents[2] / "pipelines/lyric-video/tools/gpu.py")
    return default_q.resolve() if default_q.exists() else None


def _wrap_gpu(gpu_queue, who, label, cmd):
    """Wrap a Cycles GPU command in a single queued gpu.py ticket (never --kind parallel)."""
    if not gpu_queue:
        return list(cmd)
    return ["python3", str(gpu_queue), "run", "--who", who, "--label", label, "--", *cmd]


def _encode_deferred_ktx2(out_dir, skip_basisu=False):
    """Encode deferred 2K/1K lightmap PNGs into UASTC+Zstd KTX2 on CPU outside the GPU queue."""
    sys.path.insert(0, str(BAKE_DIR))
    import ktx2_util

    png_2k = out_dir / "lightmap_2k.png"
    png_1k = out_dir / "lightmap_1k.png"
    ktx_2k = out_dir / "lightmap_2k.ktx2"
    ktx_1k = out_dir / "lightmap_1k.ktx2"
    bytes_2k = ktx_2k.stat().st_size if ktx_2k.exists() else 0
    bytes_1k = ktx_1k.stat().st_size if ktx_1k.exists() else 0
    if not skip_basisu:
        if png_2k.exists() and not ktx_2k.exists():
            bytes_2k = ktx2_util.encode_ktx2_lightmap(png_2k, ktx_2k, "2k")
        if png_1k.exists() and not ktx_1k.exists():
            bytes_1k = ktx2_util.encode_ktx2_lightmap(png_1k, ktx_1k, "1k")
    manifest_path = out_dir / "manifest.json"
    if manifest_path.exists():
        m = json.loads(manifest_path.read_text())
        if "lightmap" in m:
            if "phone_1k" in m["lightmap"] and bytes_1k:
                m["lightmap"]["phone_1k"]["bytes"] = bytes_1k
            if "desktop_2k" in m["lightmap"] and bytes_2k:
                m["lightmap"]["desktop_2k"]["bytes"] = bytes_2k
            manifest_path.write_text(json.dumps(m, indent=2) + "\n")
    return bytes_1k, bytes_2k


def run_bake_stage(cfg, root, work, area_id, input_path=None, steps=None, dry_run=False, who=None):
    t0 = time.monotonic()
    project_dir = work.parent
    spec_path = (input_path or (project_dir / "bake.json")).resolve(strict=True)
    spec = json.loads(spec_path.read_text())
    spec_dir = spec_path.parent
    areas = spec.get("areas", {})
    if area_id not in areas:
        raise ValueError(f"Area '{area_id}' not configured in {spec_path.name} (available: {sorted(areas)})")
    acfg = areas[area_id]

    step_list = list(DEFAULT_STEPS if not steps else [s.strip() for s in steps.split(",") if s.strip()])
    bad_steps = [s for s in step_list if s not in VALID_STEPS]
    if bad_steps:
        raise ValueError(f"Unknown bake steps: {', '.join(bad_steps)} (valid: {', '.join(VALID_STEPS)})")
    # Enforce safety invariant: when both fit and bake/probes are requested, fit MUST precede GPU bake tickets.
    if "fit" in step_list:
        for gpu_step in ("bake", "probes"):
            if gpu_step in step_list and step_list.index("fit") > step_list.index(gpu_step):
                raise ValueError("Safety gate: 'fit' (held-out lighting check) must run before 'bake'/'probes'")

    model_path = (spec_dir / acfg.get("model", spec["model"])).resolve(strict=True)
    model_sha = digest(model_path)
    areas_cfg_path = (spec_dir / acfg.get("areasConfig", spec["areasConfig"])).resolve(strict=True)
    areas_cfg_sha = digest(areas_cfg_path)
    areas_doc = json.loads(areas_cfg_path.read_text())
    if area_id not in areas_doc.get("areas", {}):
        raise ValueError(f"Area '{area_id}' not found in {areas_cfg_path}")
    area_def = areas_doc["areas"][area_id]

    proj_root = (spec_dir / spec["projectRoot"]).resolve(strict=True) if spec.get("projectRoot") else spec_dir
    blender_bin = _find_blender(spec.get("blender"))
    gpu_queue = _resolve_gpu_queue(spec, spec_dir)
    who_id = who or spec.get("who") or "capture-tool"
    max_ticket_min = float(spec.get("maxTicketMinutes", 15))
    if max_ticket_min <= 0 or max_ticket_min > 15.0:
        raise ValueError("maxTicketMinutes must be in (0, 15] per GPU queue policy")

    fit_recipe = (spec_dir / acfg["fitRecipe"]).resolve(strict=True) if acfg.get("fitRecipe") else None
    phone_budget_kb = float(acfg.get("phoneBudgetKB", 1200.0))
    res_desktop = int(acfg.get("resDesktop", 2048))
    res_phone = int(acfg.get("resPhone", 1024))
    skip_probes = bool(acfg.get("skipProbes", False)) or ("probe_volume" not in area_def)
    skip_glb = bool(acfg.get("skipGlb", False))
    skip_basisu = bool(acfg.get("skipBasisu", False))

    base = work / "bake" / area_id
    base.mkdir(parents=True, exist_ok=True)
    run_id = "run-" + uuid4().hex[:12]

    with TemporaryDirectory(dir=base) as td:
        out = Path(td) / "bundle"
        out.mkdir()
        basis_dir = out / "basis"
        review_dir = out / "review"

        # Assemble exact deterministic commands for every step (used for both --dry-run and real runs).
        basis_blender_cmd = [
            blender_bin, "-b", "--factory-startup", "-P", str(BAKE_DIR / "fit_area_lights.py"), "--",
            "--mode", "render-basis",
            "--area", area_id,
            "--config", str(areas_cfg_path),
            "--glb", str(model_path),
            "--project-root", str(proj_root),
            "--out-dir", str(basis_dir),
            "--width", str(int(acfg.get("basisWidth", 384))),
            "--samples", str(int(acfg.get("basisSamples", 24))),
        ]
        bake_blender_cmd = [
            blender_bin, "-b", "--factory-startup", "-P", str(BAKE_DIR / "bake_area.py"), "--",
            "--area", area_id,
            "--config", str(areas_cfg_path),
            "--glb", str(model_path),
            "--project-root", str(proj_root),
            "--out", str(out),
            "--res-desktop", str(res_desktop),
            "--res-phone", str(res_phone),
            "--skip-probes",
            "--skip-ktx2",
        ]
        if acfg.get("samples") is not None:
            bake_blender_cmd += ["--samples", str(int(acfg["samples"]))]
        if acfg.get("aoSamples") is not None:
            bake_blender_cmd += ["--ao-samples", str(int(acfg["aoSamples"]))]
        if acfg.get("exposureScale") is not None:
            bake_blender_cmd += ["--exposure-scale", str(float(acfg["exposureScale"]))]
        if acfg.get("preset"):
            bake_blender_cmd += ["--preset", str(acfg["preset"])]
        if skip_glb:
            bake_blender_cmd.append("--skip-glb")

        probes_blender_cmd = [
            blender_bin, "-b", "--factory-startup", "-P", str(BAKE_DIR / "bake_area.py"), "--",
            "--area", area_id,
            "--config", str(areas_cfg_path),
            "--glb", str(model_path),
            "--project-root", str(proj_root),
            "--out", str(out),
            "--only-probes",
            "--skip-glb",
            "--review-dir", str(review_dir),
        ]
        if acfg.get("exposureScale") is not None:
            probes_blender_cmd += ["--exposure-scale", str(float(acfg["exposureScale"]))]
        if acfg.get("preset"):
            probes_blender_cmd += ["--preset", str(acfg["preset"])]

        planned_tickets = {}
        if "basis" in step_list:
            planned_tickets["basis"] = _wrap_gpu(gpu_queue, who_id, f"capture bake {cfg['id']}/{area_id} basis", basis_blender_cmd)
        if "bake" in step_list:
            planned_tickets["bake"] = _wrap_gpu(gpu_queue, who_id, f"capture bake {cfg['id']}/{area_id} lightmap", bake_blender_cmd)
        if "probes" in step_list and not skip_probes:
            planned_tickets["probes"] = _wrap_gpu(gpu_queue, who_id, f"capture bake {cfg['id']}/{area_id} probes", probes_blender_cmd)

        step_records = []
        gpu_tickets_submitted = 0
        early_stop = None
        light_report_path = None
        verify_report = None
        verdict = "dry-run" if dry_run else "pass"

        if dry_run:
            step_records.append(dict(
                step="plan", mode="cpu", status="ok",
                model_sha256=model_sha, areas_cfg_sha256=areas_cfg_sha,
                static_objects=len(area_def.get("static_objects", [])),
                window_portals=len(area_def.get("window_portals", [])),
                interior_lamps=len(area_def.get("interior_lamps", area_def.get("lights", []))),
            ))
            for st in step_list:
                if st == "plan":
                    continue
                if st in planned_tickets:
                    step_records.append(dict(step=st, mode="gpu_ticket", status="planned", command=planned_tickets[st]))
                elif st == "fit":
                    step_records.append(dict(step="fit", mode="cpu", status="planned" if fit_recipe else "skipped",
                                             recipe=str(fit_recipe) if fit_recipe else None))
                elif st == "probes" and skip_probes:
                    step_records.append(dict(step="probes", mode="gpu_ticket", status="skipped", reason="no probe_volume"))
                elif st == "verify":
                    step_records.append(dict(step="verify", mode="cpu", status="planned",
                                             phone_budget_kb=phone_budget_kb))
        else:
            for st in step_list:
                ts = time.monotonic()
                if st == "plan":
                    step_records.append(dict(step="plan", mode="cpu", status="ok", elapsed_s=round(time.monotonic() - ts, 3)))
                elif st == "basis":
                    cmd = planned_tickets["basis"]
                    gpu_tickets_submitted += 1
                    p = subprocess.run(cmd, cwd=str(proj_root))
                    if p.returncode != 0:
                        verdict = "review"
                        step_records.append(dict(step="basis", mode="gpu_ticket", status="fail",
                                                 returncode=p.returncode, elapsed_s=round(time.monotonic() - ts, 3)))
                        early_stop = "basis_ticket_failed"
                        break
                    step_records.append(dict(step="basis", mode="gpu_ticket", status="ok",
                                             elapsed_s=round(time.monotonic() - ts, 3)))
                elif st == "fit":
                    if not fit_recipe:
                        step_records.append(dict(step="fit", mode="cpu", status="skipped", reason="no fitRecipe configured"))
                        continue
                    try:
                        run_light(cfg, root, work, fit_recipe)
                        latest_l = sorted((work / "light").glob("run-*/light.json"),
                                          key=lambda p: p.stat().st_mtime_ns, reverse=True)
                        light_report_path = str(latest_l[0]) if latest_l else None
                        step_records.append(dict(step="fit", mode="cpu", status="ok",
                                                 light_report=light_report_path, elapsed_s=round(time.monotonic() - ts, 3)))
                    except Exception as exc:
                        verdict = "review"
                        early_stop = "held_out_light_failed"
                        step_records.append(dict(step="fit", mode="cpu", status="fail",
                                                 error=str(exc), elapsed_s=round(time.monotonic() - ts, 3)))
                        break
                elif st == "bake":
                    cmd = planned_tickets["bake"]
                    gpu_tickets_submitted += 1
                    p = subprocess.run(cmd, cwd=str(proj_root))
                    if p.returncode != 0:
                        verdict = "review"
                        early_stop = "bake_ticket_failed"
                        step_records.append(dict(step="bake", mode="gpu_ticket", status="fail",
                                                 returncode=p.returncode, elapsed_s=round(time.monotonic() - ts, 3)))
                        break
                    step_records.append(dict(step="bake", mode="gpu_ticket", status="ok",
                                             elapsed_s=round(time.monotonic() - ts, 3)))
                elif st == "probes":
                    if skip_probes:
                        step_records.append(dict(step="probes", mode="gpu_ticket", status="skipped", reason="no probe_volume"))
                        continue
                    cmd = planned_tickets["probes"]
                    gpu_tickets_submitted += 1
                    p = subprocess.run(cmd, cwd=str(proj_root))
                    if p.returncode != 0:
                        verdict = "review"
                        early_stop = "probes_ticket_failed"
                        step_records.append(dict(step="probes", mode="gpu_ticket", status="fail",
                                                 returncode=p.returncode, elapsed_s=round(time.monotonic() - ts, 3)))
                        break
                    step_records.append(dict(step="probes", mode="gpu_ticket", status="ok",
                                             elapsed_s=round(time.monotonic() - ts, 3)))
                elif st == "verify":
                    b1k, b2k = _encode_deferred_ktx2(out, skip_basisu=skip_basisu)
                    v_json = out / "verify.json"
                    v_cmd = [
                        sys.executable, str(BAKE_DIR / "verify_bake.py"),
                        "--dir", str(out),
                        "--source-glb", str(model_path),
                        "--phone-budget-kb", str(phone_budget_kb),
                        "--json-out", str(v_json),
                    ]
                    if acfg.get("checkExtrasNodes"):
                        v_cmd += ["--check-extras-nodes", ",".join(acfg["checkExtrasNodes"])]
                    if skip_basisu:
                        v_cmd.append("--skip-basisu")
                    p = subprocess.run(v_cmd, cwd=str(proj_root))
                    if v_json.exists():
                        verify_report = json.loads(v_json.read_text())
                    if p.returncode != 0 or not verify_report or verify_report.get("verdict") != "pass":
                        verdict = "review"
                        step_records.append(dict(step="verify", mode="cpu", status="fail",
                                                 returncode=p.returncode, verify=verify_report,
                                                 elapsed_s=round(time.monotonic() - ts, 3)))
                    else:
                        step_records.append(dict(step="verify", mode="cpu", status="ok",
                                                 phone_1k_bytes=b1k, desktop_2k_bytes=b2k,
                                                 verify=verify_report, elapsed_s=round(time.monotonic() - ts, 3)))

            if digest(model_path) != model_sha:
                raise ValueError(f"Source GLB changed during bake: {model_path}")

        report = dict(
            schema="capture-room-bake-v1",
            project=cfg["id"],
            area=area_id,
            mode="dry-run" if dry_run else "run",
            verdict=verdict,
            early_stop=early_stop,
            config_sha256=config_digest(cfg),
            spec_sha256=digest(spec_path),
            areas_config_sha256=areas_cfg_sha,
            source_glb=str(model_path),
            source_glb_sha256=model_sha,
            gpu_queue=str(gpu_queue) if gpu_queue else None,
            max_ticket_minutes=max_ticket_min,
            gpu_tickets_submitted=gpu_tickets_submitted,
            steps=step_records,
            light_report=light_report_path,
            verify=verify_report,
            elapsed_s=round(time.monotonic() - t0, 3),
        )
        write_report(out / "bake.json", report)
        final = base / run_id
        out.rename(final)

    print(f"bake ({area_id}, {'dry-run' if dry_run else 'run'}): {verdict}; "
          f"gpu_tickets={gpu_tickets_submitted}; steps={','.join(step_list)}; {final / 'bake.json'}", flush=True)
    if verdict == "review":
        raise ValueError(f"Room bake requires review ({early_stop or 'verify failed'}): {final / 'bake.json'}")
    return final / "bake.json"

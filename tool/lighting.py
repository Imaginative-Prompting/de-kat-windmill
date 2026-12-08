"""Fit photographed light sources on an existing linear basis and measure the resulting view."""
from argparse import Namespace
from contextlib import redirect_stdout
import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic
from uuid import uuid4

import cv2
import numpy as np
from PIL import Image

from ingest import config_digest, digest, write_report
from inventory import check_exposure

BAKE = Path(__file__).resolve().parent / "bake"
sys.path.insert(0, str(BAKE))
import fit_area_lights


def grid_compare(ref_srgb, pred_srgb, regions=None):
    """Compare two [0,1] sRGB images on the 6x6 regional grid plus luminance percentiles."""
    h, w = pred_srgb.shape[:2]
    if ref_srgb.shape[:2] != (h, w):
        ref_u8 = np.rint(np.clip(ref_srgb, 0, 1) * 255).astype(np.uint8)
        ref_srgb = np.asarray(Image.fromarray(ref_u8).resize((w, h), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    luma = lambda a: (0.2126 * a[..., 0] + 0.7152 * a[..., 1] + 0.0722 * a[..., 2]) * 255.0
    ref_y, pred_y = luma(ref_srgb), luma(pred_srgb)
    grid = 6
    ch, cw = max(1, h // grid), max(1, w // grid)
    rh, rw = ch * grid, cw * grid
    ref_cells = ref_y[:rh, :rw].reshape(grid, ch, grid, cw).mean(axis=(1, 3))
    pred_cells = pred_y[:rh, :rw].reshape(grid, ch, grid, cw).mean(axis=(1, 3))
    rel = (pred_cells - ref_cells) / np.maximum(ref_cells, 15.0)
    within_15 = int(np.sum(np.abs(rel) <= 0.15))
    ref_pct = [float(x) for x in np.percentile(ref_y, [10, 50, 90])]
    pred_pct = [float(x) for x in np.percentile(pred_y, [10, 50, 90])]
    out = dict(
        within_15_count=within_15,
        total_cells=grid * grid,
        mean_abs_rel_pct=round(float(np.mean(np.abs(rel)) * 100.0), 2),
        max_abs_rel_pct=round(float(np.max(np.abs(rel)) * 100.0), 2),
        ref_luma_p10_p50_p90=[round(x, 1) for x in ref_pct],
        pred_luma_p10_p50_p90=[round(x, 1) for x in pred_pct],
        median_luma_diff=round(abs(pred_pct[1] - ref_pct[1]), 2),
        ref_clip_pct=round(float(np.mean(np.max(ref_srgb, axis=-1) >= 0.992) * 100.0), 2),
        pred_clip_pct=round(float(np.mean(np.max(pred_srgb, axis=-1) >= 0.992) * 100.0), 2),
    )
    if regions:
        reg_stats = {}
        for rname, box in regions.items():
            x0, y0, x1, y1 = box
            ry = ref_y[int(y0 * h):max(int(y0 * h) + 1, int(y1 * h)), int(x0 * w):max(int(x0 * w) + 1, int(x1 * w))]
            py = pred_y[int(y0 * h):max(int(y0 * h) + 1, int(y1 * h)), int(x0 * w):max(int(x0 * w) + 1, int(x1 * w))]
            reg_stats[rname] = dict(ref_mean=round(float(ry.mean()), 1), pred_mean=round(float(py.mean()), 1),
                                    diff=round(float(py.mean() - ry.mean()), 1))
        out["regions"] = reg_stats
    return out


def _eval_held_out_camera(ho, idx, primary_media, primary_exposure, fitted_lights, inv, root, work, recipe_dir, output):
    exp = ho["exposure"]
    m = next((row for row in inv["media"] if row["id"] == exp["media"]), None)
    if not m or digest(root / m["file"]) != m["sha256"]:
        raise ValueError(f"Held-out light original {exp.get('media')} missing or changed")
    if m["id"] == primary_media["id"] and (m["kind"] == "photo" or exp.get("frame") == primary_exposure.get("frame")):
        raise ValueError("Held-out lighting camera must be a different exposure from the fitting camera")
    ref = (recipe_dir / ho["reference"]).resolve(strict=True)
    verified_exp = reference_exposure(work, m, ref, exp)
    ref_srgb = np.asarray(Image.open(ref).convert("RGB"), dtype=np.float32) / 255.0
    tag = ho.get("id") or f"cam-{idx}"
    if ("basis" in ho) == ("rendered" in ho):
        raise ValueError(f"Held-out light camera {tag}: supply either 'basis' or 'rendered'")
    before_diff = None
    extra = {}
    if "basis" in ho:
        ho_base = (recipe_dir / ho["basis"]).resolve(strict=True)
        ho_meta = json.loads((ho_base / "meta.json").read_text())
        h, w = int(ho_meta["height"]), int(ho_meta["width"])
        sky_raw = np.load(ho_base / "world_sky.npy").astype(np.float64)
        if sky_raw.shape != (h, w, 3) or not np.all(np.isfinite(sky_raw)):
            raise ValueError(f"Held-out camera {tag}: invalid world_sky basis")
        raws = [sky_raw]
        ho_hashes = {"world_sky": digest(ho_base / "world_sky.npy")}
        for entry in ho_meta["basis"]:
            src = ho_base / f"{entry['id']}.npy"
            arr = np.load(src).astype(np.float64)
            if arr.shape != (h, w, 3) or not np.all(np.isfinite(arr)):
                raise ValueError(f"Held-out camera {tag}: invalid basis {entry['id']}")
            ho_hashes[entry["id"]] = digest(src)
            raws.append(arr)
        emissive_est = np.minimum.reduce(raws)
        sky = np.maximum(sky_raw - emissive_est, 0.0)
        orig_exp = float(ho_meta["orig_exposure_scale"])
        base_tm_exp = float(ho_meta.get("base_tm_exp", 1.0))
        before_lin = (sky + emissive_est) * orig_exp
        after_lin = (sky + emissive_est) * orig_exp
        for entry, raw in zip(ho_meta["basis"], raws[1:]):
            arr = np.maximum(raw - emissive_est, 0.0)
            col0 = np.array(entry["orig_color"], dtype=np.float64)
            before_lin = before_lin + arr * (orig_exp * (entry["orig_power_w"] / entry["ref_power_w"])) * col0[None, None, :]
            if entry["id"] in fitted_lights:
                fit = fitted_lights[entry["id"]]
                pw = float(fit["power_w"])
                col = np.array(fit.get("color", entry["orig_color"]), dtype=np.float64)
            else:
                pw = float(entry["orig_power_w"])
                col = col0
            after_lin = after_lin + arr * (orig_exp * (pw / entry["ref_power_w"])) * col[None, None, :]
        before_srgb = fit_area_lights.khronos_pbr_neutral_to_srgb(before_lin * base_tm_exp).astype(np.float32)
        pred_srgb = fit_area_lights.khronos_pbr_neutral_to_srgb(after_lin * base_tm_exp).astype(np.float32)
        before_diff = grid_compare(ref_srgb, before_srgb, ho.get("regions"))
        after_diff = grid_compare(ref_srgb, pred_srgb, ho.get("regions"))
        Image.fromarray(np.rint(before_srgb * 255).astype(np.uint8)).save(output / f"heldout-{idx}-before.png")
        Image.fromarray(np.rint(pred_srgb * 255).astype(np.uint8)).save(output / f"heldout-{idx}-predicted.png")
        ref_res = np.asarray(Image.open(ref).convert("RGB").resize((w, h), Image.Resampling.LANCZOS), dtype=np.uint8)
        sep = np.full((h, 4, 3), [213, 94, 0], dtype=np.uint8)
        Image.fromarray(np.concatenate([ref_res, sep, np.rint(before_srgb * 255).astype(np.uint8), sep,
                                        np.rint(pred_srgb * 255).astype(np.uint8)], axis=1)).save(output / f"heldout-{idx}-compare.png")
        extra = dict(mode="basis", basis_manifest_sha256=digest(ho_base / "meta.json"), basis_sha256=ho_hashes,
                     before_file=f"heldout-{idx}-before.png", predicted_file=f"heldout-{idx}-predicted.png")
    else:
        rend = (recipe_dir / ho["rendered"]).resolve(strict=True)
        pred_im = Image.open(rend).convert("RGB")
        pred_srgb = np.asarray(pred_im, dtype=np.float32) / 255.0
        after_diff = grid_compare(ref_srgb, pred_srgb, ho.get("regions"))
        w, h = pred_im.size
        ref_res = np.asarray(Image.open(ref).convert("RGB").resize((w, h), Image.Resampling.LANCZOS), dtype=np.uint8)
        sep = np.full((h, 4, 3), [213, 94, 0], dtype=np.uint8)
        Image.fromarray(np.concatenate([ref_res, sep, np.asarray(pred_im, dtype=np.uint8)], axis=1)).save(
            output / f"heldout-{idx}-compare.png")
        extra = dict(mode="rendered", rendered_sha256=digest(rend))
    min_cells = int(ho.get("min_within_15_cells", 18))
    max_med = float(ho.get("max_median_luma_diff", 25.0))
    ok = bool(after_diff["within_15_count"] >= min_cells and after_diff["median_luma_diff"] <= max_med)
    return dict(id=tag, media=m["id"], original_sha256=m["sha256"], reference_sha256=digest(ref),
                exposure=verified_exp, before=before_diff, after=after_diff,
                compare_file=f"heldout-{idx}-compare.png",
                thresholds=dict(min_within_15_cells=min_cells, max_median_luma_diff=max_med),
                within_tolerance=ok, **extra)


def reference_exposure(work, media, ref, exposure):
    problem = check_exposure(exposure,media,work,{})
    if problem:
        raise ValueError(problem)
    if media["kind"] == "photo":
        if digest(ref) != media["sha256"]:
            raise ValueError("Use the declared still original as the lighting reference")
        return {"photo_sha256":media["sha256"]}
    path = work/"frames"/media["id"]/("v1-"+media["sha256"])
    if digest(path/"thumbs.npy") != json.loads((path/"checksums.json").read_text())["thumbs_npy"]:
        raise ValueError("Lighting reference thumbnails have changed")
    thumbs = np.load(path/"thumbs.npy",mmap_mode="r")
    native = cv2.imread(str(ref),cv2.IMREAD_GRAYSCALE)
    if native is None or list(native.shape[::-1]) != media["display_size"]:
        raise ValueError("Supply a native displayed reference matching the original video")
    small = cv2.resize(native,(thumbs.shape[2],thumbs.shape[1]),interpolation=cv2.INTER_AREA).reshape(-1)
    if np.std(small) < 1:
        raise ValueError("Reference lacks detail to identify its exposure")
    def correlation(frame):
        a = frame.astype(float).ravel()
        return np.corrcoef(a,small)[0,1] if a.std()>0 else -1
    scores = np.array([correlation(t) for t in thumbs])
    i = int(scores.argmax())
    runners = np.delete(scores,i)
    margin = float(scores[i]-max(runners,default=-1))
    if i != exposure["frame"] or scores[i]<.95 or margin<.005:
        raise ValueError(f"Lighting reference exposure ambiguous or incorrect: best ordinal {i}, correlation {scores[i]:.4f}, margin {margin:.4f}")
    return dict(frame=i,pts=exposure.get("pts"),correlation=float(scores[i]),margin=margin)


def calibrate(cfg, root, work, recipe):
    start = monotonic()
    spec = json.loads(recipe.read_text())
    area = spec["area"]
    if not re.fullmatch(r"[A-Za-z0-9_-]+",area):
        raise ValueError("Choose an area identifier")
    if not all(np.isfinite(spec[k]) and spec[k]>0 for k in ("max_window_w","max_lamp_w")):
        raise ValueError("Specify finite positive source-power limits")
    if not spec["observed_sources"] or any(not isinstance(v,str) or not v.strip() for v in spec["observed_sources"].values()):
        raise ValueError("Identify the observed opening or fixture for every variable light")
    base = (recipe.parent/spec["basis"]).resolve()
    ref = (recipe.parent/spec["reference"]).resolve()
    inv = json.loads((work/"ingest.json").read_text())
    if inv["config_sha256"] != config_digest(cfg):
        raise ValueError("Run ingest on this config first")
    media = next((m for m in inv["media"] if m["id"]==spec["exposure"]["media"]),None)
    if not media or digest(root/media["file"]) != media["sha256"]:
        raise ValueError("The original light reference is missing or changed")
    exposure = reference_exposure(work,media,ref,spec["exposure"])
    meta = json.loads((base/"meta.json").read_text())
    entries = [b["id"] for b in meta["basis"]]
    if (meta["area"]!=area or len(set(entries))!=len(entries) or
        any(not re.fullmatch(r"[A-Za-z0-9_-]+",s) for s in entries) or
        set(spec["observed_sources"])-set(entries)):
        raise ValueError("Light IDs and area must match the supplied basis")
    out = work/"light"/area
    out.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=out) as td:
        temp = Path(td)
        private = temp/"local/bake"/("basis_"+area)
        private.mkdir(parents=True)
        hashes = {}
        for name in ["world_sky",*entries]:
            source = base/(name+".npy")
            arr = np.load(source,mmap_mode="r")
            if arr.shape!=(meta["height"],meta["width"],3) or not np.all(np.isfinite(arr)):
                raise ValueError("Invalid linear RGB basis: "+name)
            hashes[name] = digest(source)
            (private/source.name).symlink_to(source)
        (private/"meta.json").write_text(json.dumps({**meta,"ref_image":str(ref)}))
        output = temp/"result"
        output.mkdir()
        # The upstream numerical solve writes relative to its root. Give this run a
        # private root so original bakes, source settings and proof files stay intact.
        previous = fit_area_lights.REPO_ROOT
        try:
            fit_area_lights.REPO_ROOT = temp
            with (output/"fit.log").open("w") as f, redirect_stdout(f):
                fit_area_lights.run_solve(Namespace(area=area,out_suffix="",fix_exposure=True,
                    fix_neighbors=True,only_ids=",".join(spec["observed_sources"]),large_area_weights="",
                    max_win_w=spec["max_window_w"],max_lamp_w=spec["max_lamp_w"],face_mask=""))
        finally:
            fit_area_lights.REPO_ROOT = previous
        for name in ("fit_result.json","before_fit.png","predicted_fit.png"):
            (private/name).rename(output/name)
        result = json.loads((output/"fit_result.json").read_text())
        if set(result["lights"]) != set(spec["observed_sources"]):
            raise ValueError("Some observed sources had no usable illumination basis")
        verifier = None
        if "bake" in spec:
            directory = (recipe.parent/spec["bake"]).resolve()
            source = (recipe.parent/spec["source_model"]).resolve()
            r = subprocess.run([sys.executable,"-B",str(BAKE/"verify_bake.py"),"--dir",directory,"--source-glb",source],
                               stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
            (output/"verify-bake.log").write_text(r.stdout)
            manifest = json.loads((directory/"manifest.json").read_text())
            source_checked = digest(source)
            recorded_source = manifest.get("source_sha256")
            source_hash_status = ("missing" if not recorded_source
                                  else "matched" if recorded_source == source_checked else "mismatch")
            verifier = dict(asset_check_exit=r.returncode, source_checked=source_checked,
                            manifest_sha256=digest(directory/"manifest.json"),
                            baked_glb_sha256=digest(directory/Path(manifest["glb"]["url"]).name),
                            recorded_source_sha256=recorded_source,
                            source_hash_status=source_hash_status)
        held_out_results = []
        for idx, ho in enumerate(spec.get("held_out") or [], start=1):
            held_out_results.append(_eval_held_out_camera(
                ho, idx, media, spec["exposure"], result["lights"], inv, root, work, recipe.parent, output))
        held_out_failed = any(not h["within_tolerance"] for h in held_out_results)
        bake_mismatch = bool(verifier and verifier["source_hash_status"] == "mismatch")
        if held_out_failed or bake_mismatch or (verifier and verifier["asset_check_exit"]):
            verdict = "review"
        elif held_out_results and (not verifier or verifier["source_hash_status"] == "matched"):
            verdict = "pass"
        else:
            verdict = "calibration candidate"
        record=dict(project=cfg["id"],area=area,verdict=verdict,recipe_sha256=digest(recipe),
                    reference_sha256=digest(ref),original_sha256=media["sha256"],exposure=exposure,
                    basis_sha256=hashes, basis_manifest_sha256=digest(base/"meta.json"),elapsed_s=monotonic()-start,
                    observed_sources=spec["observed_sources"],fixed_lights=sorted(set(entries)-set(result["lights"])),
                    before=result["before_diff"],after=result["diff"],held_out=held_out_results,bake=verifier,
                    review="Check an independent camera on the exact baked geometry before adoption.")
        write_report(output/"light.json",record)
        target = out/("run-"+uuid4().hex[:12])
        output.rename(target)
    print(f"{area}: {verdict}; {result['diff']['within_15_count']}/36 cells within 15% on fitted exposure; "
          f"{len(held_out_results)} held-out camera(s); {target/'light.json'}")
    if verifier and verifier["asset_check_exit"]:
        raise ValueError("Bake asset checks failed; see verify-bake.log")
    if bake_mismatch:
        raise ValueError(f"Bake manifest source_sha256 differs from {spec['source_model']}")
    if held_out_failed:
        raise ValueError(f"Held-out lighting proof requires review: {target/'light.json'}")

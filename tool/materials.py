"""Rectify a filmed surface and derive a local material using the production material functions."""
import io
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np
import cv2
from PIL import Image, ImageCms, ImageOps

from ingest import config_digest, digest, write_report
from inventory import check_exposure

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools/materials"))
sys.path.insert(0, str(REPO / "tools/texture"))
from build_wp21_footage_pbr import derive_pbr_maps, even_lighting
from rectify import camera_frame, metric_rectangle, raster_size, rectify_pixels, rectify_world


def tile_edges(rgb):
    # At each external join use adjacent samples from the interior of the patch.
    # A separate feather per axis preserves the centre and also joins the corners.
    for axis in (0, 1):
        n = rgb.shape[axis]
        distance = np.minimum(np.arange(n), np.arange(n)[::-1])
        weight = np.clip(distance / max(1, .2*n), 0, 1).astype(np.float32)
        weight = weight*weight*(3-2*weight)
        weight = weight[:,None,None] if axis == 0 else weight[None,:,None]
        rgb = weight*rgb + (1-weight)*np.roll(rgb, n//2, axis=axis)
    return rgb


def srgb_photo(path):
    with Image.open(path) as original:
        im = ImageOps.exif_transpose(original)
        profile = im.info.get("icc_profile")
        if profile:
            im = ImageCms.profileToProfile(im, ImageCms.ImageCmsProfile(io.BytesIO(profile)),
                                           ImageCms.createProfile("sRGB"),outputMode="RGB")
        else:
            im = im.convert("RGB")
        return np.asarray(im), "embedded ICC to sRGB" if profile else "untagged RGB treated as sRGB"


def video_image(path, row, recipe, work, tmp):
    if not all(row["colour"].get(k) == "bt709" for k in ("color_transfer","color_space","color_primaries")):
        raise ValueError("This extractor needs a BT.709 source; supply a colour-managed capture conversion for other encodings")
    # Select by presentation ordinal using the CPU decoder and colour transform
    # from tools/projection/frames.py. capture.mjs already set nice 10.
    target = tmp / "native.png"
    filters = (f"select=eq(n\\,{recipe['frame']}),"
               "colorspace=all=bt709:trc=iec61966-2-1:format=yuv444p,format=rgb24")
    cmd = ["ffmpeg","-nostdin","-hide_banner","-v","error","-threads","2","-i",str(path),"-an",
           "-vf",filters,"-frames:v","1","-threads","1",str(target)]
    subprocess.run(cmd,check=True)
    with Image.open(target) as im:
        return np.asarray(im.convert("RGB")), "BT.709 to sRGB, native display orientation"


def sample_surface(image, media, recipe, directory):
    if ("quad_px" in recipe) == ("world_quad_m" in recipe):
        raise ValueError("Supply one native pixel quad or one world-space quad")
    if "quad_px" in recipe:
        size = raster_size(recipe["size_m"],recipe["metres_per_pixel"])
        return rectify_pixels(image,recipe["quad_px"],size), {"size_m":recipe["size_m"]}
    camera_path = directory / recipe["camera"]
    if digest(camera_path) != recipe["camera_sha256"]:
        raise ValueError("The registered camera file has changed")
    camera, row, k, dist = camera_frame(camera_path,recipe["frame"])
    if Path(camera["clip"]).name != Path(media["file"]).name:
        raise ValueError("The solved camera belongs to another clip")
    if abs(recipe["time_s"]-row["seconds"]) > .0001:
        raise ValueError("The solved camera belongs to another exposure")
    rectangle, metres = metric_rectangle(recipe["world_quad_m"])
    size = raster_size(metres,recipe["metres_per_pixel"])
    observed, pixels = rectify_world(image,rectangle,size,camera,row,k,dist)
    controls = []
    for point in recipe["image_controls"]:
        xyz = np.array(point["xyz_m"],dtype=float).reshape(1,3)
        target = np.array(point["pixel"],dtype=float).reshape(2)
        projected = cv2.projectPoints(xyz,np.array(row["rvec"]),np.array(row["tvec"]),k,dist)[0].reshape(2)
        error = float(np.linalg.norm(projected-target))
        tolerance = float(point["tolerance_px"])
        if not np.isfinite(error+tolerance) or tolerance<=0 or error>tolerance:
            raise ValueError(f"Projected control {point['feature']} misses its source pixel by {error:.2f} px")
        controls.append(dict(feature=point["feature"],residual_px=error,tolerance_px=tolerance))
    if not controls:
        raise ValueError("Check the projected patch against visible image landmarks")
    return observed, dict(size_m=metres.tolist(),world_quad_m=rectangle.tolist(),quad_px=pixels.tolist(),
                          camera_sha256=recipe["camera_sha256"],camera_status=row.get("status"),
                          camera_rms_native_px=row.get("rms_px_4k"),controls=controls)


def _evaluate_held_out(ho, idx, primary_media, primary_recipe, primary_obs, albedo, inv, root, work, recipe_dir, tmp, output):
    m = next((row for row in inv["media"] if row["id"] == ho["media"]), None)
    if not m or digest(root / m["file"]) != m["sha256"]:
        raise ValueError(f"Held-out original {ho.get('media')} missing or changed; run ingest")
    if m["id"] == primary_media["id"] and (m["kind"] == "photo" or ho.get("frame") == primary_recipe.get("frame")):
        raise ValueError("Held-out material view must be a different exposure from the extraction frame")
    err = check_exposure(ho, m, work, {}, require_frame=True)
    if err:
        raise ValueError(f"Held-out view {idx}: {err}")
    img, colour = (srgb_photo(root / m["file"]) if m["kind"] == "photo"
                   else video_image(root / m["file"], m, ho, work, tmp))
    if list(img.shape[1::-1]) != m["display_size"]:
        raise ValueError(f"Held-out view {idx}: decoded raster differs from annotation size")
    height, width = primary_obs.shape[:2]
    size = (width, height)
    if "quad_px" in ho:
        ho_obs = rectify_pixels(img, ho["quad_px"], size)
        meta = {"quad_px": ho["quad_px"]}
    elif "camera" in ho and "world_quad_m" in primary_recipe:
        merged = {**ho, "world_quad_m": primary_recipe["world_quad_m"],
                  "metres_per_pixel": primary_recipe["metres_per_pixel"]}
        ho_obs, meta = sample_surface(img, m, merged, recipe_dir)
        if ho_obs.shape[:2] != (height, width):
            ho_obs = cv2.resize(ho_obs, size, interpolation=cv2.INTER_AREA)
    else:
        raise ValueError(f"Held-out view {idx}: supply quad_px or a registered camera for world_quad_m")
    gain = np.asarray(primary_recipe.get("white_balance_gain", [1, 1, 1]), float)
    strength = primary_recipe["delight_strength"]
    ho_even = even_lighting(ho_obs.astype(np.float32) / 255.0, strength=strength, wb_gain=gain)
    prim_f = primary_obs.astype(np.float32) / 255.0
    ho_f = ho_obs.astype(np.float32) / 255.0
    exposure_ratio = float(np.mean(ho_f) / max(float(np.mean(prim_f)), 1e-6))
    scale = float(np.mean(albedo) / max(float(np.mean(ho_even)), 1e-6))
    matched = np.clip(ho_even * scale, 0.0, 1.0)
    diff = np.abs(albedo - matched)
    mean_abs = float(np.mean(diff))
    p95_abs = float(np.percentile(diff, 95))
    obs_diff = float(np.mean(np.abs(prim_f - ho_f)))
    y_a = (0.2126 * albedo[..., 0] + 0.7152 * albedo[..., 1] + 0.0722 * albedo[..., 2]).ravel()
    y_b = (0.2126 * matched[..., 0] + 0.7152 * matched[..., 1] + 0.0722 * matched[..., 2]).ravel()
    if float(np.std(y_a)) < 1e-4 and float(np.std(y_b)) < 1e-4:
        corr = 1.0
    elif float(np.std(y_a)) < 1e-4 or float(np.std(y_b)) < 1e-4:
        corr = 0.0
    else:
        corr = float(np.corrcoef(y_a, y_b)[0, 1])
    tol_rgb = float(ho.get("tolerance_mean_rgb_01", 0.15))
    tol_corr = float(ho.get("tolerance_min_corr", 0.35))
    ok = bool(np.isfinite(mean_abs + corr) and mean_abs <= tol_rgb and corr >= tol_corr)
    tag = ho.get("id") or f"view-{idx}"
    obs_path = output / f"heldout-{idx}-observed.png"
    cmp_path = output / f"heldout-{idx}-compare.png"
    Image.fromarray(ho_obs).save(obs_path)
    albedo_u8 = np.rint(albedo * 255.0).astype(np.uint8)
    sep = np.full((height, 4, 3), [213, 94, 0], dtype=np.uint8)
    Image.fromarray(np.concatenate([primary_obs, sep, albedo_u8, sep, ho_obs], axis=1)).save(cmp_path)
    return dict(id=tag, media=m["id"], source_sha256=m["sha256"], frame=ho.get("frame"),
                source_colour=colour, surface=meta, observed_file=obs_path.name, compare_file=cmp_path.name,
                observed_mean_abs_rgb_01=obs_diff, albedo_mean_abs_rgb_01=mean_abs,
                p95_abs_rgb_01=p95_abs, exposure_ratio=exposure_ratio, luminance_corr=corr,
                tolerance_mean_rgb_01=tol_rgb, tolerance_min_corr=tol_corr, within_tolerance=ok)


def build_material(cfg, root, work, path):
    r = json.loads(path.read_text())
    inv = json.loads((work/"ingest.json").read_text())
    if inv["config_sha256"] != config_digest(cfg):
        raise ValueError("Run ingest on this config first")
    m = next((m for m in inv["media"] if m["id"]==r["media"]),None)
    if not m or digest(root/m["file"]) != m["sha256"]:
        raise ValueError("Original missing or changed; run ingest")
    base = work/"materials"
    base.mkdir(parents=True,exist_ok=True)
    if r["mode"] not in ("tile","patch") or not r["surface"].strip() or not r["scale_basis"].strip():
        raise ValueError("Specify tile or patch, the visible surface and the basis for its size")
    error = check_exposure(r,m,work,{})
    if error:
        raise ValueError(error)
    gain = np.asarray(r.get("white_balance_gain",[1,1,1]),float)
    low,high = r["roughness_range"]
    strength, normal = r["delight_strength"], r["normal_rms"]
    if (gain.shape!=(3,) or not np.all(np.isfinite(gain) & (gain>0)) or not 0<=low<=high<=1 or
        not 0<=strength<=1 or not 0<=normal<=127.5):
        raise ValueError("Invalid white balance, roughness, normal or de-lighting settings")
    held_out_failed = False
    with TemporaryDirectory(dir=base) as tmp_dir:
        tmp = Path(tmp_dir)
        img,colour = (srgb_photo(root/m["file"]) if m["kind"]=="photo" else video_image(root/m["file"],m,r,work,tmp))
        if list(img.shape[1::-1]) != m["display_size"]:
            raise ValueError("Decoded raster differs from the annotation coordinate system")
        observed, surface = sample_surface(img,m,r,path.parent)
        height,width = observed.shape[:2]
        even = even_lighting(observed.astype(np.float32)/255,strength=strength,wb_gain=gain)
        albedo = tile_edges(even) if r["mode"]=="tile" else even
        normals,roughness,ao,_ = derive_pbr_maps(albedo,None,low,high,normal,wrap=r["mode"]=="tile")
        orm = np.stack((ao,roughness,np.zeros_like(ao)),axis=-1)
        output = tmp/"bundle"
        output.mkdir()
        Image.fromarray(observed).save(output/"observed.png")
        hashes = {}
        for name,image in [("albedo",albedo),("normal",normals),("orm",orm)]:
            if not np.isfinite(image).all() or np.min(image)<0 or np.max(image)>1:
                raise ValueError(f"Invalid {name} map")
            dest = output/(name+".png")
            Image.fromarray(np.rint(image*255).astype(np.uint8)).save(dest)
            hashes[name]=digest(dest)
        held_out_results = []
        for idx, ho in enumerate(r.get("held_out") or [], start=1):
            held_out_results.append(_evaluate_held_out(
                ho, idx, m, r, observed, albedo, inv, root, work, path.parent, tmp, output))
        if not held_out_results:
            verdict = "candidate"
        elif all(h["within_tolerance"] for h in held_out_results):
            verdict = "pass"
        else:
            verdict = "review"
            held_out_failed = True
        record=dict(project=cfg["id"],verdict=verdict,source_sha256=m["sha256"],recipe_sha256=digest(path),recipe=r,
                    source_colour=colour,sampled_surface=surface,output_size=[width,height],map_sha256=hashes,
                    observed_sha256=digest(output/"observed.png"),normal_convention="OpenGL",
                    orm_channels=["occlusion","roughness","metallic (nonmetal)"],
                    provenance="Rectified observed RGB; albedo illumination levelled in linear light. Surface response derived from image detail and recipe estimates.",
                    seam_mean_rgb_01=dict(x=float(np.mean(abs(albedo[:,0]-albedo[:,-1]))),
                                          y=float(np.mean(abs(albedo[0]-albedo[-1])))),
                    held_out=held_out_results,
                    review="Compare observed/albedo and rendered held-out views before adopting")
        write_report(output/"material.json",record)
        final=base/("run-"+uuid4().hex[:12])
        output.rename(final)
    print(f"{r['surface']}: {verdict}; {width}×{height} {r['mode']}; {len(held_out_results)} held-out view(s). {final/'material.json'}")
    if held_out_failed:
        raise ValueError(f"Held-out material check requires review: {final/'material.json'}")

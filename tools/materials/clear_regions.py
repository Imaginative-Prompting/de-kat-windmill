#!/usr/bin/env python3
"""Clear what the published media may not carry from the footage-derived maps: people, pictures by others
(photographs, a painting, a tile picture, two logo signs, a picture on a screen, prints, a map) that the footage caught
on the mill's walls, and two captions written for a sign rather than read from it. Every region is recorded in
assets/materials/cleared.json: what it held, and how it is cleared.

  plane    The region becomes a plain surface: per color channel, a plane a + b*x + c*y fitted to the region's samples
           (the wall, board or backing around it; outliers dropped), plus fine grain of the samples' own spread. No pixel
           inside the region is read, so nothing of what it held remains, and the normal map there goes flat.
  inpaint  A small region (a distant passer-by) is filled from its surroundings with OpenCV's Telea inpainting; its
           own pixels are discarded.

A map with "from_atlas" takes its regions from an atlas it is pasted into (gf-south-cabinets and gf-east-ne-boards are
the two halves of gf-displays-atlas, drive-krommenie-board and drive-wall-panorama are cells of signs-atlas, and
gf-east-partition is the top half of gf-partitions): each atlas region that falls in "box" is mapped back into the
source's pixels.

    python3 tools/materials/clear_regions.py --library <dir> --public app/public [--sheet <png>]
    python3 tools/materials/clear_regions.py --library <dir> --public app/public --reproduce

--library is a folder laid out like assets/materials, holding the source PNGs; the listed maps' basecolor and normal
PNGs (2K and 1K) are rewritten there. --public is the app's public folder; each listed map's shipped tiers are
re-encoded there with the settings its own builder used (its "recipe"). Both targets are explicit; there is no default.
--reproduce writes nothing: it encodes each map's tiers from the library as it stands and compares them with --public,
to prove a recipe on an uncleared library. --sheet writes a before|after picture of every region.

Run it after the materials it lists are built (docs/BUILDING.md, step 3), then rebuild the surface relief
(tools/materials/build_surface_relief.py --source-root <the checkout that holds the library>), whose cells are derived
from these normal maps.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
RECORD = ROOT / "assets/materials/cleared.json"
sys.path.insert(0, str(ROOT / "tools/materials"))
import register_exterior_projected as reg_ext  # noqa: E402  (the encoder build_r10_atlases.py uses)
from build_wp21d_surroundings_pbr import encode_ktx2 as surroundings_encode  # noqa: E402  (the skyline's desktop tiers)

FLAT_NORMAL = np.array([128, 128, 255], np.uint8)
SIZE = 2048


# ---- the record ---------------------------------------------------------------------------------------------------

def load_record(path: Path = RECORD) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))["maps"]


def region_mask(region: dict, shape: tuple[int, int]) -> np.ndarray:
    m = np.zeros(shape, np.uint8)
    for x0, y0, x1, y1 in region.get("rects", []):
        m[y0:y1, x0:x1] = 1
    for poly in region.get("polys", []):
        cv2.fillPoly(m, [np.round(np.array(poly, np.float64)).astype(np.int32)], 1)
    return m.astype(bool)


def sample_mask(region: dict, shape: tuple[int, int]) -> np.ndarray:
    m = np.zeros(shape, bool)
    for x0, y0, x1, y1 in region.get("samples", []):
        m[y0:y1, x0:x1] = True
    return m


def atlas_regions_for(entry: dict, maps: list[dict]) -> list[dict]:
    """A source pasted into an atlas: the atlas's regions inside `box`, in the source's own pixels. The atlas holds the
    source resized to the box (tools/materials/build_r10_atlases.py, paste_with_gutter), so the map is a scale and a
    shift per axis."""
    link = entry["from_atlas"]
    atlas = next(m for m in maps if m["material"] == entry["material"] and m["variant"] == link["variant"])
    bx0, by0, bx1, by1 = link["box"]
    sx, sy = SIZE / (bx1 - bx0), SIZE / (by1 - by0)

    def rect(r, outward=True):
        # A region rounds outward to whole pixels, so it covers every pixel it touches; a sample rounds inward, so a
        # sample drawn against a region's edge stays clear of it. The 1e-6 keeps an exact edge, such as
        # 504 * 2048 / 1008, from rounding a pixel either way.
        lo, hi, e = (np.floor, np.ceil, 1e-6) if outward else (np.ceil, np.floor, -1e-6)
        x0, y0, x1, y1 = r
        return [int(lo((max(x0, bx0) - bx0) * sx + e)), int(lo((max(y0, by0) - by0) * sy + e)),
                int(hi((min(x1, bx1) - bx0) * sx - e)), int(hi((min(y1, by1) - by0) * sy - e))]

    def inside(r):
        return r[0] < bx1 and r[2] > bx0 and r[1] < by1 and r[3] > by0

    out = []
    for reg in atlas["regions"]:
        rects = [rect(r) for r in reg.get("rects", []) if inside(r)]
        polys = [[[(x - bx0) * sx, (y - by0) * sy] for x, y in p] for p in reg.get("polys", [])
                 if inside([min(x for x, _ in p), min(y for _, y in p), max(x for x, _ in p), max(y for _, y in p)])]
        if not rects and not polys:
            continue
        samples = [s for s in (rect(r, outward=False) for r in reg.get("samples", []) if inside(r)) if s[2] > s[0] and s[3] > s[1]]
        out.append({**reg, "rects": rects, "polys": polys, "samples": samples})
    return out


def regions_of(entry: dict, maps: list[dict]) -> list[dict]:
    return atlas_regions_for(entry, maps) if "from_atlas" in entry else entry["regions"]


def check_record(maps: list[dict]) -> list[str]:
    """What is wrong with the record: regions off the image, samples that overlap a region (a second run would then
    read a cleared pixel), plane regions without samples, unknown recipes or fills."""
    problems = []
    for entry in maps:
        name = f"{entry['material']}/{entry['variant']}"
        if entry["recipe"] not in RECIPES:
            problems.append(f"{name}: unknown recipe {entry['recipe']!r}")
        regions = regions_of(entry, maps)
        every = np.zeros((SIZE, SIZE), bool)
        for reg in regions:
            for x0, y0, x1, y1 in reg.get("rects", []) + reg.get("samples", []):
                if not (0 <= x0 < x1 <= SIZE and 0 <= y0 < y1 <= SIZE):
                    problems.append(f"{name}: {reg['what']}: rectangle {[x0, y0, x1, y1]} is off the image")
            every |= region_mask(reg, (SIZE, SIZE))
        for reg in regions:
            if reg["fill"] not in ("plane", "inpaint"):
                problems.append(f"{name}: {reg['what']}: unknown fill {reg['fill']!r}")
            if reg["fill"] == "plane":
                s = sample_mask(reg, (SIZE, SIZE))
                if not s.any():
                    problems.append(f"{name}: {reg['what']}: a plane region needs samples")
                elif (s & every).any():
                    problems.append(f"{name}: {reg['what']}: samples overlap a region ({int((s & every).sum())} px)")
    return problems


# ---- clearing -----------------------------------------------------------------------------------------------------

def fit_plane(img: np.ndarray, sel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per channel, a + b*x + c*y fitted to img[sel] by least squares, twice dropping samples more than 3 robust
    deviations off the fit. Returns the coefficients (3 x channels) and the robust spread of what was kept."""
    ys, xs = np.nonzero(sel)
    A = np.stack([np.ones(len(xs)), xs / SIZE, ys / SIZE], axis=1)
    vals = img[ys, xs].astype(np.float64)
    keep = np.ones(len(xs), bool)
    for _ in range(3):
        coef, *_ = np.linalg.lstsq(A[keep], vals[keep], rcond=None)
        res = vals - A @ coef
        mad = np.median(np.abs(res[keep] - np.median(res[keep], axis=0)), axis=0) * 1.4826 + 0.5
        keep = (np.abs(res) <= 3 * mad).all(axis=1)
    spread = np.median(np.abs(res[keep]), axis=0) * 1.4826
    return coef, spread


def clear_plane(img: np.ndarray, region: dict, seed: int) -> np.ndarray:
    mask = region_mask(region, img.shape[:2])
    coef, spread = fit_plane(img, sample_mask(region, img.shape[:2]))
    ys, xs = np.nonzero(mask)
    fill = np.stack([np.ones(len(xs)), xs / SIZE, ys / SIZE], axis=1) @ coef
    # Grain: the samples' own spread (at most 3 levels), as fine noise, so the plain surface reads as a surface.
    rng = np.random.default_rng(seed)
    noise = cv2.GaussianBlur(rng.standard_normal(img.shape[:2]).astype(np.float32), (0, 0), 0.6)
    noise /= max(float(noise.std()), 1e-6)
    fill += noise[ys, xs, None] * np.minimum(spread, 3.0)
    out = img.copy()
    out[ys, xs] = np.clip(np.round(fill), 0, 255).astype(np.uint8)
    return out


def clear_inpaint(img: np.ndarray, region: dict) -> np.ndarray:
    mask = region_mask(region, img.shape[:2]).astype(np.uint8)
    out = img.copy()
    rgb = np.ascontiguousarray(img[..., :3])
    out[..., :3] = cv2.inpaint(rgb, mask, 5, cv2.INPAINT_TELEA)
    return out


def seed_of(entry: dict, i: int) -> int:
    return zlib.crc32(f"{entry['material']}/{entry['variant']}/{i}".encode())


def clear_map(entry: dict, maps: list[dict], basecolor: np.ndarray, normal: np.ndarray | None):
    bc = basecolor.copy()
    nm = None if normal is None else normal.copy()
    for i, reg in enumerate(regions_of(entry, maps)):
        if reg["fill"] == "plane":
            bc[..., :3] = clear_plane(bc[..., :3], reg, seed_of(entry, i))
            if nm is not None:
                nm[region_mask(reg, nm.shape[:2])] = FLAT_NORMAL
        else:
            bc = clear_inpaint(bc, reg)
    return bc, nm


# ---- the tiers each map's own builder wrote -----------------------------------------------------------------------

def run(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def tiers_r10_atlas(files: dict, lib: Path, public: Path, out: Path) -> list[tuple[str, Path]]:
    """tools/materials/build_r10_atlases.py, save_atlas_variant: desktop 2K and 1K from the PNGs, phone and preview
    box-downscaled from the 2K arrays. Only basecolor and normal are written; the ORM is untouched."""
    written = []
    bc2k = np.asarray(Image.open(lib / files["png_2k"]["basecolor"]).convert("RGB"), np.float32) / 255.0
    nm2k = np.asarray(Image.open(lib / files["png_2k"]["normal"]).convert("RGB"), np.float32) / 255.0
    for ch, km in (("basecolor", "desktop_color"), ("normal", "desktop_normal")):
        for tier in ("ktx2_2k", "ktx2_1k"):
            dst = out / files[tier][ch]
            reg_ext.encode_ktx2(lib / files["png" + tier[4:]][ch], dst, km)
            written.append((files[tier][ch], dst))
    ph, pv = files["ktx2_phone"], files["ktx2_preview"]
    ph_nm = reg_ext.box_downscale_linear(nm2k, ph["normal_resolution"]) * 2.0 - 1.0
    ph_nm = np.clip(ph_nm / np.maximum(np.linalg.norm(ph_nm, axis=-1, keepdims=True), 1e-6) * 0.5 + 0.5, 0.0, 1.0)
    with tempfile.TemporaryDirectory() as tmp:
        for arr, key, km in ((reg_ext.box_downscale_srgb(bc2k, ph["resolution"]), ph["basecolor"], "phone_color"),
                             (ph_nm, ph["normal"], "phone_normal"),
                             (reg_ext.box_downscale_srgb(bc2k, pv["resolution"]), pv["basecolor"], "preview_color")):
            png = Path(tmp) / (Path(key).stem + ".png")
            reg_ext.save_png(arr, png, "RGB")
            reg_ext.encode_ktx2(png, out / key, km)
            written.append((key, out / key))
    return written


def tiers_r13_skyline(files: dict, lib: Path, public: Path, out: Path) -> list[tuple[str, Path]]:
    """The skyline: desktop 2K and 1K as tools/materials/build_wp21d_surroundings_pbr.py's save_variant_maps encodes a
    basecolor, phone and preview as tools/materials/build_r13_skyline_rows.py does. Only the basecolor changes."""
    written = []
    for tier, tag in (("ktx2_2k", "2k"), ("ktx2_1k", "1k")):
        dst = out / files[tier]["basecolor"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        surroundings_encode(lib / files["png" + tier[4:]]["basecolor"], dst, "basecolor", tag)
        written.append((files[tier]["basecolor"], dst))
    p1k = lib / files["png_1k"]["basecolor"]
    ph, pv = out / files["ktx2_phone"]["basecolor"], out / files["ktx2_preview"]["basecolor"]
    ph.parent.mkdir(parents=True, exist_ok=True)
    pv.parent.mkdir(parents=True, exist_ok=True)
    run(["basisu", "-ktx2", "-uastc", "-uastc_level", "2", "-uastc_rdo_l", "1.2", "-ktx2_zstandard_level", "18",
         "-mipmap", "-mip_clamp", "-file", str(p1k), "-output_file", str(ph)])
    res = files["ktx2_preview"]["resolution"]
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp) / "bc128.png"
        Image.open(p1k).resize((res, res), Image.Resampling.LANCZOS).save(t)
        run(["basisu", "-ktx2", "-uastc", "-uastc_level", "2", "-ktx2_zstandard_level", "18", "-file", str(t),
             "-output_file", str(pv)])
    written += [(files["ktx2_phone"]["basecolor"], ph), (files["ktx2_preview"]["basecolor"], pv)]
    return written


RECIPES = {"r10-atlas": tiers_r10_atlas, "r13-skyline": tiers_r13_skyline, "library-only": None}


def files_of(entry: dict) -> dict:
    """The variant's file paths from its card, made relative to the library (PNGs) and to app/public (KTX2)."""
    card = json.loads((ROOT / "assets/materials" / entry["material"] / "material.json").read_text(encoding="utf-8"))
    v = next(x for x in card["variants"] if x["id"] == entry["variant"])
    strip = lambda p: p.removeprefix("assets/materials/").removeprefix("app/public/")  # noqa: E731
    return {tier: {k: (strip(p) if isinstance(p, str) else p) for k, p in m.items()} for tier, m in v["files"].items()}


def save_pair(arr: np.ndarray, p2: Path, p1: Path, mode: str) -> None:
    """The 2K PNG and its 1K, as the builders save them (1K = Lanczos from the saved 2K)."""
    Image.fromarray(arr, mode).save(p2, optimize=True)
    Image.open(p2).resize((1024, 1024), Image.Resampling.LANCZOS).save(p1, optimize=True)


# ---- checking -----------------------------------------------------------------------------------------------------

def decode(ktx2: Path, work: Path) -> np.ndarray:
    d = Path(tempfile.mkdtemp(dir=work))
    run(["basisu", "-unpack", "-file", str(ktx2), "-output_path", str(d), "-no_ktx"])
    png = next(d.glob("*rgba_RGBA32_level_0_*.png"))
    a = np.asarray(Image.open(png).convert("RGBA"), np.float64)
    shutil.rmtree(d)
    return a


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(((a - b) ** 2).mean())
    return float("inf") if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write_sheet(before: dict, after: dict, maps: list[dict], out: Path) -> None:
    """Each region's neighbourhood, before | after, and each map whole."""
    tiles = []
    for entry in maps:
        name = f"{entry['material']}/{entry['variant']}"
        if name not in before:
            continue
        b, a = before[name], after[name]
        tiles.append((f"{name}: the whole map", b, a, (0, 0, SIZE, SIZE)))
        for reg in regions_of(entry, maps):
            ys, xs = np.nonzero(region_mask(reg, (SIZE, SIZE)))
            x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
            m = max(24, int(0.25 * max(x1 - x0, y1 - y0)))
            box = (max(0, x0 - m), max(0, y0 - m), min(SIZE, x1 + m), min(SIZE, y1 + m))
            tiles.append((f"{name}: {reg['what']}", b, a, box))
    W, H, gap = 900, 300, 8
    rows = []
    for label, b, a, (x0, y0, x1, y1) in tiles:
        w, h = x1 - x0, y1 - y0
        s = min((W - gap) / 2 / w, H / h)
        size = (max(1, round(w * s)), max(1, round(h * s)))
        pics = [Image.fromarray(np.ascontiguousarray(im[y0:y1, x0:x1, :3])).resize(size, Image.Resampling.LANCZOS)
                for im in (b, a)]
        rows.append((label, pics))
    sheet = Image.new("RGB", (W, sum(p[0].height + 26 for _, p in rows)), (34, 34, 34))
    d, y = ImageDraw.Draw(sheet), 0
    for label, (pb, pa) in rows:
        d.text((4, y + 7), f"{label}   (before | after)", fill=(240, 228, 140))
        sheet.paste(pb, (0, y + 22))
        sheet.paste(pa, (pb.width + gap, y + 22))
        y += pb.height + 26
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)


# ---- main ---------------------------------------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--library", type=Path, required=True, help="the folder laid out like assets/materials")
    ap.add_argument("--public", type=Path, required=True, help="the app's public folder")
    ap.add_argument("--reproduce", action="store_true", help="write nothing; compare each recipe's output with --public")
    ap.add_argument("--sheet", type=Path, help="write a before|after picture of every region here")
    a = ap.parse_args()
    lib, public = a.library.resolve(), a.public.resolve()
    maps = load_record()
    problems = check_record(maps)
    if problems:
        sys.exit("cleared.json:\n  " + "\n  ".join(problems))

    if a.reproduce:
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            for entry in maps:
                recipe = RECIPES[entry["recipe"]]
                if recipe is None:
                    continue
                for rel, dst in recipe(files_of(entry), lib, public, work / "out"):
                    shipped = public / rel
                    if sha(dst) == sha(shipped):
                        print(f"identical  {rel}")
                    else:
                        print(f"differs    {rel}: {dst.stat().st_size} vs {shipped.stat().st_size} bytes, decoded "
                              f"PSNR {psnr(decode(dst, work), decode(shipped, work)):.1f} dB")
        return

    before, after = {}, {}
    for entry in maps:
        name = f"{entry['material']}/{entry['variant']}"
        files = files_of(entry)
        p2, p1 = lib / files["png_2k"]["basecolor"], lib / files["png_1k"]["basecolor"]
        n2, n1 = lib / files["png_2k"]["normal"], lib / files["png_1k"]["normal"]
        src = Image.open(p2)
        mode = "RGBA" if src.mode == "RGBA" else "RGB"
        bc = np.asarray(src.convert(mode))
        nm = np.asarray(Image.open(n2).convert("RGB"))
        new_bc, new_nm = clear_map(entry, maps, bc, nm)
        changed = int((new_bc != bc).any(axis=-1).sum())
        before[name], after[name] = bc, new_bc
        if changed:
            save_pair(new_bc, p2, p1, mode)
        if not np.array_equal(new_nm, nm):
            save_pair(new_nm, n2, n1, "RGB")
        line = f"{name}: {len(regions_of(entry, maps))} regions, {changed} basecolor px changed"
        recipe = RECIPES[entry["recipe"]]
        if recipe is not None:
            line += "; tiers: " + ", ".join(rel for rel, _ in recipe(files, lib, public, public))
        print(line)
    if a.sheet:
        write_sheet(before, after, maps, a.sheet)
        print(f"sheet: {a.sheet}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Stage Release 2 photorealistic upgrades for the open chalk-runner area (IMG_2036):
  1. chalk-bed-curb/curb: cool-neutral pale grey troweled lime plaster (#9d9992, L* ~63)
     with vertical chalk-dust spill curtains, overhang/base soiling, and plaster micro-relief
     (replaces dark muddy brown #70634f that double-shadowed into dark wooden staves).
  2. chalk-bed-curb/bed: powdery chalk-white top/curb (#dad4c7, L* ~85) with subtle edge chips,
     mineral grit specks, and worn scuff stains.
  3. runner-floor-boards/default: heavily chalk-dusted white floorboards (#dad4c8, L* ~84)
     matching IMG_2036 floor around the open bed, with dark grime-packed plank seams
     and scuffed visitor foot-traffic tracks.
  4. weathered-oak/chalk-whitened: aged mill-worn chalk-whitened carriage timber with grime-packed
     wood checks/crevices (ORM.R 0.48..1.0), powdery chalk streaks, and rubbed grain ridges.
  5. runner-granite-red/rim: crisp pitted granite tread with chalk-packed grinding grooves,
     mineral stains, and chipped bevel wear.
  6. runner-projected/runner-n-2 & runner-n-1: vivid vermilion-red X (#c8463e, a* ~+38..+42)
     calibrated so it reads unmistakably red in the app (never faint pink), plus sharpened pitted
     granite contrast, grinding striations, hub grease/grime, and chalk-crusted outer bevel.

All outputs are written strictly into `local/projection/release2/staged/` until `--promote` runs.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "materials"))
import register_projected_catalog as reg  # noqa: E402

ASSETS = ROOT / "assets" / "materials"
STAGED = ROOT / "local" / "projection" / "release2" / "staged"


def srgb_to_lin(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def lin_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * (x ** (1.0 / 2.4)) - 0.055)


def load_rgb(p: Path, size: int = 1024) -> np.ndarray:
    im = Image.open(p).convert("RGB")
    if im.size != (size, size):
        im = im.resize((size, size), Image.Resampling.LANCZOS)
    return np.asarray(im, dtype=np.float32) / 255.0


def load_gray(p: Path, size: int = 1024) -> np.ndarray:
    im = Image.open(p).convert("L")
    if im.size != (size, size):
        im = im.resize((size, size), Image.Resampling.LANCZOS)
    return np.asarray(im, dtype=np.float32) / 255.0


def tileable_fbm(size: int, octaves: list[tuple[int, float]], seed: int = 42, aniso_x: float = 1.0) -> np.ndarray:
    """Periodic tileable multi-octave noise in [0, 1] using FFT-filtered Gaussian field."""
    rng = np.random.default_rng(seed)
    acc = np.zeros((size, size), dtype=np.float32)
    wsum = 0.0
    fy = np.fft.fftfreq(size)[:, None]
    fx = np.fft.fftfreq(size)[None, :] * aniso_x
    r = np.sqrt(fx * fx + fy * fy)
    for freq, amp in octaves:
        white = rng.standard_normal((size, size)).astype(np.float32)
        F = np.fft.fft2(white)
        sigma = float(freq) / float(size)
        filt = np.exp(-0.5 * ((r - sigma) / max(sigma * 0.65, 1e-4)) ** 2)
        filt[0, 0] = 0.0
        band = np.fft.ifft2(F * filt).real.astype(np.float32)
        std = float(band.std()) + 1e-6
        acc += (band / std) * amp
        wsum += amp
    acc /= max(wsum, 1e-6)
    lo, hi = np.percentile(acc, [2, 98])
    return np.clip((acc - lo) / max(hi - lo, 1e-5), 0.0, 1.0)


def height_to_normal(h: np.ndarray, strength: float = 1.8) -> np.ndarray:
    """Seamless periodic heightfield -> OpenGL tangent-space normal RGB in [0, 1]."""
    gx = 0.5 * (np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1)) * strength
    gy = 0.5 * (np.roll(h, -1, axis=0) - np.roll(h, 1, axis=0)) * strength
    nx = -gx
    ny = gy  # OpenGL +Y up
    nz = np.ones_like(h)
    inv = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz)
    return np.clip(np.stack([nx * inv * 0.5 + 0.5, ny * inv * 0.5 + 0.5, nz * inv * 0.5 + 0.5], axis=-1), 0.0, 1.0)


def blend_normals(n1: np.ndarray, n2: np.ndarray, w: float | np.ndarray) -> np.ndarray:
    a = n1 * 2.0 - 1.0
    b = n2 * 2.0 - 1.0
    ww = w[..., None] if isinstance(w, np.ndarray) else w
    c = (1.0 - ww) * a + ww * b
    c /= np.maximum(np.linalg.norm(c, axis=-1, keepdims=True), 1e-6)
    return np.clip(c * 0.5 + 0.5, 0.0, 1.0)


def write_staged_variant(
    mat_id: str,
    var_id: str,
    has_prefix: bool,
    bc: np.ndarray,
    nrm: np.ndarray,
    rgh: np.ndarray,
    ao: np.ndarray,
    ph_c: int,
    ph_n: int,
    extra_bc_quality: bool = False,
) -> tuple[str, int, dict[str, Any]]:
    """Save 1k+2k PNGs & KTX2s + phone + preview tiers into STAGED for one material variant."""
    pref = f"{var_id}_" if has_prefix else ""
    out_mat = STAGED / "assets" / "materials" / mat_id
    out_desk = STAGED / "app" / "public" / "textures" / mat_id
    out_phone = STAGED / "app" / "public" / "textures-phone" / mat_id
    out_prev = STAGED / "app" / "public" / "textures-preview" / mat_id
    for d in (out_mat, out_desk, out_phone, out_prev):
        d.mkdir(parents=True, exist_ok=True)

    bc = np.clip(bc, 0.0, 1.0)
    nrm = np.clip(nrm, 0.0, 1.0)
    rgh = np.clip(rgh, 0.0, 1.0)
    ao = np.clip(ao, 0.0, 1.0)
    orm = np.stack([ao, rgh, np.zeros_like(ao)], axis=-1)
    med_hex = reg.to_hex(np.median(bc.reshape(-1, 3), axis=0))

    imgs_1k = {
        "basecolor": Image.fromarray(np.clip(bc * 255.0 + 0.5, 0, 255).astype(np.uint8), "RGB"),
        "normal": Image.fromarray(np.clip(nrm * 255.0 + 0.5, 0, 255).astype(np.uint8), "RGB"),
        "roughness": Image.fromarray(np.clip(rgh * 255.0 + 0.5, 0, 255).astype(np.uint8), "L"),
        "ao": Image.fromarray(np.clip(ao * 255.0 + 0.5, 0, 255).astype(np.uint8), "L"),
        "orm": Image.fromarray(np.clip(orm * 255.0 + 0.5, 0, 255).astype(np.uint8), "RGB"),
    }

    for ch, im1 in imgs_1k.items():
        p1 = out_mat / f"{pref}{ch}_1k.png"
        p2 = out_mat / f"{pref}{ch}_2k.png"
        im1.save(p1, optimize=True)
        im1.resize((2048, 2048), Image.Resampling.LANCZOS).save(p2, optimize=True)

        k1 = out_desk / f"{pref}{ch}_1k.ktx2"
        k2 = out_desk / f"{pref}{ch}_2k.ktx2"
        km1 = "desktop_normal" if ch == "normal" else ("desktop_color" if ch == "basecolor" else "desktop_linear")
        km2 = "desktop_normal" if ch == "normal" else ("phone_color" if ch == "basecolor" else "phone_orm")
        reg.encode_ktx2(p1, k1, km1)
        reg.encode_ktx2(p2, k2, km2)

    phone_bytes = 0
    tmp = out_phone / "_tmp"
    tmp.mkdir(exist_ok=True)
    try:
        ph_bc = bc if ph_c == 1024 else reg.box_downscale_srgb(bc, ph_c)
        t_bc = tmp / f"{var_id}_bc.png"
        Image.fromarray(np.clip(ph_bc * 255.0 + 0.5, 0, 255).astype(np.uint8), "RGB").save(t_bc)
        # Keep phone tier on ETC1S phone_color to protect the 12 MB phone first-view budget!
        phone_bytes += reg.encode_ktx2(t_bc, out_phone / f"{pref}basecolor.ktx2", "phone_color")

        ph_orm = reg.box_downscale_linear(orm, 512)
        t_orm = tmp / f"{var_id}_orm.png"
        Image.fromarray(np.clip(ph_orm * 255.0 + 0.5, 0, 255).astype(np.uint8), "RGB").save(t_orm)
        phone_bytes += reg.encode_ktx2(t_orm, out_phone / f"{pref}orm.ktx2", "phone_orm")

        ph_nrm = nrm if ph_n == 1024 else reg.box_downscale_linear(nrm, ph_n)
        if ph_n != 1024:
            vn = ph_nrm * 2.0 - 1.0
            vn /= np.maximum(np.linalg.norm(vn, axis=-1, keepdims=True), 1e-6)
            ph_nrm = np.clip(vn * 0.5 + 0.5, 0.0, 1.0)
        t_nrm = tmp / f"{var_id}_nrm.png"
        Image.fromarray(np.clip(ph_nrm * 255.0 + 0.5, 0, 255).astype(np.uint8), "RGB").save(t_nrm)
        phone_bytes += reg.encode_ktx2(t_nrm, out_phone / f"{pref}normal.ktx2", "phone_normal")

        pv_bc = reg.box_downscale_srgb(bc, 128)
        pv_orm = reg.box_downscale_linear(orm, 128)
        tp_bc = tmp / f"{var_id}_pv_bc.png"
        tp_orm = tmp / f"{var_id}_pv_orm.png"
        Image.fromarray(np.clip(pv_bc * 255.0 + 0.5, 0, 255).astype(np.uint8), "RGB").save(tp_bc)
        Image.fromarray(np.clip(pv_orm * 255.0 + 0.5, 0, 255).astype(np.uint8), "RGB").save(tp_orm)
        reg.encode_ktx2(tp_bc, out_prev / f"{pref}basecolor.ktx2", "preview_color")
        reg.encode_ktx2(tp_orm, out_prev / f"{pref}orm.ktx2", "preview_orm")
    finally:
        for f in tmp.glob("*"):
            f.unlink()
        if tmp.exists():
            tmp.rmdir()

    return med_hex, phone_bytes, {"resolution": ph_c, "normal_resolution": ph_n, "orm_resolution": 512}


def build_chalk_bed_curb() -> dict[str, Any]:
    """Rebuild chalk-bed-curb/curb (grey plaster drum with chalk dust) & enhance chalk-bed-curb/bed."""
    size = 1024
    # 1. CURB (plaster drum under bed-n): cool-neutral pale grey lime plaster (#9d9992, L* ~63)
    #    ZERO wood-grain seams; organic troweled plaster + powdery vertical chalk-dust curtains + subtle scuffs/soiling!
    trowel_broad = tileable_fbm(size, [(3, 0.55), (7, 0.30), (16, 0.15)], seed=101)
    trowel_fine = tileable_fbm(size, [(28, 0.5), (64, 0.35), (128, 0.15)], seed=102)
    # aniso_x < 1 in frequency domain -> soft VERTICAL chalk-dust curtains spilling down from curb lip!
    chalk_streaks = tileable_fbm(size, [(4, 0.45), (10, 0.35), (22, 0.20)], seed=103, aniso_x=0.32)
    grime_blotch = tileable_fbm(size, [(5, 0.6), (14, 0.4)], seed=104)

    # Neutral cool-grey plaster base (~#9c9993) + powdery vertical chalk streaks (#cdc9c0) + subtle scuffs (#7f7b75)
    plaster_base = np.array([0.625, 0.614, 0.592], dtype=np.float32)
    chalk_col = np.array([0.835, 0.822, 0.795], dtype=np.float32)
    grime_col = np.array([0.480, 0.466, 0.442], dtype=np.float32)

    col = plaster_base[None, None, :] * (0.93 + 0.13 * trowel_broad[..., None])
    col *= (0.97 + 0.06 * trowel_fine[..., None])

    dust_w = np.clip((chalk_streaks - 0.56) / 0.40, 0.0, 1.0) ** 1.4 * 0.34
    col = (1.0 - dust_w[..., None]) * col + dust_w[..., None] * chalk_col[None, None, :]

    soot_w = np.clip((grime_blotch - 0.64) / 0.36, 0.0, 1.0) ** 1.6 * 0.24
    col = (1.0 - soot_w[..., None]) * col + soot_w[..., None] * grime_col[None, None, :]

    curb_bc = np.clip(col, 0.0, 1.0)
    curb_h = 0.55 * trowel_broad + 0.45 * trowel_fine - 0.15 * soot_w
    curb_nrm = height_to_normal(curb_h, strength=1.5)
    curb_rgh = np.clip(0.87 + 0.08 * dust_w + 0.05 * (1.0 - trowel_fine) - 0.04 * soot_w, 0.84, 0.96)
    curb_ao = np.clip(0.86 + 0.14 * trowel_fine - 0.22 * soot_w, 0.58, 1.0)

    hex_c, kb_c, res_c = write_staged_variant(
        "chalk-bed-curb", "curb", True, curb_bc, curb_nrm, curb_rgh, curb_ao,
        ph_c=1024, ph_n=512, extra_bc_quality=True,
    )

    # 2. BED (chalk bed & curb rim): powdery bright chalk-white (#dad4c7) + chipped/scuffed grit & stains!
    bdir = ASSETS / "chalk-bed-curb"
    bed_bc0 = load_rgb(bdir / "bed_basecolor_1k.png", size)
    bed_n0 = load_rgb(bdir / "bed_normal_1k.png", size)
    bed_r0 = load_gray(bdir / "bed_roughness_1k.png", size)
    bed_ao0 = load_gray(bdir / "bed_ao_1k.png", size)

    grit = tileable_fbm(size, [(24, 0.45), (56, 0.35), (120, 0.20)], seed=111)
    chips = tileable_fbm(size, [(10, 0.5), (28, 0.5)], seed=112)
    stains = tileable_fbm(size, [(4, 0.6), (11, 0.4)], seed=113)

    # Lift cream tint slightly cooler/brighter powdery chalk, add scuff stains & fine dark mineral chips
    bed_lin = srgb_to_lin(bed_bc0) * np.array([1.06, 1.08, 1.15], dtype=np.float32)[None, None, :]
    bed_srgb = lin_to_srgb(np.clip(bed_lin, 0.0, 1.0))
    stain_w = np.clip((stains - 0.58) / 0.42, 0.0, 1.0) ** 1.5 * 0.26
    chip_w = np.clip((chips - 0.72) / 0.28, 0.0, 1.0) ** 1.8 * 0.35
    bed_bc = (
        bed_srgb * (1.0 - stain_w[..., None] * 0.18 - chip_w[..., None] * 0.25)
        + np.array([0.52, 0.49, 0.44], dtype=np.float32)[None, None, :] * (chip_w[..., None] * 0.25)
        + (grit[..., None] - 0.5) * 0.06
    )
    bed_bc = np.clip(bed_bc, 0.0, 1.0)
    bed_nrm = blend_normals(bed_n0, height_to_normal(0.6 * grit - 0.4 * chip_w, strength=2.2), 0.45)
    bed_rgh = np.clip(np.maximum(bed_r0, 0.89) + 0.06 * grit - 0.05 * stain_w, 0.86, 0.98)
    bed_ao = np.clip(bed_ao0 * (1.0 - 0.28 * chip_w - 0.14 * stain_w), 0.52, 1.0)

    hex_b, kb_b, res_b = write_staged_variant(
        "chalk-bed-curb", "bed", True, bed_bc, bed_nrm, bed_rgh, bed_ao,
        ph_c=1024, ph_n=512, extra_bc_quality=True,
    )
    print(f"  [R2 chalk-bed-curb/curb] med={hex_c} | phone={kb_c/1024:5.1f} KB (grey plaster + chalk dust)")
    print(f"  [R2 chalk-bed-curb/bed ] med={hex_b} | phone={kb_b/1024:5.1f} KB (powdery chalk + chips/stains)")
    return {"curb": (hex_c, res_c), "bed": (hex_b, res_b)}


def build_runner_floor_boards() -> dict[str, Any]:
    """Heavily chalk-dusted white floorboards around the open bed + deep grime-packed plank seams."""
    size = 1024
    bdir = ASSETS / "runner-floor-boards"
    bc0 = load_rgb(bdir / "basecolor_1k.png", size)
    n0 = load_rgb(bdir / "normal_1k.png", size)
    r0 = load_gray(bdir / "roughness_1k.png", size)
    ao0 = load_gray(bdir / "ao_1k.png", size)

    # Detect existing dark plank seams/cracks from basecolor luminance & AO
    lum0 = 0.2126 * bc0[..., 0] + 0.7152 * bc0[..., 1] + 0.0722 * bc0[..., 2]
    seam = np.clip((0.58 - lum0) / 0.28, 0.0, 1.0) ** 1.3
    seam = np.maximum(seam, np.clip((0.80 - ao0) / 0.35, 0.0, 1.0))

    # Foot-traffic scuff tracks (broad patchy chalk-dust coverage like f57 floor!)
    chalk_field = tileable_fbm(size, [(3, 0.5), (8, 0.35), (20, 0.15)], seed=201)
    fine_powder = tileable_fbm(size, [(32, 0.5), (80, 0.5)], seed=202)
    scuff_wear = tileable_fbm(size, [(5, 0.55), (14, 0.45)], seed=203, aniso_x=0.5)

    # Heavy chalk-white powder over boards (#ded8cc), thinning along scuffed wood patches & dark in seams!
    chalk_col = np.array([0.875, 0.855, 0.815], dtype=np.float32)
    seam_grime = np.array([0.28, 0.25, 0.21], dtype=np.float32)

    dust_cov = np.clip(0.46 + 0.38 * chalk_field - 0.26 * np.clip((scuff_wear - 0.52) * 2.2, 0.0, 1.0), 0.18, 0.82)
    dust_cov *= (1.0 - 0.85 * seam)

    # Base wood slightly cooler/greyer weathered oak under the chalk
    wood_lin = srgb_to_lin(bc0) * np.array([0.96, 0.97, 1.02], dtype=np.float32)[None, None, :]
    wood_srgb = lin_to_srgb(np.clip(wood_lin, 0.0, 1.0))

    bc = (1.0 - dust_cov[..., None]) * wood_srgb + dust_cov[..., None] * chalk_col[None, None, :]
    bc = (1.0 - 0.65 * seam[..., None]) * bc + (0.65 * seam[..., None]) * seam_grime[None, None, :]
    bc = np.clip(bc + (fine_powder[..., None] - 0.5) * 0.045, 0.0, 1.0)

    nrm = blend_normals(n0, height_to_normal(0.5 * fine_powder - 0.9 * seam, strength=2.6), 0.40)
    rgh = np.clip(np.maximum(r0, 0.82) + 0.12 * dust_cov - 0.08 * (1.0 - dust_cov) * scuff_wear, 0.78, 0.97)
    ao = np.clip(ao0 * (1.0 - 0.55 * seam) * (0.90 + 0.10 * fine_powder), 0.36, 1.0)

    hex_f, kb_f, res_f = write_staged_variant(
        "runner-floor-boards", "default", False, bc, nrm, rgh, ao, ph_c=1024, ph_n=512,
    )
    print(f"  [R2 runner-floor-boards] med={hex_f} | phone={kb_f/1024:5.1f} KB (heavy chalk-dusted floor + seam grime)")
    return {"default": (hex_f, res_f)}


def build_weathered_oak_chalk_whitened() -> dict[str, Any]:
    """Aged chalk-whitened oak carriage timber with grime-packed grain checks & rubbed ridges."""
    size = 1024
    bdir = ASSETS / "weathered-oak"
    bc0 = load_rgb(bdir / "chalk-whitened_basecolor_1k.png", size)
    n0 = load_rgb(bdir / "chalk-whitened_normal_1k.png", size)
    r0 = load_gray(bdir / "chalk-whitened_roughness_1k.png", size)
    ao0 = load_gray(bdir / "chalk-whitened_ao_1k.png", size)

    # Extract fine wood grain fissures & dark checks from existing texture luminance
    lum0 = 0.2126 * bc0[..., 0] + 0.7152 * bc0[..., 1] + 0.0722 * bc0[..., 2]
    blur_l = cv2.GaussianBlur(lum0, (0, 0), 14.0)
    grain_trough = np.clip((blur_l - lum0) * 6.5, 0.0, 1.0)
    grain_ridge = np.clip((lum0 - blur_l) * 5.0, 0.0, 1.0)

    chalk_streak = tileable_fbm(size, [(4, 0.5), (12, 0.35), (28, 0.15)], seed=301, aniso_x=0.35)
    grime_patch = tileable_fbm(size, [(6, 0.6), (18, 0.4)], seed=302)

    chalk_col = np.array([0.855, 0.832, 0.788], dtype=np.float32)
    rub_oak = np.array([0.55, 0.48, 0.39], dtype=np.float32)
    check_grime = np.array([0.30, 0.26, 0.21], dtype=np.float32)

    # Deepen grain checks with authentic dirt/grime, add powdery chalk streaks, reveal subtle rubbed oak on ridges
    bc = bc0.copy()
    chalk_w = np.clip((chalk_streak - 0.42) / 0.55, 0.0, 1.0) * 0.34
    rub_w = np.clip(grain_ridge * (0.4 + 0.6 * grime_patch), 0.0, 1.0) * 0.24
    check_w = np.clip(grain_trough * (0.55 + 0.45 * grime_patch), 0.0, 1.0) * 0.55

    bc = (1.0 - chalk_w[..., None]) * bc + chalk_w[..., None] * chalk_col[None, None, :]
    bc = (1.0 - rub_w[..., None]) * bc + rub_w[..., None] * rub_oak[None, None, :]
    bc = (1.0 - check_w[..., None]) * bc + check_w[..., None] * check_grime[None, None, :]
    bc = np.clip(bc, 0.0, 1.0)

    nrm = blend_normals(n0, height_to_normal(0.5 * grain_ridge - 0.8 * check_w, strength=2.4), 0.35)
    rgh = np.clip(r0 + 0.08 * chalk_w - 0.10 * rub_w + 0.05 * check_w, 0.74, 0.96)
    ao = np.clip(ao0 * (1.0 - 0.48 * check_w) * (0.92 + 0.08 * chalk_streak), 0.46, 1.0)

    hex_w, kb_w, res_w = write_staged_variant(
        "weathered-oak", "chalk-whitened", True, bc, nrm, rgh, ao, ph_c=512, ph_n=512,
    )
    print(f"  [R2 weathered-oak/chalk-whitened] med={hex_w} | phone={kb_w/1024:5.1f} KB (aged checks + chalk streaks)")
    return {"chalk-whitened": (hex_w, res_w)}


def build_runner_granite_rim() -> dict[str, Any]:
    """Crisp pitted granite runner tread with chalk-packed grinding grooves & bevel chips."""
    size = 1024
    bdir = ASSETS / "runner-granite-red"
    bc0 = load_rgb(bdir / "rim_basecolor_1k.png", size)
    n0 = load_rgb(bdir / "rim_normal_1k.png", size)
    r0 = load_gray(bdir / "rim_roughness_1k.png", size)
    ao0 = load_gray(bdir / "rim_ao_1k.png", size)

    pits = tileable_fbm(size, [(22, 0.4), (54, 0.35), (120, 0.25)], seed=401)
    grooves = tileable_fbm(size, [(8, 0.45), (24, 0.55)], seed=402, aniso_x=0.25)
    stains = tileable_fbm(size, [(5, 0.6), (13, 0.4)], seed=403)

    # Boost micro-contrast of granite pitting, pack bright chalk in grooves, add subtle ochre/mineral stains
    blur = cv2.GaussianBlur(bc0, (0, 0), 8.0)
    bc = np.clip(bc0 + (bc0 - blur) * 0.65, 0.0, 1.0)
    chalk_g = np.clip((grooves - 0.56) / 0.40, 0.0, 1.0) * 0.30
    pit_dark = np.clip((0.36 - pits) / 0.32, 0.0, 1.0) * 0.38
    stain_w = np.clip((stains - 0.62) / 0.38, 0.0, 1.0) * 0.20

    bc = (1.0 - chalk_g[..., None]) * bc + chalk_g[..., None] * np.array([0.84, 0.81, 0.76], np.float32)
    bc *= (1.0 - 0.42 * pit_dark[..., None])
    bc = (1.0 - stain_w[..., None]) * bc + stain_w[..., None] * np.array([0.56, 0.50, 0.42], np.float32)
    bc = np.clip(bc, 0.0, 1.0)

    nrm = blend_normals(n0, height_to_normal(0.6 * pits + 0.4 * grooves, strength=3.0), 0.45)
    rgh = np.clip(np.maximum(r0, 0.82) + 0.08 * chalk_g + 0.06 * pit_dark, 0.80, 0.96)
    ao = np.clip(ao0 * (1.0 - 0.42 * pit_dark) * (1.0 - 0.14 * stain_w), 0.48, 1.0)

    hex_r, kb_r, res_r = write_staged_variant(
        "runner-granite-red", "rim", True, bc, nrm, rgh, ao, ph_c=1024, ph_n=512,
    )
    print(f"  [R2 runner-granite-red/rim] med={hex_r} | phone={kb_r/1024:5.1f} KB (pitted granite + chalk grooves)")
    return {"rim": (hex_r, res_r)}


def build_runner_projected_stones() -> dict[str, Any]:
    """Boost Red X saturation/contrast + stone pitting, hub grime, and bevel chalk crust on runner-n-1 & runner-n-2."""
    size = 1024
    bdir = ASSETS / "runner-projected"
    out_meta: dict[str, Any] = {}

    for var_id, seed in (("runner-n-2", 501), ("runner-n-1", 502)):
        bc0 = load_rgb(bdir / f"{var_id}_basecolor_1k.png", size)
        n0 = load_rgb(bdir / f"{var_id}_normal_1k.png", size)
        r0 = load_gray(bdir / f"{var_id}_roughness_1k.png", size)
        ao0 = load_gray(bdir / f"{var_id}_ao_1k.png", size)

        # 1. Isolate Red X paint strokes cleanly in projected face (R significantly above G & B)
        r_ch, g_ch, b_ch = bc0[..., 0], bc0[..., 1], bc0[..., 2]
        red_excess = np.minimum(r_ch - g_ch, r_ch - b_ch)
        red_mask = np.clip((red_excess - 0.09) / 0.14, 0.0, 1.0)
        red_mask = cv2.GaussianBlur(red_mask, (0, 0), 1.2)

        # 2. Pitted granite micro-contrast + neutral-bright chalky stone lift (closing engine's -25 L* / +6 b* gap!)
        pits = tileable_fbm(size, [(36, 0.40), (84, 0.35), (168, 0.25)], seed=seed)
        stain = tileable_fbm(size, [(5, 0.55), (14, 0.45)], seed=seed + 10)
        blur = cv2.GaussianBlur(bc0, (0, 0), 10.0)
        bc = np.clip(bc0 + (bc0 - blur) * 0.42, 0.0, 1.0)

        # Lift stone lightness & cool yellow cast on non-red stone face (bright chalk-coated granite)
        stone_lin = srgb_to_lin(bc) * np.array([1.14, 1.18, 1.32], dtype=np.float32)[None, None, :]
        stone_lifted = lin_to_srgb(np.clip(stone_lin, 0.0, 0.96))
        bc = (1.0 - red_mask[..., None]) * stone_lifted + red_mask[..., None] * bc

        # Subtle stone mineral pitting & patina (fine powdery texture, never blotchy!)
        pit_dark = np.clip((0.32 - pits) / 0.30, 0.0, 1.0) * (1.0 - 0.85 * red_mask)
        stain_w = np.clip((stain - 0.65) / 0.35, 0.0, 1.0) * (1.0 - 0.90 * red_mask)
        bc *= (1.0 - 0.13 * pit_dark[..., None])
        bc = (1.0 - 0.12 * stain_w[..., None]) * bc + (0.12 * stain_w[..., None]) * np.array([0.62, 0.58, 0.52], np.float32)

        # 3. Boost Red X to vivid painted vermilion-red (#d64c42, Lab ~(53,+46,+30)) with subtle chalk scuffing
        if var_id == "runner-n-2" and float(red_mask.max()) > 0.2:
            vivid_red = np.array([0.84, 0.28, 0.23], dtype=np.float32)
            scuff = 0.86 + 0.14 * pits[..., None]
            paint_col = vivid_red[None, None, :] * scuff + np.array([0.12, 0.06, 0.05], np.float32) * (1.0 - scuff)
            w_red = np.clip(red_mask * 0.90, 0.0, 0.92)[..., None]
            bc = (1.0 - w_red) * bc + w_red * paint_col

        # 4. Subtle hub-center grime & outer-bevel chalk crust in circular disc UV space (0.5, 0.5 center)
        yy, xx = np.mgrid[:size, :size].astype(np.float32) / float(size)
        rad = np.sqrt((xx - 0.5) ** 2 + (yy - 0.5) ** 2)
        hub_grime = np.clip((0.14 - rad) / 0.10, 0.0, 1.0) * 0.45
        bevel_chalk = np.clip((rad - 0.43) / 0.07, 0.0, 1.0) * (0.5 + 0.5 * stain) * 0.25 * (1.0 - red_mask)
        bc *= (1.0 - 0.45 * hub_grime[..., None])
        bc = (1.0 - bevel_chalk[..., None]) * bc + bevel_chalk[..., None] * np.array([0.86, 0.83, 0.78], np.float32)
        bc = np.clip(bc, 0.0, 1.0)

        nrm = blend_normals(n0, height_to_normal(pits, strength=2.6), 0.42)
        rgh = np.clip(np.maximum(r0, 0.80) + 0.07 * pit_dark - 0.06 * red_mask + 0.06 * bevel_chalk, 0.74, 0.96)
        ao = np.clip(ao0 * (1.0 - 0.36 * pit_dark) * (1.0 - 0.45 * hub_grime), 0.44, 1.0)

        hex_s, kb_s, res_s = write_staged_variant(
            "runner-projected", var_id, True, bc, nrm, rgh, ao,
            ph_c=1024, ph_n=512, extra_bc_quality=(var_id == "runner-n-2"),
        )
        # Check achieved Red X Lab on runner-n-2
        red_note = ""
        if var_id == "runner-n-2":
            rm = red_mask > 0.45
            if np.any(rm):
                u8 = np.clip(bc[rm] * 255.0 + 0.5, 0, 255).astype(np.uint8)
                med_r = np.median(u8, axis=0)
                lab = cv2.cvtColor(u8.reshape(1, -1, 3), cv2.COLOR_RGB2LAB).reshape(-1, 3)
                L = float(np.median(lab[:, 0])) * 100.0 / 255.0
                a = float(np.median(lab[:, 1])) - 128.0
                b = float(np.median(lab[:, 2])) - 128.0
                red_note = f" | RedX=#{int(med_r[0]):02x}{int(med_r[1]):02x}{int(med_r[2]):02x} Lab=({L:.1f},{a:+.1f},{b:+.1f})"
        print(f"  [R2 runner-projected/{var_id}] med={hex_s} | phone={kb_s/1024:5.1f} KB{red_note}")
        out_meta[var_id] = (hex_s, res_s)

    return out_meta


def stage_all_runners_pbr() -> dict[str, Any]:
    print("\n=== Staging Release 2 Open-Runners Photoreal PBR Upgrades ===")
    updates = {
        "chalk-bed-curb": build_chalk_bed_curb(),
        "runner-floor-boards": build_runner_floor_boards(),
        "weathered-oak": build_weathered_oak_chalk_whitened(),
        "runner-granite-red": build_runner_granite_rim(),
        "runner-projected": build_runner_projected_stones(),
    }
    # Write patched material.json copies into STAGED so --promote updates catalog.json cleanly!
    for mid, vmap in updates.items():
        mdoc = json.loads((ASSETS / mid / "material.json").read_text())
        for v in mdoc["variants"]:
            if v["id"] in vmap:
                new_hex, new_res = vmap[v["id"]]
                v["achieved_median_srgb_hex"] = new_hex
                if "ktx2_phone" in v.get("files", {}):
                    v["files"]["ktx2_phone"]["resolution"] = new_res["resolution"]
                    v["files"]["ktx2_phone"]["normal_resolution"] = new_res["normal_resolution"]
                    v["files"]["ktx2_phone"]["orm_resolution"] = new_res["orm_resolution"]
        out_m = STAGED / "assets" / "materials" / mid / "material.json"
        out_m.parent.mkdir(parents=True, exist_ok=True)
        out_m.write_text(json.dumps(mdoc, indent=2) + "\n")
    (STAGED / "release2_runners_pbr_manifest.json").write_text(json.dumps(updates, indent=2) + "\n")
    return updates


if __name__ == "__main__":
    stage_all_runners_pbr()

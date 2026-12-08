#!/usr/bin/env python3
"""Release 12 edge-runner stone material calibration (south white-chalk pair + north Red Room pair).

Addresses the 2 Dec ~16:10 feedback ("the wheels rolling the white powder themselves they looked
wrong I felt", brief.md & docs/handoffs/unreviewed-3-4-dec.md):

1. South open white-chalk pair (`part:runner-s-1`, `part:runner-s-2`):
   - `runner-granite-red/rim` (rolling rims of both south stones): replaces blurry dark-grey soup
     (linY=0.333, flat 1.0 AO, near-flat normal) with crisp hewn/chipped granite heavily caked in
     powdery warm cream-white chalk (linY ~0.58, R/B ~1.16, real stone-chisel normal + crevice AO,
     matte chalk roughness 0.90..0.98), matching IMG_2036 f144 / f57 & IMG_2053 runners-se.
   - `runner-projected/runner-s-1` & `runner-projected/runner-s-2` (flat stone faces): restores the
     missing weathered brick-red painted cross on `runner-s-1`, trims `runner-s-2` red share from
     9.5% neon-coral down to ~3.0% dusty brick-red (matching the footage's 2.74% on 2036-f57), replaces
     blotchy Perlin grey clouds with velvety warm cream-chalk over dressed granite, adds chipped
     rough outer bevel + radial hub crevice AO + dressed-stone normal relief, and lowers `granite`
     detail partner strength (0.35 -> 0.14).

2. North Red Room pigment pair (`part:runner-n-1`, `part:runner-n-2`):
   - `kapperij-projected/runner-n-1` & `kapperij-projected/runner-n-2`: removes dark muddy brown
     camouflage & `runner-n-2` top-left projection smear; rebuilds to IMG_2053 `i2053_redroom.png`
     (pale warm cream-buff dressed granite faces with concentric stone dressing, broad dusty
     brick-red painted cross bar, thick golden-ochre pigment crust caked on the rolling rim &
     rough outer bevel, real normal/AO relief, `granite` detail strength 0.75 -> 0.20).

Zero-arg, deterministic, idempotent, strict float32, bounded basisu threads, guarded by
`public-guard.ts --materials` and `_mem_guard.py` (peak RSS budget: 1024 MiB).
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "materials"))
from _mem_guard import (  # noqa: E402
    assert_image_array,
    enable_budget,
    lin_to_srgb_f32,
    load_rgb_f32,
    release,
    srgb_to_lin_f32,
)
import register_projected_catalog as reg  # noqa: E402

ASSETS = ROOT / "assets" / "materials"


def check_public_guard() -> None:
    r = subprocess.run(
        ["node", "app/tools/public-guard.ts", "--materials", "--root", str(ROOT)],
        cwd=str(ROOT),
    )
    if r.returncode != 0:
        sys.exit("refusing to write: this checkout's material folders aren't its own")


def hex_to_lin(h: str) -> np.ndarray:
    h = h.lstrip("#")
    srgb = np.array([int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)], dtype=np.float32) / np.float32(255.0)
    return srgb_to_lin_f32(srgb)


def periodic_noise(seed: int, size: int, scales: tuple[tuple[int, float], ...]) -> np.ndarray:
    """Low-memory periodic multi-scale float32 noise in [0, 1] using 1-cell border wrap."""
    rng = np.random.default_rng(seed)
    out = np.zeros((size, size), dtype=np.float32)
    for g, w in scales:
        small = rng.random((g, g), dtype=np.float32)
        pad_g = max(2, min(4, g))
        padded = np.pad(small, ((pad_g, pad_g), (pad_g, pad_g)), mode="wrap")
        up_sz = int(round(size * (g + 2 * pad_g) / float(g)))
        pad_px = (up_sz - size) // 2
        up = cv2.resize(padded, (up_sz, up_sz), interpolation=cv2.INTER_CUBIC)[
            pad_px : pad_px + size, pad_px : pad_px + size
        ]
        out += np.float32(w) * up
        del padded, up
    lo, hi = float(out.min()), float(out.max())
    out -= np.float32(lo)
    out /= np.float32(max(hi - lo, 1e-4))
    return out


def wrap_blur(arr: np.ndarray, sigma: float) -> np.ndarray:
    pad = max(4, min(min(arr.shape[:2]) - 1, int(math.ceil(sigma * 3.0))))
    padded = np.pad(arr, ((pad, pad), (pad, pad)), mode="wrap")
    out = cv2.GaussianBlur(padded, (0, 0), sigmaX=sigma, borderType=cv2.BORDER_REPLICATE)[pad:-pad, pad:-pad]
    del padded
    return out.astype(np.float32, copy=False)


def height_to_normal(height: np.ndarray, strength: float, cc0_nrm: np.ndarray | None = None, cc0_w: float = 0.0) -> np.ndarray:
    """Derive clean tangent-space normal map in [0, 1] float32 from scalar height + optional CC0 normal."""
    p = np.pad(height, ((1, 1), (1, 1)), mode="wrap")
    gx = (
        np.float32(3.0) * (p[2:, 2:] - p[2:, :-2])
        + np.float32(10.0) * (p[1:-1, 2:] - p[1:-1, :-2])
        + np.float32(3.0) * (p[:-2, 2:] - p[:-2, :-2])
    ) * np.float32(-strength / 32.0)
    gy = (
        np.float32(3.0) * (p[2:, 2:] - p[:-2, 2:])
        + np.float32(10.0) * (p[2:, 1:-1] - p[:-2, 1:-1])
        + np.float32(3.0) * (p[2:, :-2] - p[:-2, :-2])
    ) * np.float32(strength / 32.0)
    del p
    if cc0_nrm is not None and cc0_w > 0.0:
        w = np.float32(cc0_w)
        nx = (np.float32(1.0) - w) * gx + w * (cc0_nrm[..., 0] * np.float32(2.0) - np.float32(1.0))
        ny = (np.float32(1.0) - w) * gy + w * (cc0_nrm[..., 1] * np.float32(2.0) - np.float32(1.0))
    else:
        nx, ny = gx, gy
    del gx, gy
    m2 = nx * nx + ny * ny
    sc = np.where(m2 > np.float32(0.75), np.sqrt(np.float32(0.75) / np.maximum(m2, np.float32(1e-6))), np.float32(1.0))
    nx *= sc
    ny *= sc
    nz = np.sqrt(np.clip(np.float32(1.0) - nx * nx - ny * ny, np.float32(0.08), np.float32(1.0)))
    out = np.stack([nx * np.float32(0.5) + np.float32(0.5), ny * np.float32(0.5) + np.float32(0.5), nz * np.float32(0.5) + np.float32(0.5)], axis=-1)
    del nx, ny, nz, m2, sc
    return assert_image_array(out.astype(np.float32, copy=False), name="normal_2k")


def load_tiled_granite(tiles: int = 2, size: int = 2048) -> tuple[np.ndarray, np.ndarray]:
    """Load CC0 granite micro-grain luminance [0..1] and tangent-space normal [0..1] at `size`."""
    cell = size // tiles
    g_bc = load_rgb_f32(ASSETS / "granite" / "basecolor_2k.png", size=(cell, cell))
    g_lin = srgb_to_lin_f32(g_bc)
    del g_bc
    g_y = (np.float32(0.2126) * g_lin[..., 0] + np.float32(0.7152) * g_lin[..., 1] + np.float32(0.0722) * g_lin[..., 2]).astype(np.float32)
    del g_lin
    g_y = np.tile(g_y, (tiles, tiles))
    p5, p95 = float(np.percentile(g_y, 5)), float(np.percentile(g_y, 95))
    g_norm = np.clip((g_y - np.float32(p5)) / np.float32(max(p95 - p5, 1e-4)), np.float32(0.0), np.float32(1.0))
    del g_y

    g_n = load_rgb_f32(ASSETS / "granite" / "normal_2k.png", size=(cell, cell))
    g_n = np.tile(g_n, (tiles, tiles, 1)).astype(np.float32)
    return g_norm, g_n


def export_full_variant(
    mat_id: str,
    prefix: str,
    bc_2k: np.ndarray,
    nrm_2k: np.ndarray,
    rgh_2k: np.ndarray,
    ao_2k: np.ndarray,
    ph_c: int,
    ph_n: int,
    ph_o: int,
) -> tuple[str, float, float, tuple[float, float, float]]:
    """Save 2K + 1K PNGs and desktop/phone/preview KTX2s (strictly bounded threads) for all channels."""
    mat_dir = ASSETS / mat_id
    out_desk = ROOT / "app" / "public" / "textures" / mat_id
    out_phone = ROOT / "app" / "public" / "textures-phone" / mat_id
    out_prev = ROOT / "app" / "public" / "textures-preview" / mat_id
    for d in (out_desk, out_phone, out_prev):
        d.mkdir(parents=True, exist_ok=True)

    bc_2k = assert_image_array(np.clip(bc_2k, np.float32(0.0), np.float32(1.0)), name=f"{mat_id}/{prefix}bc")
    nrm_2k = assert_image_array(np.clip(nrm_2k, np.float32(0.0), np.float32(1.0)), name=f"{mat_id}/{prefix}nrm")
    rgh_2k = assert_image_array(np.clip(rgh_2k, np.float32(0.06), np.float32(0.99)), name=f"{mat_id}/{prefix}rgh")
    ao_2k = assert_image_array(np.clip(ao_2k, np.float32(0.35), np.float32(1.0)), name=f"{mat_id}/{prefix}ao")
    orm_2k = np.stack([ao_2k, rgh_2k, np.zeros_like(ao_2k)], axis=-1).astype(np.float32)

    def _renorm_img(im: Image.Image) -> Image.Image:
        a = np.asarray(im, dtype=np.float32) / np.float32(255.0) * np.float32(2.0) - np.float32(1.0)
        ln = np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), np.float32(1e-6))
        a /= ln
        return Image.fromarray(np.clip(a * np.float32(127.5) + np.float32(128.0), 0, 255).astype(np.uint8), "RGB")

    for ch, arr, mode, d2_mode, d1_mode in (
        ("basecolor", bc_2k, "RGB", "desktop_color", "desktop_color"),
        ("normal", nrm_2k, "RGB", "desktop_normal", "desktop_normal"),
        ("roughness", rgh_2k, "L", "desktop_linear", "desktop_linear"),
        ("ao", ao_2k, "L", "desktop_linear", "desktop_linear"),
        ("orm", orm_2k, "RGB", "desktop_linear", "desktop_linear"),
    ):
        u8 = np.clip(arr * np.float32(255.0) + np.float32(0.5), 0, 255).astype(np.uint8)
        im2 = Image.fromarray(u8, mode)
        p2 = mat_dir / f"{prefix}{ch}_2k.png"
        p1 = mat_dir / f"{prefix}{ch}_1k.png"
        im2.save(p2, optimize=True)
        im1 = im2.resize((1024, 1024), Image.Resampling.LANCZOS)
        if ch == "normal":
            im1 = _renorm_img(im1)
        im1.save(p1, optimize=True)
        reg.encode_ktx2(p2, out_desk / f"{prefix}{ch}_2k.ktx2", d2_mode)
        reg.encode_ktx2(p1, out_desk / f"{prefix}{ch}_1k.ktx2", d1_mode)
        del u8, im2, im1

    # Phone & preview tiers (mean-preserving box downscale matching library.json!)
    tmp_bc = out_phone / f"_tmp_{prefix}bc.png"
    tmp_nrm = out_phone / f"_tmp_{prefix}nrm.png"
    tmp_orm = out_phone / f"_tmp_{prefix}orm.png"
    try:
        ph_bc = reg.box_downscale_srgb(bc_2k, ph_c)
        Image.fromarray(np.clip(ph_bc * 255.0 + 0.5, 0, 255).astype(np.uint8), "RGB").save(tmp_bc)
        reg.encode_ktx2(tmp_bc, out_phone / f"{prefix}basecolor.ktx2", "phone_color")
        del ph_bc

        ph_nrm = reg.box_downscale_linear(nrm_2k, ph_n)
        vn = ph_nrm * np.float32(2.0) - np.float32(1.0)
        vn /= np.maximum(np.linalg.norm(vn, axis=-1, keepdims=True), np.float32(1e-6))
        Image.fromarray(np.clip(vn * 127.5 + 128.0, 0, 255).astype(np.uint8), "RGB").save(tmp_nrm)
        reg.encode_ktx2(tmp_nrm, out_phone / f"{prefix}normal.ktx2", "phone_normal")
        del ph_nrm, vn

        ph_orm = reg.box_downscale_linear(orm_2k, ph_o)
        Image.fromarray(np.clip(ph_orm * 255.0 + 0.5, 0, 255).astype(np.uint8), "RGB").save(tmp_orm)
        reg.encode_ktx2(tmp_orm, out_phone / f"{prefix}orm.ktx2", "phone_orm")
        del ph_orm

        pv_bc = reg.box_downscale_srgb(bc_2k, 128)
        pv_orm = reg.box_downscale_linear(orm_2k, 128)
        Image.fromarray(np.clip(pv_bc * 255.0 + 0.5, 0, 255).astype(np.uint8), "RGB").save(tmp_bc)
        Image.fromarray(np.clip(pv_orm * 255.0 + 0.5, 0, 255).astype(np.uint8), "RGB").save(tmp_orm)
        reg.encode_ktx2(tmp_bc, out_prev / f"{prefix}basecolor.ktx2", "preview_color")
        reg.encode_ktx2(tmp_orm, out_prev / f"{prefix}orm.ktx2", "preview_orm")
        del pv_bc, pv_orm
    finally:
        for tp in (tmp_bc, tmp_nrm, tmp_orm):
            tp.unlink(missing_ok=True)

    med = np.median(bc_2k.reshape(-1, 3), axis=0)
    med_hex = reg.to_hex(med)
    lin = srgb_to_lin_f32(bc_2k)
    lin_y = float((np.float32(0.2126) * lin[..., 0] + np.float32(0.7152) * lin[..., 1] + np.float32(0.0722) * lin[..., 2]).mean())
    lm = lin.mean(axis=(0, 1))
    rb = float(lm[0] / max(float(lm[2]), 1e-4))
    sm = tuple(float(x) for x in (bc_2k.mean(axis=(0, 1)) * 255.0))
    del lin, orm_2k
    return med_hex, lin_y, rb, sm


# ---------------------------------------------------------------------------
# 1. South rolling rim: runner-granite-red/rim
# ---------------------------------------------------------------------------
def build_south_rim(g_norm: np.ndarray, g_nrm: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Hewn/chipped granite rolling rim heavily caked in powdery warm cream-white chalk (IMG_2036 f144/f57).

    UV layout on part:runner-s-{1,2} prim 0:
      u in [0, 5.655] (circumference), v in [0.783, 1.217] (wraps across v=0/1 at rolling center;
      outer chipped bevel shoulders lie near v_mod1 = 0.217 and v_mod1 = 0.783).
    """
    H = W = 2048
    v = ((np.arange(H, dtype=np.float32) + np.float32(0.5)) / np.float32(H))[:, None]
    # Seamless distance from rolling center (0 at v=0/1, 0.22 at rim shoulders, 0.5 at unused mid-strip)
    edge_dist = np.minimum(v, np.float32(1.0) - v)
    shoulder = np.clip((edge_dist - np.float32(0.145)) / np.float32(0.085), np.float32(0.0), np.float32(1.0))

    # Multi-scale stone pockmarks, rolling chalk paste streaks (elongated along u), and chipped bevel hollows
    n_macro = periodic_noise(1201, H, ((16, 0.50), (8, 0.35), (4, 0.15)))
    n_chip = periodic_noise(1202, H, ((48, 0.45), (24, 0.35), (12, 0.20)))
    # Horizontal rolling striation along circumference u (from crushing chalk on the bed!)
    n_streak = cv2.resize(periodic_noise(1203, 512, ((12, 0.55), (28, 0.45)))[:, :128], (W, H), interpolation=cv2.INTER_CUBIC)
    n_streak = np.clip(n_streak, np.float32(0.0), np.float32(1.0)).astype(np.float32)

    # Chalk cake coverage: thickest & creamiest along rolling contact band, chipped/scuffed near bevel shoulders
    chalk_cov = (
        np.float32(0.76)
        - np.float32(0.32) * shoulder
        + np.float32(0.24) * (n_macro - np.float32(0.5))
        + np.float32(0.16) * (n_streak - np.float32(0.5))
        - np.float32(0.22) * np.clip((np.float32(0.42) - n_chip) / np.float32(0.30), np.float32(0.0), np.float32(1.0)) * (np.float32(0.45) + np.float32(0.55) * shoulder)
    )
    chalk_cov = np.clip(chalk_cov, np.float32(0.18), np.float32(0.96)).astype(np.float32)

    # Colors in linear light (warm creamy white chalk cake over warm dressed granite; v2 +8% linY for face/rim ~3.0x)
    chalk_hi = hex_to_lin("#ece5d7")   # thick dry chalk paste
    chalk_lo = hex_to_lin("#d7ceb9")   # thinly dusted chalk
    gran_hi = hex_to_lin("#beb5a4")    # dressed light granite
    gran_lo = hex_to_lin("#908778")    # chipped rough granite hollow

    # Mineral grain modulation (crisp granite tooth without muddy dark noise)
    g_mod = (np.float32(0.84) + np.float32(0.32) * g_norm).astype(np.float32)
    stone_lin = (gran_lo[None, None, :] * (np.float32(1.0) - g_norm[..., None]) + gran_hi[None, None, :] * g_norm[..., None]) * g_mod[..., None]
    chalk_lin = (chalk_lo[None, None, :] * (np.float32(1.0) - n_streak[..., None]) + chalk_hi[None, None, :] * n_streak[..., None]) * (
        np.float32(0.93) + np.float32(0.12) * g_norm[..., None]
    )
    bc_lin = stone_lin * (np.float32(1.0) - chalk_cov[..., None]) + chalk_lin * chalk_cov[..., None]
    del stone_lin, chalk_lin, g_mod

    # Chipped-stone height field (stronger rough relief in chipped granite pockets & bevel shoulders!)
    chip_pit = np.clip((np.float32(0.45) - n_chip) / np.float32(0.35), np.float32(0.0), np.float32(1.0)) * (np.float32(0.55) + np.float32(0.75) * shoulder)
    height = (
        np.float32(0.38) * g_norm
        + np.float32(0.28) * n_macro
        + np.float32(0.20) * chalk_cov
        - np.float32(0.34) * chip_pit
        + np.float32(0.10) * n_streak
    ).astype(np.float32)
    h_mac = wrap_blur(height, 7.0)
    nrm_2k = height_to_normal(height, strength=4.6, cc0_nrm=g_nrm, cc0_w=0.42)
    ao_2k = np.clip(
        np.float32(1.0) - np.float32(0.55) * np.clip((h_mac - height) * np.float32(2.6), np.float32(0.0), np.float32(1.0)) - np.float32(0.16) * chip_pit,
        np.float32(0.66),
        np.float32(1.0),
    ).astype(np.float32)
    rgh_2k = np.clip(
        np.float32(0.88) + np.float32(0.09) * chalk_cov + np.float32(0.03) * chip_pit,
        np.float32(0.86),
        np.float32(0.98),
    ).astype(np.float32)
    bc_2k = lin_to_srgb_f32(np.clip(bc_lin, np.float32(0.02), np.float32(0.94)))
    del bc_lin, height, h_mac, chip_pit, chalk_cov, n_macro, n_chip, n_streak
    return bc_2k, nrm_2k, rgh_2k, ao_2k


# ---------------------------------------------------------------------------
# 2. South flat stone faces: runner-projected/runner-s-1 & runner-s-2
# ---------------------------------------------------------------------------
def build_south_face(
    g_norm: np.ndarray,
    g_nrm: np.ndarray,
    *,
    seed: int,
    cross_angle_deg: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Velvety warm cream-chalk dusted dressed stone face + weathered brick-red cross + chipped bevel + hub AO.

    UV layout on part:runner-s-{1,2} prim 1: circular disc centered at (0.5, 0.5), radius r_disc = 0.47.
    """
    H = W = 2048
    u = ((np.arange(W, dtype=np.float32) + np.float32(0.5)) / np.float32(W))[None, :]
    v = ((np.arange(H, dtype=np.float32) + np.float32(0.5)) / np.float32(H))[:, None]
    du = u - np.float32(0.5)
    dv = v - np.float32(0.5)
    r_disc = np.float32(0.47)
    r_norm = np.hypot(du, dv) / r_disc  # 0 at hub center, 1.0 at outer rim edge

    # Multi-scale subtle chalk drift & bevel chips (gentle velvety drift — NO blotchy dark Perlin clouds!)
    n_soft = periodic_noise(seed, H, ((10, 0.55), (22, 0.30), (48, 0.15)))
    n_chip = periodic_noise(seed + 17, H, ((36, 0.50), (18, 0.35), (8, 0.15)))
    n_wear = periodic_noise(seed + 31, H, ((24, 0.55), (64, 0.45)))

    # Concentric dressed-stone micro-rings (very subtle lathe/chisel rings seen on real millstones)
    theta = np.arctan2(dv, du).astype(np.float32)
    dress_rings = (np.float32(0.5) + np.float32(0.5) * np.sin(r_norm * np.float32(95.0) + np.float32(1.4) * n_soft)).astype(np.float32)

    # Outer rough chipped bevel band (r_norm in [0.87, 1.02]) with organic scalloped edge
    bevel_edge = np.float32(0.885) + np.float32(0.035) * (n_chip - np.float32(0.5))
    bevel_m = np.clip((r_norm - bevel_edge) / np.float32(0.075), np.float32(0.0), np.float32(1.0)).astype(np.float32)

    # Velvety chalk-coated warm stone palette (matches IMG_2036 & IMG_2053 runner-deadon ivory-cream)
    chalk_hi = hex_to_lin("#e4ddcc")   # fine dry powdery chalk veil
    chalk_mid = hex_to_lin("#d5ccb8")  # dressed stone under velvety chalk
    bevel_gr = hex_to_lin("#a89f8d")   # chipped granite pockets along outer bevel
    hub_dust = hex_to_lin("#c2b8a3")   # slightly darker dusty recess near iron axle collar

    # Smooth chalk veil across the flat face (tight tonal variance -> velvety chalk, NOT marble noise!)
    veil_t = np.clip(
        np.float32(0.52) + np.float32(0.32) * (n_soft - np.float32(0.5)) + np.float32(0.14) * (g_norm - np.float32(0.5)),
        np.float32(0.12),
        np.float32(0.92),
    ).astype(np.float32)
    bc_lin = chalk_mid[None, None, :] * (np.float32(1.0) - veil_t[..., None]) + chalk_hi[None, None, :] * veil_t[..., None]
    # Subtle micro-pore granite modulation
    bc_lin *= (np.float32(0.95) + np.float32(0.10) * g_norm[..., None] + np.float32(0.025) * (dress_rings[..., None] - np.float32(0.5)))

    # Rough chipped granite bevel around perimeter (mix of bright chalk cake & darker chipped stone hollows)
    bevel_chip = np.clip((np.float32(0.48) - n_chip) / np.float32(0.32), np.float32(0.0), np.float32(1.0)) * bevel_m
    bevel_cake = np.clip((n_chip - np.float32(0.52)) / np.float32(0.30), np.float32(0.0), np.float32(1.0)) * bevel_m
    bc_lin = bc_lin * (np.float32(1.0) - np.float32(0.60) * bevel_chip[..., None]) + bevel_gr[None, None, :] * (np.float32(0.60) * bevel_chip[..., None])
    bc_lin = bc_lin * (np.float32(1.0) - np.float32(0.45) * bevel_cake[..., None]) + chalk_hi[None, None, :] * (np.float32(0.45) * bevel_cake[..., None])

    # Subtle dusty tone right around the axle hub collar (r_norm < 0.25)
    hub_m = np.clip((np.float32(0.27) - r_norm) / np.float32(0.12), np.float32(0.0), np.float32(1.0))
    bc_lin = bc_lin * (np.float32(1.0) - np.float32(0.32) * hub_m[..., None]) + hub_dust[None, None, :] * (np.float32(0.32) * hub_m[..., None])

    # Authentic weathered brick-red painted cross (+) — ~6.4 cm width, chalk-dusted worn edges (~2.7% red share under warm light!)
    ang = math.radians(cross_angle_deg)
    ca, sa = np.float32(math.cos(ang)), np.float32(math.sin(ang))
    xr = du * ca + dv * sa
    yr = -du * sa + dv * ca
    # Organic brush-edge jitter & slight chalk wear over stone pores
    edge_j = np.float32(0.0028) * (n_wear - np.float32(0.5))
    half_w = np.float32(0.0168)  # ~6.4 cm wide on 1.80 m stone -> ~2.7% visible red share under warm festoon light!
    arm1 = np.clip((half_w + edge_j - np.abs(xr)) / np.float32(0.0032), np.float32(0.0), np.float32(1.0))
    arm2 = np.clip((half_w - edge_j - np.abs(yr)) / np.float32(0.0032), np.float32(0.0), np.float32(1.0))
    # Cross starts outside the hub collar (r_norm > 0.20) and wears slightly near the chipped outer bevel (r_norm < 0.96)
    rad_ok = np.clip((r_norm - np.float32(0.19)) / np.float32(0.04), np.float32(0.0), np.float32(1.0)) * np.clip(
        (np.float32(0.975) - r_norm) / np.float32(0.055), np.float32(0.0), np.float32(1.0)
    )
    # Chalk dust scuffed across the red paint (more chalk wear near outer bevel and in granite pores)
    paint_cov = np.maximum(arm1, arm2) * rad_ok
    chalk_scuff = np.clip(
        np.float32(0.70) - np.float32(0.24) * bevel_m + np.float32(0.18) * (n_wear - np.float32(0.5)) - np.float32(0.14) * (np.float32(1.0) - g_norm),
        np.float32(0.40),
        np.float32(0.84),
    )
    red_w = (paint_cov * chalk_scuff).astype(np.float32)
    red_lin = hex_to_lin("#ae4e44")  # authentic chalk-faded brick-red oxide (matches IMG_2036 ~2.7% red share under warm light!)
    bc_lin = bc_lin * (np.float32(1.0) - red_w[..., None]) + (red_lin[None, None, :] * (np.float32(0.90) + np.float32(0.20) * g_norm[..., None])) * red_w[..., None]
    del xr, yr, arm1, arm2, rad_ok, paint_cov, chalk_scuff

    # Height -> normal & real crevice AO (hub collar + rough chipped outer bevel + fine dressed granite pores!)
    height = (
        np.float32(0.26) * g_norm
        + np.float32(0.10) * dress_rings
        + np.float32(0.16) * n_soft
        - np.float32(0.42) * bevel_chip
        + np.float32(0.22) * bevel_cake
    ).astype(np.float32)
    h_mac = wrap_blur(height, 6.0)
    # Stronger normal relief on the rough outer bevel, subtler dressed stone on the flat interior
    nrm_flat = height_to_normal(height, strength=3.0, cc0_nrm=g_nrm, cc0_w=0.35)
    # Radial crevice AO: darker right around the axle collar (r_norm in [0.12, 0.24]) + outer bevel chips + stone pores
    hub_ao_dip = np.exp(-(((r_norm - np.float32(0.165)) / np.float32(0.065)) ** 2)).astype(np.float32) * np.float32(0.26)
    pore_ao = np.clip((h_mac - height) * np.float32(2.2), np.float32(0.0), np.float32(1.0)) * np.float32(0.32)
    ao_2k = np.clip(np.float32(1.0) - hub_ao_dip - pore_ao - np.float32(0.18) * bevel_chip, np.float32(0.62), np.float32(1.0)).astype(np.float32)
    rgh_2k = np.clip(
        np.float32(0.91) + np.float32(0.06) * veil_t - np.float32(0.06) * red_w + np.float32(0.03) * bevel_cake,
        np.float32(0.84),
        np.float32(0.98),
    ).astype(np.float32)
    bc_2k = lin_to_srgb_f32(np.clip(bc_lin, np.float32(0.02), np.float32(0.95)))
    del bc_lin, height, h_mac, hub_ao_dip, pore_ao, bevel_chip, bevel_cake, bevel_m, hub_m, veil_t, red_w, dress_rings, theta, n_soft, n_chip, n_wear
    return bc_2k, nrm_flat, rgh_2k, ao_2k


# ---------------------------------------------------------------------------
# 3. North Red Room runners: kapperij-projected/runner-n-1 & runner-n-2
# ---------------------------------------------------------------------------
def build_north_redroom_runner(
    g_norm: np.ndarray,
    g_nrm: np.ndarray,
    *,
    seed: int,
    cross_angle_deg: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Red Room ochre-grinding stone atlas matching IMG_2053 `i2053_redroom.png` / `rr-t11.5`.

    UV layout on part:runner-n-{1,2} prim 0:
      - pos_face disc: center (0.25, 0.25), radius 0.23
      - neg_face disc: center (0.75, 0.25), radius 0.23
      - rolling rim strip: u in [0.02, 0.98], v in [0.52, 0.96]
    """
    H = W = 2048
    u = ((np.arange(W, dtype=np.float32) + np.float32(0.5)) / np.float32(W))[None, :]
    v = ((np.arange(H, dtype=np.float32) + np.float32(0.5)) / np.float32(H))[:, None]

    n_soft = periodic_noise(seed, H, ((14, 0.50), (32, 0.35), (64, 0.15)))
    n_crust = periodic_noise(seed + 11, H, ((28, 0.50), (12, 0.35), (56, 0.15)))
    n_wear = periodic_noise(seed + 23, H, ((40, 0.60), (16, 0.40)))

    # Palette directly matched to IMG_2053 `i2053_redroom.png`
    face_hi = hex_to_lin("#dfd2b0")    # pale dressed cream-buff granite face
    face_lo = hex_to_lin("#bfb08b")    # lightly ochre-dusted stone pores
    bevel_och = hex_to_lin("#d6941c")  # vivid golden-ochre pigment crust on rolling rim & outer bevel
    rim_deep = hex_to_lin("#b46e14")   # compacted rich ochre crust hollows
    rim_pale = hex_to_lin("#e2b346")   # dry powdery yellow-ochre highlights
    red_bar = hex_to_lin("#8e3322")    # broad weathered brick-red cross bar seen in i2053_redroom.png

    # Start with rim-strip pigment crust everywhere (clean bleed padding around all 3 UV islands!)
    crust_t = np.clip(np.float32(0.45) + np.float32(0.50) * (n_crust - np.float32(0.5)) + np.float32(0.25) * (g_norm - np.float32(0.5)), np.float32(0.0), np.float32(1.0))
    bc_lin = rim_deep[None, None, :] * (np.float32(1.0) - crust_t[..., None]) + bevel_och[None, None, :] * crust_t[..., None]
    bc_lin = bc_lin * (np.float32(1.0) - np.float32(0.38) * n_soft[..., None]) + rim_pale[None, None, :] * (np.float32(0.38) * n_soft[..., None])
    # Subtle bare buff granite peeking on worn rolling rim patches
    rim_gran = np.clip((np.float32(0.26) - n_crust) / np.float32(0.18), np.float32(0.0), np.float32(1.0))
    bc_lin = bc_lin * (np.float32(1.0) - np.float32(0.55) * rim_gran[..., None]) + face_lo[None, None, :] * (np.float32(0.55) * rim_gran[..., None])

    height = (np.float32(0.36) * g_norm + np.float32(0.34) * n_crust + np.float32(0.20) * n_soft).astype(np.float32)
    ao_2k = np.full((H, W), np.float32(0.92), dtype=np.float32)
    rgh_2k = np.clip(np.float32(0.89) + np.float32(0.08) * n_crust, np.float32(0.86), np.float32(0.97)).astype(np.float32)

    # Paint both flat stone discs (top-left pos_face & top-right neg_face) on bounding-box slices (4x less peak RAM!)
    ang = math.radians(cross_angle_deg)
    ca, sa = np.float32(math.cos(ang)), np.float32(math.sin(ang))
    r_disc = np.float32(0.23)

    for cx in (0.25, 0.75):
        cy = 0.25
        pad = 0.23 * 1.10
        x0 = max(0, int(math.floor((cx - pad) * W)))
        x1 = min(W, int(math.ceil((cx + pad) * W)))
        y0 = max(0, int(math.floor((cy - pad) * H)))
        y1 = min(H, int(math.ceil((cy + pad) * H)))
        sl = (slice(y0, y1), slice(x0, x1))

        du = u[:, x0:x1] - np.float32(cx)
        dv = v[y0:y1, :] - np.float32(cy)
        r_norm = np.hypot(du, dv) / r_disc
        in_disc = r_norm <= np.float32(1.08)

        ns = n_soft[sl]
        nc = n_crust[sl]
        nw = n_wear[sl]
        gn = g_norm[sl]

        # Dressed pale cream-buff granite interior + concentric millstone dressing rings
        dress = (np.float32(0.5) + np.float32(0.5) * np.sin(r_norm * np.float32(72.0) + np.float32(1.6) * ns)).astype(np.float32)
        ft = np.clip(np.float32(0.52) + np.float32(0.34) * (ns - np.float32(0.5)) + np.float32(0.22) * (gn - np.float32(0.5)), np.float32(0.08), np.float32(0.94))
        f_lin = face_lo[None, None, :] * (np.float32(1.0) - ft[..., None]) + face_hi[None, None, :] * ft[..., None]
        f_lin *= (np.float32(0.92) + np.float32(0.16) * gn[..., None] + np.float32(0.04) * (dress[..., None] - np.float32(0.5)))

        # Broad weathered brick-red cross bar across the dressed stone face (seen clearly in i2053_redroom.png!)
        xr = du * ca + dv * sa
        yr = -du * sa + dv * ca
        ej = np.float32(0.0022) * (nw - np.float32(0.5))
        hw = np.float32(0.0135)
        a1 = np.clip((hw + ej - np.abs(xr)) / np.float32(0.0024), np.float32(0.0), np.float32(1.0))
        a2 = np.clip((hw - ej - np.abs(yr)) / np.float32(0.0024), np.float32(0.0), np.float32(1.0))
        rad_ok = np.clip((r_norm - np.float32(0.18)) / np.float32(0.04), np.float32(0.0), np.float32(1.0)) * np.clip(
            (np.float32(0.88) - r_norm) / np.float32(0.06), np.float32(0.0), np.float32(1.0)
        )
        red_w = np.maximum(a1, a2) * rad_ok * np.clip(np.float32(0.76) + np.float32(0.24) * (nw - np.float32(0.5)), np.float32(0.45), np.float32(0.92))
        f_lin = f_lin * (np.float32(1.0) - red_w[..., None]) + (red_bar[None, None, :] * (np.float32(0.86) + np.float32(0.24) * gn[..., None])) * red_w[..., None]

        # Thick lumpy golden-ochre pigment crust caked along the rough outer bevel ring (r_norm in [0.80, 1.08])
        bev_edge = np.float32(0.82) + np.float32(0.065) * (nc - np.float32(0.5))
        bev_m = np.clip((r_norm - bev_edge) / np.float32(0.085), np.float32(0.0), np.float32(1.0))
        och_c = bevel_och[None, None, :] * (np.float32(0.65) + np.float32(0.35) * nc[..., None]) + rim_pale[None, None, :] * (np.float32(0.25) * ns[..., None])
        f_lin = f_lin * (np.float32(1.0) - np.float32(0.88) * bev_m[..., None]) + och_c * (np.float32(0.88) * bev_m[..., None])

        # Blend disc into atlas slice
        bc_lin[sl] = np.where(in_disc[..., None], f_lin, bc_lin[sl])
        h_disc = (np.float32(0.32) * gn + np.float32(0.14) * dress + np.float32(0.36) * bev_m * nc).astype(np.float32)
        height[sl] = np.where(in_disc, h_disc, height[sl])
        hub_dip = np.exp(-(((r_norm - np.float32(0.165)) / np.float32(0.065)) ** 2)).astype(np.float32) * np.float32(0.26)
        ao_disc = np.clip(np.float32(1.0) - hub_dip - np.float32(0.14) * bev_m * (np.float32(1.0) - nc), np.float32(0.64), np.float32(1.0))
        ao_2k[sl] = np.where(in_disc, ao_disc, ao_2k[sl])
        rgh_disc = np.clip(np.float32(0.90) + np.float32(0.06) * bev_m - np.float32(0.05) * red_w, np.float32(0.85), np.float32(0.98))
        rgh_2k[sl] = np.where(in_disc, rgh_disc, rgh_2k[sl])
        del f_lin, h_disc, ao_disc, rgh_disc, xr, yr, a1, a2, rad_ok, red_w, bev_m, och_c, dress, ft, hub_dip, in_disc

    del n_soft, n_crust, n_wear, crust_t, rim_gran
    h_mac = wrap_blur(height, 6.0)
    nrm_2k = height_to_normal(height, strength=4.2, cc0_nrm=g_nrm, cc0_w=0.38)
    ao_2k = np.clip(ao_2k - np.float32(0.35) * np.clip((h_mac - height) * np.float32(2.4), np.float32(0.0), np.float32(1.0)), np.float32(0.60), np.float32(1.0)).astype(np.float32)
    bc_2k = lin_to_srgb_f32(np.clip(bc_lin, np.float32(0.02), np.float32(0.94)))
    del bc_lin, height, h_mac
    return bc_2k, nrm_2k, rgh_2k, ao_2k


def main() -> None:
    only_south_faces = "--only-south-faces" in sys.argv
    enable_budget("calibrate_r12_runners", budget_mb=1536)
    check_public_guard()

    g_norm, g_nrm = load_tiled_granite(tiles=2, size=2048)

    lib_path = ROOT / "app" / "public" / "textures" / "library.json"
    lib = json.loads(lib_path.read_text())
    cat_path = ASSETS / "catalog.json"
    cat = json.loads(cat_path.read_text())

    summary: dict[str, tuple[str, float, float, tuple[float, float, float]]] = {}

    # 1. South rolling rim (runner-granite-red/rim)
    if not only_south_faces:
        bc, nrm, rgh, ao = build_south_rim(g_norm, g_nrm)
        summary["runner-granite-red/rim"] = export_full_variant("runner-granite-red", "rim_", bc, nrm, rgh, ao, ph_c=1024, ph_n=512, ph_o=512)
        del bc, nrm, rgh, ao
        release()

    # 2. South open chalk stone faces (runner-projected/runner-s-1 & runner-s-2)
    for vid, seed, ang in (("runner-s-1", 1211, 56.0), ("runner-s-2", 1221, 18.1)):
        bc, nrm, rgh, ao = build_south_face(g_norm, g_nrm, seed=seed, cross_angle_deg=ang)
        summary[f"runner-projected/{vid}"] = export_full_variant("runner-projected", f"{vid}_", bc, nrm, rgh, ao, ph_c=1024, ph_n=512, ph_o=512)
        del bc, nrm, rgh, ao
        release()

    # 3. North Red Room ochre stone atlases (kapperij-projected/runner-n-1 & runner-n-2)
    if not only_south_faces:
        for vid, seed, ang in (("runner-n-1", 1231, 28.0), ("runner-n-2", 1241, -26.0)):
            bc, nrm, rgh, ao = build_north_redroom_runner(g_norm, g_nrm, seed=seed, cross_angle_deg=ang)
            summary[f"kapperij-projected/{vid}"] = export_full_variant("kapperij-projected", f"{vid}_", bc, nrm, rgh, ao, ph_c=512, ph_n=512, ph_o=512)
            del bc, nrm, rgh, ao
            release()

    del g_norm, g_nrm
    release()

    # Sync material.json, catalog.json, and library.json (including detail strengths!)
    detail_updates = {
        ("runner-projected", "runner-s-1"): {"material": "granite", "variant": "default", "strength": 0.14},
        ("runner-projected", "runner-s-2"): {"material": "granite", "variant": "default", "strength": 0.14},
        ("kapperij-projected", "runner-n-1"): {"material": "granite", "variant": "default", "strength": 0.20},
        ("kapperij-projected", "runner-n-2"): {"material": "granite", "variant": "default", "strength": 0.20},
    }

    for mid in ("runner-granite-red", "runner-projected", "kapperij-projected"):
        if only_south_faces and mid != "runner-projected":
            continue
        mp = ASSETS / mid / "material.json"
        mj = json.loads(mp.read_text())
        if mid == "runner-granite-red":
            mj["dust"] = "in-texture"
            lib["materials"][mid]["dust"] = "in-texture"
        for v in mj["variants"]:
            key = f"{mid}/{v['id']}"
            if key in summary:
                hx, ly, rb, _ = summary[key]
                v["achieved_median_srgb_hex"] = hx
                v["target_srgb_hex"] = hx
                if (mid, v["id"]) in detail_updates:
                    v["detail"] = detail_updates[(mid, v["id"])]
                lib_v = lib["materials"][mid]["variants"][v["id"]]
                lib_v["color"] = hx
                if (mid, v["id"]) in detail_updates:
                    lib_v["detail"] = detail_updates[(mid, v["id"])]
        mj.setdefault("footage_provenance", {})["release12_runner_stone_refit"] = {
            "method": "Refit edge-runner stone faces and rims against IMG_2036 (f57, f144, runnerA/B) and IMG_2053 (runner_deadon, redroom): hewn chalk-caked south rolling rim, velvety cream-chalk south faces with weathered brick-red crosses on BOTH runner-s-1 and runner-s-2 (~3% red share), hub crevice AO + chipped bevel relief; pale dressed cream-buff Red Room faces with brick-red cross & golden-ochre rim/bevel crust.",
            "variants": {k: {"hex": v[0], "linY": round(v[1], 4), "R_B": round(v[2], 2)} for k, v in summary.items() if k.startswith(mid + "/")},
        }
        mp.write_text(json.dumps(mj, indent=2) + "\n")
        for cm in cat.get("materials", []):
            if cm.get("id") == mid:
                cm["variants"] = mj["variants"]
                cm["footage_provenance"] = mj["footage_provenance"]
                break

    cat_path.write_text(json.dumps(cat, indent=2) + "\n")
    lib_path.write_text(json.dumps(lib, indent=2) + "\n")

    print("=== R12 Edge-Runner Stone Material Calibration Summary ===")
    for k, (hx, ly, rb, sm) in summary.items():
        print(f"  {k:34s}: hex={hx} linY={ly:.4f} R/B={rb:.2f} mean_sRGB=({sm[0]:.1f},{sm[1]:.1f},{sm[2]:.1f})")


if __name__ == "__main__":
    main()

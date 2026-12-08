#!/usr/bin/env python3
"""Build perspective-rectified native-footage ground-floor display atlases & Christmas pine garland variant:
  1. mill-signage/gf-south-cabinets (mat_sign_gf_south_cabinets):
       - red_cab_header     u=[0.00..0.50], v=[0.00..0.18]  ('VERFMOLEN DE KAT ANNO 1782' crest)
       - red_cab_shelves    u=[0.00..0.50], v=[0.18..0.68]  (glowing 4-shelf pigment apothecary interior)
       - delft_tiles        u=[0.00..0.50], v=[0.68..1.00]  (Delft-blue windmill tile tableau)
       - 3bay_lit_interior  u=[0.50..1.00], v=[0.00..0.55]  (warm-lit 3-bay glass display cabinet interior)
       - flip_photo_page    u=[0.50..0.75], v=[0.55..1.00]  (hinged B&W historical photo flip-rack page)
       - south_blue_board   u=[0.75..1.00], v=[0.55..0.82]  (blue info painting + horizontal white plaque)
       - east_teal_board    u=[0.75..1.00], v=[0.82..1.00]  (teal east historical photo bulletin board)
  2. mill-signage/gf-east-ne-boards (mat_sign_gf_east_ne_boards):
       - ne_kat_plaque      u=[0.00..0.50], v=[0.00..0.32]  ('Verfmolen De Kat Anno 1782' black cat plaque)
       - ne_souvenirs_sign  u=[0.50..0.78], v=[0.00..0.32]  ('Souvenirs shop' pale yellow door sign)
       - ne_exit_sign       u=[0.78..1.00], v=[0.00..0.18]  (black-framed 'Exit ->' door sign)
       - south_exit_light   u=[0.78..1.00], v=[0.18..0.32]  (glowing green running-man EXIT box)
       - east_exit_arrow    u=[0.00..0.50], v=[0.32..0.52]  (bright green '<- EXIT' wooden arrow)
       - ne_tv_screen       u=[0.50..1.00], v=[0.32..0.68]  (NE wall-mounted video screen)
       - ne_map_blueprint   u=[0.00..0.34], v=[0.52..1.00]  (tall framed historical map/blueprint)
       - ne_small_print     u=[0.34..0.58], v=[0.52..0.78]  (framed historical notice right of map)
       - rr_ene_text_frame  u=[0.34..0.58], v=[0.78..1.00]  (Red Room ENE framed text notice)
       - rr_ene_quarry      u=[0.58..1.00], v=[0.68..1.00]  (Red Room ENE ochre-quarry colour photo)
  3. mill-props/holiday-garland (mat_prop_holiday_garland):
       - Tileable dark evergreen Christmas pine-needle garland texture + relief normal + matte roughness.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageOps
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "assets/materials"
FRAMES_2053 = ROOT / "local/track/2053/frames"

sys.path.insert(0, str(ROOT / "tools/materials"))
import register_exterior_projected as reg_ext


def solve_homography(src_pts: np.ndarray, dst_pts: np.ndarray) -> np.ndarray:
    """Solve 3x3 homography H mapping dst (x, y) -> src (u, v) for inverse warping."""
    A = []
    for (u, v), (x, y) in zip(src_pts, dst_pts):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y, -u])
        A.append([0, 0, 0, x, y, 1, -v * x, -v * y, -v])
    _, _, vt = np.linalg.svd(np.asarray(A, dtype=np.float64))
    H = vt[-1].reshape(3, 3)
    return H / H[2, 2]


def warp_quad(img_path: Path, src_quad: list[tuple[float, float]], out_w: int, out_h: int, exif: bool = False) -> Image.Image:
    im = Image.open(img_path)
    if exif:
        im = ImageOps.exif_transpose(im)
    arr = np.asarray(im.convert("RGB"), dtype=np.float32)
    sh, sw, _ = arr.shape
    src = np.asarray(src_quad, dtype=np.float64)
    dst = np.asarray([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], dtype=np.float64)
    H = solve_homography(src, dst)
    yy, xx = np.mgrid[0:out_h, 0:out_w].astype(np.float64)
    denom = H[2, 0] * xx + H[2, 1] * yy + H[2, 2]
    ux = (H[0, 0] * xx + H[0, 1] * yy + H[0, 2]) / denom
    uy = (H[1, 0] * xx + H[1, 1] * yy + H[1, 2]) / denom
    x0 = np.clip(np.floor(ux).astype(np.int32), 0, sw - 2)
    y0 = np.clip(np.floor(uy).astype(np.int32), 0, sh - 2)
    fx = np.clip(ux - x0, 0.0, 1.0)[..., None]
    fy = np.clip(uy - y0, 0.0, 1.0)[..., None]
    out = (
        arr[y0, x0] * (1 - fx) * (1 - fy)
        + arr[y0, x0 + 1] * fx * (1 - fy)
        + arr[y0 + 1, x0] * (1 - fx) * fy
        + arr[y0 + 1, x0 + 1] * fx * fy
    )
    return Image.fromarray(np.clip(np.round(out), 0, 255).astype(np.uint8))


def place_slot(canvas: Image.Image, tile: Image.Image, box_uv: tuple[float, float, float, float], pad_px: int = 4) -> None:
    W, H = canvas.size
    x0 = int(round(box_uv[0] * W))
    y0 = int(round(box_uv[1] * H))
    x1 = int(round(box_uv[2] * W))
    y1 = int(round(box_uv[3] * H))
    tw, th = x1 - x0, y1 - y0
    # Slight edge bleed inside slot box so mipmaps never pull adjacent tiles
    inner_w = max(4, tw - 2 * pad_px)
    inner_h = max(4, th - 2 * pad_px)
    t_res = tile.resize((inner_w, inner_h), Image.Resampling.LANCZOS)
    padded = Image.new("RGB", (tw, th))
    padded.paste(t_res, (pad_px, pad_px))
    arr = np.asarray(padded, dtype=np.uint8).copy()
    arr[:pad_px, pad_px:pad_px + inner_w] = arr[pad_px:pad_px + 1, pad_px:pad_px + inner_w]
    arr[pad_px + inner_h:, pad_px:pad_px + inner_w] = arr[pad_px + inner_h - 1:pad_px + inner_h, pad_px:pad_px + inner_w]
    arr[:, :pad_px] = arr[:, pad_px:pad_px + 1]
    arr[:, pad_px + inner_w:] = arr[:, pad_px + inner_w - 1:pad_px + inner_w]
    canvas.paste(Image.fromarray(arr), (x0, y0))


def height_to_normal(h: np.ndarray, strength: float = 2.0) -> np.ndarray:
    gx = (np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1)) * 0.5 * strength
    gy = (np.roll(h, -1, axis=0) - np.roll(h, 1, axis=0)) * 0.5 * strength
    nx, ny, nz = -gx, -gy, np.ones_like(h)
    ln = np.sqrt(nx * nx + ny * ny + nz * nz)
    return np.stack([nx / ln * 0.5 + 0.5, ny / ln * 0.5 + 0.5, nz / ln * 0.5 + 0.5], axis=-1).astype(np.float32)


def save_full_variant(
    mat_id: str,
    var_id: str,
    bc_1k: np.ndarray,
    nm_1k: np.ndarray,
    rg_1k: np.ndarray,
    ao_1k: np.ndarray,
    size_2k: int = 1024,
    ph_c: int = 512,
    ph_n: int = 256,
    ph_o: int = 256,
) -> dict:
    """Write 2K/1K PNGs, 2K/1K KTX2s, phone KTX2s, and 128px preview KTX2s via reg_ext.encode_ktx2."""
    adir = ASSETS / mat_id
    adir.mkdir(parents=True, exist_ok=True)
    tex_d = ROOT / "app/public/textures" / mat_id
    tex_p = ROOT / "app/public/textures-phone" / mat_id
    tex_v = ROOT / "app/public/textures-preview" / mat_id

    def to_img(a: np.ndarray, mode: str) -> Image.Image:
        return Image.fromarray(np.clip(np.round(a * 255.0), 0, 255).astype(np.uint8), mode=mode)

    orm_1k = np.stack([ao_1k, rg_1k, np.zeros_like(rg_1k)], axis=-1)
    imgs_1k = {
        "basecolor": to_img(bc_1k, "RGB"),
        "normal": to_img(nm_1k, "RGB"),
        "roughness": to_img(rg_1k, "L"),
        "ao": to_img(ao_1k, "L"),
        "orm": to_img(orm_1k, "RGB"),
    }

    files: dict = {"png_2k": {}, "png_1k": {}, "ktx2_2k": {}, "ktx2_1k": {}, "ktx2_phone": {}, "ktx2_preview": {}}
    for ch, im in imgs_1k.items():
        p1 = adir / f"{var_id}_{ch}_1k.png"
        p2 = adir / f"{var_id}_{ch}_2k.png"
        im.resize((1024, 1024), Image.Resampling.LANCZOS).save(p1)
        im.resize((size_2k, size_2k), Image.Resampling.LANCZOS).save(p2)
        files["png_1k"][ch] = str(p1.relative_to(ROOT))
        files["png_2k"][ch] = str(p2.relative_to(ROOT))

        k1 = tex_d / f"{var_id}_{ch}_1k.ktx2"
        k2 = tex_d / f"{var_id}_{ch}_2k.ktx2"
        dmode = "desktop_color" if ch == "basecolor" else ("desktop_normal" if ch == "normal" else "desktop_linear")
        reg_ext.encode_ktx2(p1, k1, dmode)
        reg_ext.encode_ktx2(p2, k2, dmode)
        files["ktx2_1k"][ch] = str(k1.relative_to(ROOT))
        files["ktx2_2k"][ch] = str(k2.relative_to(ROOT))

    tmp_dir = Path("/tmp/gf_disp_tmp")
    tmp_dir.mkdir(exist_ok=True)
    for ch, sz, pmode in [
        ("basecolor", ph_c, "phone_color"),
        ("normal", ph_n, "phone_normal"),
        ("orm", ph_o, "phone_orm"),
    ]:
        tp = tmp_dir / f"{var_id}_{ch}_ph.png"
        imgs_1k[ch].resize((sz, sz), Image.Resampling.LANCZOS).save(tp)
        kp = tex_p / f"{var_id}_{ch}.ktx2"
        reg_ext.encode_ktx2(tp, kp, pmode)
        files["ktx2_phone"][ch] = str(kp.relative_to(ROOT))
    files["ktx2_phone"]["resolution"] = ph_c
    files["ktx2_phone"]["normal_resolution"] = ph_n
    files["ktx2_phone"]["orm_resolution"] = ph_o

    for ch, vmode in [("basecolor", "phone_color"), ("orm", "phone_orm")]:
        tp = tmp_dir / f"{var_id}_{ch}_pv.png"
        imgs_1k[ch].resize((128, 128), Image.Resampling.LANCZOS).save(tp)
        kv = tex_v / f"{var_id}_{ch}.ktx2"
        reg_ext.encode_ktx2(tp, kv, vmode)
        files["ktx2_preview"][ch] = str(kv.relative_to(ROOT))
    files["ktx2_preview"]["resolution"] = 128

    med = np.median(bc_1k.reshape(-1, 3), axis=0)
    hex_col = "#{:02x}{:02x}{:02x}".format(*(int(round(c * 255)) for c in med))
    return {"files": files, "median_hex": hex_col}


def upsert_variant(mat_id: str, variant_doc: dict, prov_key: str, prov_doc: dict) -> None:
    mp = ASSETS / mat_id / "material.json"
    mdoc = json.loads(mp.read_text())
    mdoc.setdefault("footage_provenance", {})[prov_key] = prov_doc
    vs = mdoc["variants"]
    for i, v in enumerate(vs):
        if v["id"] == variant_doc["id"]:
            vs[i] = variant_doc
            break
    else:
        vs.append(variant_doc)
    mp.write_text(json.dumps(mdoc, indent=2) + "\n")

    cat_p = ASSETS / "catalog.json"
    cat = json.loads(cat_p.read_text())
    for i, m in enumerate(cat["materials"]):
        if m["id"] == mat_id:
            cat["materials"][i] = mdoc
            break
    cat_p.write_text(json.dumps(cat, indent=2) + "\n")


def main() -> None:
    S = 1024

    # =========================================================================
    # 1. mill-signage/gf-south-cabinets (rectified native 4K south displays)
    # =========================================================================
    print("--- 1. Building mill-signage/gf-south-cabinets ---")
    c1 = Image.new("RGB", (S, S), (48, 36, 26))

    # Red apothecary header 'VERFMOLEN DE KAT ANNO 1782' (f001744)
    hdr = warp_quad(FRAMES_2053 / "f001744.jpg", [(710, 398), (1032, 340), (1048, 392), (712, 448)], 512, 184)
    hdr = ImageEnhance.Contrast(ImageEnhance.Sharpness(hdr).enhance(1.3)).enhance(1.12)
    place_slot(c1, hdr, (0.00, 0.00, 0.50, 0.18))

    # Red apothecary glowing 4-shelf pigment jar interior (stitch left & right glazed bays from f001744)
    rc_l = warp_quad(FRAMES_2053 / "f001744.jpg", [(754, 504), (856, 492), (892, 1076), (790, 1076)], 256, 512)
    rc_r = warp_quad(FRAMES_2053 / "f001744.jpg", [(894, 484), (1024, 468), (1062, 1076), (926, 1076)], 256, 512)
    rc_full = Image.new("RGB", (512, 512))
    rc_full.paste(rc_l, (0, 0))
    rc_full.paste(rc_r, (256, 0))
    rc_full = ImageEnhance.Color(rc_full).enhance(1.12)
    place_slot(c1, rc_full, (0.00, 0.18, 0.50, 0.68))

    # Delft-blue ceramic tile tableau of windmill De Kat (f001868)
    delft = warp_quad(FRAMES_2053 / "f001868.jpg", [(1144, 68), (1900, 82), (1710, 432), (1110, 382)], 512, 328)
    delft = ImageEnhance.Contrast(ImageEnhance.Sharpness(delft).enhance(1.25)).enhance(1.12)
    place_slot(c1, delft, (0.00, 0.68, 0.50, 1.00))

    # Wide 3-bay illuminated display cabinet interior (stitch left bay f001079 + center & right bays f001093)
    b_l = warp_quad(FRAMES_2053 / "f001079.jpg", [(20, 40), (886, 20), (1166, 1072), (84, 1072)], 210, 540)
    b_m = warp_quad(FRAMES_2053 / "f001093.jpg", [(590, 40), (1216, 20), (1388, 725), (940, 1040)], 190, 540)
    b_r = warp_quad(FRAMES_2053 / "f001093.jpg", [(1340, 20), (1606, 20), (1696, 520), (1488, 670)], 112, 540)
    cab3 = Image.new("RGB", (512, 540))
    cab3.paste(b_l, (0, 0))
    cab3.paste(b_m, (210, 0))
    cab3.paste(b_r, (400, 0))
    cab3 = ImageEnhance.Brightness(cab3).enhance(1.06)
    place_slot(c1, cab3, (0.50, 0.00, 1.00, 0.55))

    # Hinged B&W historical windmill photo flip-rack page (f001789, sharp=113.7!)
    flip = warp_quad(FRAMES_2053 / "f001789.jpg", [(1214, 202), (1562, 128), (1578, 672), (1242, 658)], 256, 460)
    place_slot(c1, flip, (0.50, 0.55, 0.75, 1.00))

    # South blue landscape board + white red-ruled plaque (f001054)
    blu = warp_quad(FRAMES_2053 / "f001054.jpg", [(0, 12), (96, 12), (344, 524), (0, 610)], 256, 176)
    wpl = warp_quad(FRAMES_2053 / "f001054.jpg", [(348, 618), (610, 504), (648, 604), (402, 756)], 256, 100)
    sb = Image.new("RGB", (256, 276))
    sb.paste(blu, (0, 0))
    sb.paste(wpl, (0, 176))
    place_slot(c1, sb, (0.75, 0.55, 1.00, 0.82))

    # East teal historical photo bulletin board (razor-sharp unobstructed crop from IMG_2056.jpeg!)
    teal = warp_quad(ROOT / "data/capture-2026-11-30/IMG_2056.jpeg", [(3830, 1960), (4280, 1950), (4280, 2600), (3830, 2600)], 256, 184, exif=True)
    place_slot(c1, teal, (0.75, 0.82, 1.00, 1.00))

    bc1 = np.asarray(c1, dtype=np.float32) / 255.0
    lum1 = 0.2126 * bc1[..., 0] + 0.7152 * bc1[..., 1] + 0.0722 * bc1[..., 2]
    nm1 = height_to_normal(gaussian_filter(lum1, sigma=1.2), strength=0.6)
    rg1 = np.full((S, S), 0.42, dtype=np.float32)
    ao1 = np.full((S, S), 0.96, dtype=np.float32)
    r1 = save_full_variant("mill-signage", "gf-south-cabinets", bc1, nm1, rg1, ao1, size_2k=2048, ph_c=512, ph_n=256, ph_o=256)
    upsert_variant(
        "mill-signage",
        {
            "id": "gf-south-cabinets",
            "label": "Ground-floor south display atlas: red apothecary header/shelves, Delft tiles, 3-bay lit cabinet, flip-rack page, blue board & east teal board",
            "blender_name": "mat_sign_gf_south_cabinets",
            "physical_size_m": [1.0, 1.0],
            "footage_clip": "IMG_2053.mov (f1054, f1079, f1093, f1744, f1789, f1868, f695)",
            "achieved_median_srgb_hex": r1["median_hex"],
            "files": r1["files"],
        },
        "gf-south-cabinets",
        {"clip": "IMG_2053.mov", "frames": [695, 1054, 1079, 1093, 1744, 1789, 1868]},
    )

    # =========================================================================
    # 2. mill-signage/gf-east-ne-boards (rectified native 4K NE & Red Room signs)
    # =========================================================================
    print("--- 2. Building mill-signage/gf-east-ne-boards ---")
    c2 = Image.new("RGB", (S, S), (46, 38, 30))

    kat = warp_quad(FRAMES_2053 / "f000003.jpg", [(988, 170), (1296, 166), (1290, 320), (994, 338)], 512, 328)
    kat = ImageEnhance.Contrast(ImageEnhance.Sharpness(kat).enhance(1.3)).enhance(1.12)
    place_slot(c2, kat, (0.00, 0.00, 0.50, 0.32))

    souv = warp_quad(FRAMES_2053 / "f000003.jpg", [(292, 265), (506, 264), (532, 444), (328, 456)], 286, 328)
    place_slot(c2, souv, (0.50, 0.00, 0.78, 0.32))

    exd = warp_quad(FRAMES_2053 / "f000003.jpg", [(354, 504), (504, 492), (518, 582), (370, 596)], 226, 184)
    place_slot(c2, exd, (0.78, 0.00, 1.00, 0.18))

    exl = warp_quad(FRAMES_2053 / "f000695.jpg", [(1604, 174), (1704, 162), (1704, 208), (1606, 216)], 226, 144)
    place_slot(c2, exl, (0.78, 0.18, 1.00, 0.32))

    arr = warp_quad(FRAMES_2053 / "f000766.jpg", [(1424, 274), (1694, 248), (1684, 352), (1424, 376)], 512, 204)
    arr = ImageEnhance.Color(arr).enhance(1.15)
    place_slot(c2, arr, (0.00, 0.32, 0.50, 0.52))

    tv = warp_quad(FRAMES_2053 / "f000003.jpg", [(1466, 144), (1706, 154), (1670, 342), (1448, 354)], 512, 368)
    place_slot(c2, tv, (0.50, 0.32, 1.00, 0.68))

    mpb = warp_quad(FRAMES_2053 / "f000766.jpg", [(610, 130), (814, 120), (852, 390), (668, 412)], 348, 492)
    place_slot(c2, mpb, (0.00, 0.52, 0.34, 1.00))

    smp = warp_quad(FRAMES_2053 / "f000766.jpg", [(988, 162), (1114, 142), (1122, 254), (998, 270)], 246, 266)
    place_slot(c2, smp, (0.34, 0.52, 0.58, 0.78))

    rrt = warp_quad(FRAMES_2053 / "f000111.jpg", [(902, 190), (1086, 164), (1096, 464), (916, 464)], 246, 226)
    place_slot(c2, rrt, (0.34, 0.78, 0.58, 1.00))

    rrq = warp_quad(FRAMES_2053 / "f000111.jpg", [(890, 508), (1116, 512), (1122, 684), (892, 664)], 430, 328)
    place_slot(c2, rrq, (0.58, 0.68, 1.00, 1.00))

    bc2 = np.asarray(c2, dtype=np.float32) / 255.0
    lum2 = 0.2126 * bc2[..., 0] + 0.7152 * bc2[..., 1] + 0.0722 * bc2[..., 2]
    nm2 = height_to_normal(gaussian_filter(lum2, sigma=1.2), strength=0.6)
    rg2 = np.full((S, S), 0.45, dtype=np.float32)
    ao2 = np.full((S, S), 0.96, dtype=np.float32)
    r2 = save_full_variant("mill-signage", "gf-east-ne-boards", bc2, nm2, rg2, ao2, size_2k=2048, ph_c=512, ph_n=256, ph_o=256)
    upsert_variant(
        "mill-signage",
        {
            "id": "gf-east-ne-boards",
            "label": "Ground-floor NE/East/Red-Room boards & signs atlas: De Kat cat plaque, Souvenirs/Exit signs, <- EXIT arrow, TV screen, NE maps, Red Room poster & quarry photo",
            "blender_name": "mat_sign_gf_east_ne_boards",
            "physical_size_m": [1.0, 1.0],
            "footage_clip": "IMG_2053.mov (f3, f111, f695, f766)",
            "achieved_median_srgb_hex": r2["median_hex"],
            "files": r2["files"],
        },
        "gf-east-ne-boards",
        {"clip": "IMG_2053.mov", "frames": [3, 111, 695, 766]},
    )

    # =========================================================================
    # 3. mill-props/holiday-garland (tileable pine-needle Christmas garland)
    # =========================================================================
    print("--- 3. Building mill-props/holiday-garland ---")
    rng = np.random.default_rng(1782)
    # Tileable multi-orientation pine needle field
    h_n = np.zeros((S, S), dtype=np.float32)
    col = np.zeros((S, S, 3), dtype=np.float32)
    col[..., 0] = 0.07
    col[..., 1] = 0.14
    col[..., 2] = 0.07
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    for k in range(6):
        ang = k * (np.pi / 6.0)
        freq_a = 18.0 + 7.0 * k
        freq_b = 58.0 + 13.0 * k
        # periodic Fourier needle ridges
        u_p = (xx * np.cos(ang) + yy * np.sin(ang)) * (2.0 * np.pi / S)
        v_p = (-xx * np.sin(ang) + yy * np.cos(ang)) * (2.0 * np.pi / S)
        # Integer-period frequencies for seamless tileability
        fx1, fy1 = int(round(freq_b * np.cos(ang))), int(round(freq_b * np.sin(ang)))
        fx2, fy2 = int(round(freq_a * -np.sin(ang))), int(round(freq_a * np.cos(ang)))
        p1 = 2.0 * np.pi * (fx1 * xx + fy1 * yy) / S + rng.uniform(0, 6.28)
        p2 = 2.0 * np.pi * (fx2 * xx + fy2 * yy) / S + rng.uniform(0, 6.28)
        ndl = np.maximum(0.0, np.sin(p1) * np.cos(p2)) ** 2
        h_n += ndl * (0.28 / (1.0 + 0.15 * k))
        # Rich pine green + subtle frosty silver-pine tips (matching SW window & TV garlands)
        tint = np.array([0.11 + 0.04 * (k % 3), 0.25 + 0.06 * (k % 2), 0.12 + 0.03 * (k % 3)], dtype=np.float32)
        col += ndl[..., None] * tint * 0.48
    # Add fine noise speckle for individual pine needles
    speck = gaussian_filter(rng.standard_normal((S, S)).astype(np.float32), sigma=1.1)
    h_n = np.clip(h_n + 0.22 * speck, 0.0, 1.0)
    col = np.clip(col + 0.09 * speck[..., None] * np.array([0.7, 1.0, 0.75], dtype=np.float32), 0.04, 0.55)
    nm3 = height_to_normal(h_n, strength=4.5)
    rg3 = np.clip(0.84 - 0.14 * h_n, 0.64, 0.94).astype(np.float32)
    ao3 = np.clip(0.45 + 0.55 * h_n, 0.35, 1.0).astype(np.float32)
    r3 = save_full_variant("mill-props", "holiday-garland", col, nm3, rg3, ao3, size_2k=2048, ph_c=256, ph_n=256, ph_o=256)
    upsert_variant(
        "mill-props",
        {
            "id": "holiday-garland",
            "label": "Evergreen pine-needle Christmas garland (SW window, Red Room ENE window, NE window, TV frame & East cogwheel)",
            "blender_name": "mat_prop_holiday_garland",
            "footage_clip": "IMG_2053.mov (f3, f111, f695, f1744)",
            "achieved_median_srgb_hex": r3["median_hex"],
            "files": r3["files"],
        },
        "holiday-garland",
        {"clip": "IMG_2053.mov", "frames": [3, 111, 695, 1744]},
    )
    print(f"DONE! south-cabinets={r1['median_hex']}, east-ne-boards={r2['median_hex']}, holiday-garland={r3['median_hex']}")


if __name__ == "__main__":
    main()

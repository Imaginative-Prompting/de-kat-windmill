#!/usr/bin/env python3
"""Build conservative per-frame validity masks for WP-24c exterior photo-projection:
  - Rejects overcast sky (bright low-chroma pixels)
  - Rejects people (visitors on stage in IMG_2058, behind tail in IMG_2042, on path in IMG_2065)
  - Rejects foreground reeds, water, dock reflections, flagpole, and dark wooden kiosk
  - Rejects close-up foreground occluders (green wire gate & red bracket in IMG_2051;
    tail pole, winding wheel, mooring rope, phone/hand in IMG_2042)
  - Separate deck wet-glare mask rejecting bright specular sky reflections on wet stage planks

Saves `<key>_valid.npy` (bool HxW, True = usable pixel), `<key>_deck_valid.npy` (stricter
glare-free mask for stage-deck), and `<key>_mask_viz.png` for visual audit.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EXT_DIR = ROOT / "local" / "projection" / "exterior"
CAMS_JSON = EXT_DIR / "cameras.json"
MASK_DIR = EXT_DIR / "masks"


def draw_poly_zero(mask: np.ndarray, pts: list[tuple[int, int]]) -> None:
    arr = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))
    cv2.fillPoly(mask, [arr], 0)


def draw_rect_zero(mask: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> None:
    cv2.rectangle(mask, (x0, y0), (x1, y1), 0, thickness=-1)


def sky_mask(bgr: np.ndarray, luma_thresh: float = 0.56, chroma_thresh: float = 0.15) -> np.ndarray:
    """Return bool mask of connected overcast sky pixels touching the top border (y=0)."""
    rgb = bgr[:, :, ::-1].astype(np.float32) / 255.0
    luma = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    chroma = rgb.max(axis=-1) - rgb.min(axis=-1)
    # Overcast sky is bright, cool/neutral (B >= R - 0.03), low-chroma, and connected to the top border
    cand = (luma > luma_thresh) & (chroma < chroma_thresh) & (rgb[..., 2] >= rgb[..., 0] - 0.03)
    n_lbl, labels = cv2.connectedComponents(cand.astype(np.uint8), connectivity=4)
    top_labels = set(np.unique(labels[0, :]).tolist()) - {0}
    sky = np.isin(labels, list(top_labels))
    # Dilate sky slightly (6 px) so bright sky fringes never bleed onto thatch/roof silhouettes
    sky_u8 = cv2.dilate(sky.astype(np.uint8), np.ones((13, 13), np.uint8), iterations=1)
    return sky_u8 > 0


def main() -> None:
    MASK_DIR.mkdir(parents=True, exist_ok=True)
    cams = json.loads(CAMS_JSON.read_text())

    for key, c in cams.items():
        img_p = ROOT / c["file_rel"]
        bgr = cv2.imread(str(img_p), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(img_p)
        H, W = bgr.shape[:2]
        valid = np.full((H, W), 255, dtype=np.uint8)

        # 1. Universal overcast sky rejection (connected to top border -> preserves lichen & chalk blocks!)
        sky = sky_mask(bgr, luma_thresh=0.56, chroma_thresh=0.15)
        valid[sky] = 0

        if key == "2065":
            # Water, foreground reeds, right-side reed bank & visitors on the path
            draw_poly_zero(valid, [
                (0, 2405), (2820, 2405), (2860, 2235), (3050, 2190),
                (W, 2140), (W, H), (0, H),
            ])
            # Distant left windmill & shoreline left of drying shed
            draw_rect_zero(valid, 0, 0, 810, H)
            # Right of shed + flag
            draw_rect_zero(valid, 2930, 0, W, H)
            # Lower sail blade crossing part:thatch (never bake moving sails onto thatch!)
            draw_poly_zero(valid, [
                (1480, 960), (1710, 940), (2025, 1665), (1780, 1745),
            ])
            # Upper-right tail strut peeking beside right thatch edge
            draw_poly_zero(valid, [(1850, 1100), (2090, 1100), (2050, 1520), (1880, 1520)])
            # Green "DE KAT" crane arm & wheel in front of south shed wall (keep crane on its own mesh!)
            draw_poly_zero(valid, [
                (1700, 2060), (2045, 2060), (1960, 2390), (1700, 2390),
            ])

        elif key == "2058":
            # 5 visitors standing on the stage railing
            draw_rect_zero(valid, 1260, 1730, 2060, 1980)
            # Foreground reeds + dark wooden kiosk in front of north shed wall
            draw_poly_zero(valid, [
                (0, 2635), (900, 2655), (1450, 2610), (1750, 2625),
                (2070, 2650), (2175, 2445), (2425, 2445), (2445, 2755),
                (W, 2755), (W, H), (0, H),
            ])
            # Dutch flag & pole on far left
            draw_rect_zero(valid, 0, 1850, 310, H)
            # Distant water & bridge right of shed
            draw_rect_zero(valid, 2930, 2000, W, H)
            # Tail-pole struts & winding wheel crossing part:thatch (never bake moving tail onto thatch!)
            cv2.line(valid, (1565, 975), (2290, 1720), 0, thickness=82)   # left long diagonal strut
            cv2.line(valid, (1910, 970), (2290, 1720), 0, thickness=78)   # inner-left strut
            cv2.line(valid, (2170, 955), (2290, 1720), 0, thickness=92)   # center vertical tail pole
            cv2.line(valid, (2610, 1020), (2290, 1720), 0, thickness=82)  # right long diagonal strut
            cv2.line(valid, (1565, 975), (2610, 1020), 0, thickness=65)   # top horizontal spreader beam
            cv2.circle(valid, (2285, 1740), 195, 0, thickness=-1)         # winding wheel circle
            # Vertical & diagonal green stage struts in front of east roof & north shed wall
            for sx0, sy0, sx1, sy1, th in [
                (1320, 1990, 1320, 2410, 46),
                (1465, 1990, 1465, 2400, 46),
                (1615, 1990, 1615, 2390, 46),
                (1770, 1990, 1770, 2390, 46),
                (1990, 1990, 1990, 2380, 46),
                (2310, 1990, 2310, 2660, 50),
                (2515, 2000, 2415, 2760, 56),
                (2635, 2000, 2500, 2760, 56),
                (2755, 2000, 2610, 2760, 56),
            ]:
                cv2.line(valid, (sx0, sy0), (sx1, sy1), 0, thickness=th)

        elif key == "i2051_f0195":
            # Foreground green wire-mesh gate + red wall bracket (bottom-left)
            draw_poly_zero(valid, [
                (410, 1315), (745, 1315), (755, 1455),
                (1580, H), (520, H), (410, 1525),
            ])
            # Outer railing, distant red shed roof, Zaan water & sky to the right
            draw_poly_zero(valid, [
                (1855, 0), (W, 0), (W, H), (3440, H),
                (2930, 1275), (2050, 1085), (1855, 1020),
            ])
            # Left edge wire mesh & sail blade peeking past thatch top-right
            draw_poly_zero(valid, [(1340, 0), (1860, 0), (1860, 1020), (1650, 720)])

        elif key == "i2042_f0093":
            # Tail pole, winding wheel & visitors standing behind tail
            draw_poly_zero(valid, [
                (1400, 0), (2755, 0), (2755, 1740), (1950, 1740),
                (1720, 1240), (1700, 810), (1390, 210),
            ])
            # Diagonal mooring rope across weeg & thatch (generous ribbon)
            cv2.line(valid, (0, 1340), (2160, 610), 0, thickness=140)
            # Visitor's phone & hand bottom-left
            draw_rect_zero(valid, 0, 1490, 310, 1980)
            # Outer railing + Zaan water right side
            draw_poly_zero(valid, [
                (2750, 0), (W, 0), (W, H), (3260, H),
                (2770, 1275), (2745, 1180),
            ])

        # Build extra wet-glare-free mask for stage-deck (reject only harsh specular white sky reflections on wet planks)
        deck_valid = valid.copy()
        if key in ("i2051_f0195", "i2042_f0093"):
            rgb = bgr[:, :, ::-1].astype(np.float32) / 255.0
            luma = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
            chroma = rgb.max(axis=-1) - rgb.min(axis=-1)
            glare = (luma > 0.62) & (chroma < 0.05)
            glare = cv2.dilate(glare.astype(np.uint8), np.ones((5, 5), np.uint8), iterations=1) > 0
            deck_valid[glare] = 0

        np.save(MASK_DIR / f"{key}_valid.npy", valid > 0)
        np.save(MASK_DIR / f"{key}_deck_valid.npy", deck_valid > 0)

        # Save visual audit overlay (red tint = masked out, clean = kept)
        viz = bgr.copy()
        masked = valid == 0
        viz[masked] = (viz[masked].astype(np.float32) * 0.45 + np.array([0, 0, 160], np.float32) * 0.55).astype(np.uint8)
        sc = 1024.0 / W
        viz_s = cv2.resize(viz, (1024, int(round(H * sc))), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(MASK_DIR / f"{key}_mask_viz.png"), viz_s)
        pct = 100.0 * float((valid > 0).mean())
        print(f"[mask] {key:12s}: {pct:5.1f}% valid ({W}x{H}) -> {MASK_DIR / f'{key}_mask_viz.png'}")


if __name__ == "__main__":
    main()

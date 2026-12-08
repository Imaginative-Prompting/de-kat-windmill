# python3 tools/proof-sheet.py <out-dir> : each proof (tools/proof.mjs) as one image: the frame | Cycles | the app (a live
# proof: the frame | the app without its dust | the app with it, the same instant).
# A proof with a face mask (tools/proof.mjs: a projected runner face, white where it shows) also gets the colour
# difference against the frame inside it: CIEDE2000 per pixel, the frame resized to the app's.
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw


def lab(rgb):
    """sRGB 8-bit (h, w, 3) → CIELAB (D65)."""
    c = rgb.astype(np.float64) / 255
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    xyz = c @ np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]]).T
    xyz /= np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def de2000(a, b):
    """CIEDE2000 between two (n, 3) Lab arrays (Sharma, Wu & Dalal 2005)."""
    L1, a1, b1 = a.T; L2, a2, b2 = b.T
    C1, C2 = np.hypot(a1, b1), np.hypot(a2, b2)
    Cm = (C1 + C2) / 2
    G = 0.5 * (1 - np.sqrt(Cm ** 7 / (Cm ** 7 + 25.0 ** 7)))
    a1p, a2p = (1 + G) * a1, (1 + G) * a2
    C1p, C2p = np.hypot(a1p, b1), np.hypot(a2p, b2)
    h1p, h2p = np.degrees(np.arctan2(b1, a1p)) % 360, np.degrees(np.arctan2(b2, a2p)) % 360
    dLp, dCp = L2 - L1, C2p - C1p
    dh = h2p - h1p
    dh = np.where(C1p * C2p == 0, 0, np.where(dh > 180, dh - 360, np.where(dh < -180, dh + 360, dh)))
    dHp = 2 * np.sqrt(C1p * C2p) * np.sin(np.radians(dh / 2))
    Lpm, Cpm = (L1 + L2) / 2, (C1p + C2p) / 2
    hs = h1p + h2p
    hpm = np.where(C1p * C2p == 0, hs, np.where(np.abs(h1p - h2p) <= 180, hs / 2, np.where(hs < 360, (hs + 360) / 2, (hs - 360) / 2)))
    T = 1 - 0.17 * np.cos(np.radians(hpm - 30)) + 0.24 * np.cos(np.radians(2 * hpm)) + 0.32 * np.cos(np.radians(3 * hpm + 6)) - 0.20 * np.cos(np.radians(4 * hpm - 63))
    SL = 1 + 0.015 * (Lpm - 50) ** 2 / np.sqrt(20 + (Lpm - 50) ** 2)
    SC, SH = 1 + 0.045 * Cpm, 1 + 0.015 * Cpm * T
    RT = -2 * np.sqrt(Cpm ** 7 / (Cpm ** 7 + 25.0 ** 7)) * np.sin(np.radians(60 * np.exp(-(((hpm - 275) / 25) ** 2))))
    return np.sqrt((dLp / SL) ** 2 + (dCp / SC) ** 2 + (dHp / SH) ** 2 + RT * (dCp / SC) * (dHp / SH))


def face_delta(p):
    """The app's face against the frame, inside the mask: mean and median ΔE00, how many pixels, and how red."""
    app = Image.open(p["app"]).convert("RGB")
    his = np.asarray(Image.open(p["frame"]).convert("RGB").resize(app.size, Image.LANCZOS))
    mask = np.asarray(Image.open(p["faceMask"]).convert("L").resize(app.size, Image.NEAREST)) > 128
    a = np.asarray(app)
    lh, la = lab(his[mask]), lab(a[mask])
    d = de2000(lh, la)
    red = lambda px: float(np.mean((px[:, 0].astype(int) - px[:, 1:].astype(int).max(1)) > 40))  # share of clearly red pixels
    # Mean L*, a*, b* of each: is the gap lightness (L*) or colour (a*, b*)?
    mean_lab = lambda x: [round(float(v), 1) for v in x.mean(0)]
    return {"face": p["face"], "pixels": int(mask.sum()), "de00_mean": round(float(d.mean()), 2), "de00_median": round(float(np.median(d)), 2),
            "red_share_his": round(red(his[mask]), 4), "red_share_app": round(red(a[mask]), 4),
            "lab_his": mean_lab(lh), "lab_app": mean_lab(la)}


def region_stats(p, name, mask_file):
    """The frame against the app inside a region (eroded by ~2% of the width, so the solve's misalignment doesn't bring
    in the shore or the mill): luma (Rec. 709, 8-bit sRGB) percentiles and mean Lab."""
    from PIL import ImageFilter
    app_im = Image.open(p["app"]).convert("RGB")
    his = np.asarray(Image.open(p["frame"]).convert("RGB").resize(app_im.size, Image.LANCZOS))
    k = max(3, (round(app_im.width * 0.02) // 2) * 2 + 1)
    m = Image.open(mask_file).convert("L").resize(app_im.size, Image.NEAREST).point(lambda v: 255 if v > 128 else 0).filter(ImageFilter.MinFilter(k))
    mask = np.asarray(m) > 128
    a = np.asarray(app_im)
    # Under 500 px the eroded region is a few slivers (2051's rails: 63 px), not a measure.
    if mask.sum() < 500:
        return {"region": name, "pixels": int(mask.sum())}
    luma = lambda px: px[:, 0] * 0.2126 + px[:, 1] * 0.7152 + px[:, 2] * 0.0722
    pct = lambda v: [round(float(np.percentile(v, q)), 1) for q in (10, 50, 90)]
    mean_lab = lambda x: [round(float(v), 1) for v in lab(x).mean(0)]
    return {"region": name, "pixels": int(mask.sum()), "luma_p10_p50_p90_his": pct(luma(his[mask])), "luma_p10_p50_p90_app": pct(luma(a[mask])),
            "lab_his": mean_lab(his[mask]), "lab_app": mean_lab(a[mask])}


def thin_stats(p, name, mask_file):
    """A thin region (the sails' lattice and cloth), where a 2% erosion leaves almost nothing (2065's sails: 73 px of
    30,300). The mask grows by ~3% of the width instead (the solve's misalignment), and the region is what is darker than
    0.6 of the bright p90 (the sky between the bars) inside it: in the frame within the grown mask, in the app within its
    own mask. Its median, and that median over the sky's p90 (how dark it reads against the sky)."""
    from PIL import ImageFilter
    app_im = Image.open(p["app"]).convert("RGB")
    k = (round(app_im.width * 0.03) // 2) * 2 + 1
    m = Image.open(mask_file).convert("L").resize(app_im.size, Image.NEAREST).point(lambda v: 255 if v > 128 else 0)
    own, grown = np.asarray(m) > 128, np.asarray(m.filter(ImageFilter.MaxFilter(k))) > 128
    luma = lambda im: np.asarray(im, dtype=float) @ np.array([0.2126, 0.7152, 0.0722])
    his, a = luma(Image.open(p["frame"]).convert("RGB").resize(app_im.size, Image.LANCZOS)), luma(app_im)
    sky_his, sky_app = float(np.percentile(his[grown], 90)), float(np.percentile(a[grown], 90))
    hs, ap = his[grown & (his < 0.6 * sky_his)], a[own & (a < 0.6 * sky_app)]
    if len(hs) < 50 or len(ap) < 50:
        return {"region": name, "pixels": int(len(ap))}
    pct = lambda v: [round(float(np.percentile(v, q)), 1) for q in (10, 50, 90)]
    return {"region": name, "method": "thin: grown 3%, darker than 0.6 x sky p90", "pixels": int(len(ap)), "pixels_his": int(len(hs)),
            "luma_p10_p50_p90_his": pct(hs), "luma_p10_p50_p90_app": pct(ap),
            "against_sky_his": round(float(np.percentile(hs, 50)) / sky_his, 2), "against_sky_app": round(float(np.percentile(ap, 50)) / sky_app, 2)}


THIN = {"sails"}
out = Path(sys.argv[1])
# The bake each proof is lit by: bake-static's per-area report (units baked, left lit live, worst surface distance) and
# when the area's bake was made (its GLB's time), so a sheet says whether it shows the current model's light.
app = Path(__file__).resolve().parent.parent
def bake_of(area, served=None):
    """The bake an area showed. With `served` (proof.mjs: the build's lightmap time and static GLB hash), bake-static's
    report in the source describes it only if that GLB is byte-identical to the source's; otherwise the label says so."""
    import hashlib, time
    r = app / "public" / "models" / "bake" / f"{area}.report.json"
    if not area or not r.exists():
        return ""
    d = json.loads(r.read_text())
    report = f"{len(d['kept'])} baked, {len(d['left'])} lit live, worst {d['worstMm']} mm"
    if served:
        when = time.strftime("%d %b %H:%M", time.localtime(served["lightmapAt"] / 1000))
        src = app / "public" / "models" / "bake" / f"{area}.static.glb"
        same = src.exists() and hashlib.sha256(src.read_bytes()).hexdigest() == served["staticSha"]
        return f"{area}: {report if same else 'bake-static report is for another build'}, baked {when}"
    glbs = list((app / "public" / "bake" / area).glob("mill-*.glb"))
    when = time.strftime("%d %b %H:%M", time.localtime(glbs[0].stat().st_mtime)) if glbs else "?"
    return f"{area}: {report}, baked {when} (source)"
areas = ["runners-n", "drive-floor", "ground-floor-rest", "stage-exterior", "upper-cap"]
print("bakes in the source: " + " | ".join(bake_of(a) for a in areas))
for p in json.loads((out / "proof.json").read_text()):
    h = 540
    tiles = []
    notes = []  # the region numbers, a line each in a band under the tiles
    if p.get("nodust"):
        # A live proof (the simulation running): the same instant without and with the runners' dust.
        d = p.get("dust") or {}
        kg = sum(d.get("kgPerSecond") or [0])
        trio = (("the frame", p["frame"]), ("app, dust hidden", p["nodust"]),
                (f"app, dust: {d.get('alive', 0)} puffs from {kg * 1e6:.1f} mg/s ({p['tier']}; {bake_of(p['lit'], p.get('bake')) or p['lit']})", p["app"]))
    else:
        app_label = f"app ({p['tier']}; {bake_of(p['lit'], p.get('bake')) or 'lit: ' + str(p['lit'])})"
        if p.get("faceMask") and Path(p["faceMask"]).exists():
            fd = face_delta(p)
            (out / f"{p['id']}-face.json").write_text(json.dumps(fd, indent=1) + "\n")
            print(f"{p['id']} {fd['face']} face: dE00 mean {fd['de00_mean']}, median {fd['de00_median']} over {fd['pixels']} px; red {fd['red_share_app']:.1%} (footage {fd['red_share_his']:.1%})")
            notes.append(f"{fd['face']} face: dE00 mean {fd['de00_mean']}, median {fd['de00_median']}; red {fd['red_share_app']:.1%} (footage {fd['red_share_his']:.1%})  ({fd['pixels']} px)")
        # A view with no Cycles render (2058): the frame and the app only.
        for name, mf in (p.get("regions") or {}).items():
            if not Path(mf).exists():
                continue
            st = (thin_stats if name in THIN else region_stats)(p, name, mf)
            (out / f"{p['id']}-{name}.json").write_text(json.dumps(st, indent=1) + "\n")
            if "luma_p10_p50_p90_app" not in st:
                notes.append(f"{name}: too few pixels ({st['pixels']} px)")
                continue
            ha, aa = st["luma_p10_p50_p90_his"], st["luma_p10_p50_p90_app"]
            if "against_sky_app" in st:
                print(f"{p['id']} {name}: luma p10/p50/p90 footage {ha} app {aa}; against the sky footage {st['against_sky_his']} app {st['against_sky_app']} ({st['pixels']} px, footage {st['pixels_his']}; {st['method']})")
                notes.append(f"{name}: luma p50 {aa[1]} (footage {ha[1]}); against the sky {st['against_sky_app']} (footage {st['against_sky_his']})  ({st['pixels']} px, darker than the sky)")
            else:
                print(f"{p['id']} {name}: luma p10/p50/p90 footage {ha} app {aa}; Lab footage {st['lab_his']} app {st['lab_app']} ({st['pixels']} px)")
                notes.append(f"{name}: luma p10 {aa[0]} (footage {ha[0]}), p50 {aa[1]} (footage {ha[1]}); Lab {st['lab_app']} (footage {st['lab_his']})  ({st['pixels']} px)")
        # What in this view is the camera's, not the model's (proof.mjs's note), wrapped to the band.
        if p.get("note"):
            import textwrap
            notes.extend("note: " + l if i == 0 else "      " + l for i, l in enumerate(textwrap.wrap(p["note"], 190)))
        # What fills the view (proof.mjs's census): the largest materials, for the gap lists.
        if p.get("census") and Path(p["census"]).exists():
            c = json.loads(Path(p["census"]).read_text())
            notes.append("fills: " + ", ".join(f"{n} {v:.0%}" for n, v in c["materials"][:6]) + f"; nothing drawn {c['nothing']:.0%}, edges {c['edges']:.0%}")
        trio = ((p.get("frameLabel", "the frame"), p["frame"]),) + ((("Cycles (the bake)", p["cycles"]),) if p.get("cycles") else ()) + ((app_label, p["app"]),)
    for label, f in trio:
        if not Path(f).exists():
            im = Image.new("RGB", (int(h * 16 / 9), h), (40, 40, 40)); label += " (missing)"
        else:
            im = Image.open(f).convert("RGB")
            im = im.resize((round(im.width * h / im.height), h))
        d = ImageDraw.Draw(im); d.rectangle((0, 0, 9 * len(label) + 16, 26), fill=(0, 0, 0)); d.text((8, 7), label, fill=(255, 255, 255))
        tiles.append(im)
    band = 12 + 18 * len(notes) if notes else 0
    sheet = Image.new("RGB", (sum(t.width for t in tiles) + 20, h + band), (20, 20, 20))
    x = 0
    for t in tiles: sheet.paste(t, (x, 0)); x += t.width + 10
    d = ImageDraw.Draw(sheet)
    for i, n in enumerate(notes):
        d.text((8, h + 8 + 18 * i), n, fill=(255, 255, 255))
    sheet.save(out / f"{p['id']}-sheet.png")
    print(out / f"{p['id']}-sheet.png")

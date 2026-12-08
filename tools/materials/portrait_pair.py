"""Compare two app/tools/proof.mjs --phone-portrait runs with the solved source crop."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps


def proof_rows(path):
    rows = {}
    for row in json.loads((path / "proof.json").read_text()):
        key = row["id"]
        if key in rows:
            raise ValueError(f"{path}: duplicate camera {key}; both rows write {row['app']}. "
                             f"First solve: {rows[key].get('note')}; second solve: {row.get('note')}")
        rows[key] = row
    return rows


def field_diffs(before, after, field):
    if isinstance(before, dict) and isinstance(after, dict):
        return [item for key in sorted(before.keys() | after.keys())
                for item in field_diffs(before.get(key), after.get(key), f"{field}.{key}")]
    return [] if before == after else [f"{field}: {before!r} -> {after!r}"]


def compare_capture(old, row, locked_light):
    key = row["id"]
    if old["errors"] or row["errors"]:
        raise ValueError(f"{key} browser errors: before={old['errors']}, after={row['errors']}")
    diffs = field_diffs(old["posed"], row["posed"], "posed")
    captures = old.get("capture"), row.get("capture")
    if locked_light and not all(captures):
        raise ValueError(f"{key} missing held camera metadata for locked-light comparison")
    if all(captures):
        a, b = captures
        fields = ("solve", "pos", "ypr", "f_mm", "aspect", "capYawDeg")
        for name in fields:
            diffs += field_diffs(a.get(name), b.get(name), name)
        views = [("before/after", a["held"], b["held"], locked_light)]
        if "coatOff" in b:
            views.append(("wet/coat-off", b["held"], b["coatOff"], True))
        for label, left, right, light in views:
            keys = ("position", "quaternion", "projection", "rigAngles", "bearing")
            if light:
                keys += ("eyeRoom", "eyeTint")
            context = f"{label} rendered frames {left['frame']}/{right['frame']}"
            for name in keys:
                diffs += field_diffs(left[name], right[name], f"{context}.{name}")
    if diffs:
        raise ValueError(f"{key} mismatched capture fields: " + "; ".join(diffs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--locked-light", action="store_true", help="Require identical held eye room and exposure")
    args = parser.parse_args()
    before, after = proof_rows(args.before), proof_rows(args.after)
    out = args.after / "comparisons"
    out.mkdir(exist_ok=True)
    metrics = {}
    for key, row in after.items():
        old = before[key]
        compare_capture(old, row, args.locked_light)
        images = [Image.open(v["app"]).convert("RGB") for v in (old, row)]
        if any(im.size != (1170,2532) for im in images):
            raise ValueError(f"{key} is not 390 × 844 @3x")
        original = ImageOps.exif_transpose(Image.open(row["frame"])).convert("RGB")
        photo = ImageOps.fit(original, images[0].size, method=Image.Resampling.LANCZOS)
        names = ["Footage", "Before", "After"]
        sheet = Image.new("RGB", (390*3,844+54), "#212121")
        draw = ImageDraw.Draw(sheet)
        for i, (im, label) in enumerate(zip([photo,*images],names)):
            sheet.paste(im.resize((390,844),Image.Resampling.LANCZOS),(390*i,30))
            draw.text((390*i+8,8), label, fill="white", font_size=15)
        draw.text((8,878),f"{key}   ·   same solved eye and vertical field of view   ·   quiet WebKit 390 × 844 @3x",fill="white",font_size=13)
        sheet.save(out/f"{key}.jpg",quality=95)
        a,b = [np.asarray(im).astype(np.int16) for im in images]
        ref = np.asarray(photo).astype(np.int16)
        changed = np.max(np.abs(a-b),axis=2)
        data = {"changed_rgb_gt3_pct": round(float(np.mean(changed>3))*100,2)}
        for surface, mask_path in row.get("regions",{}).items():
            mask = Image.open(mask_path).convert("L").resize(photo.size,Image.Resampling.NEAREST)
            selected = np.asarray(mask) > 128
            if selected.sum() < 256: continue
            data[surface] = {"pixels": int(selected.sum()), "median_srgb_photo_before_after":
                [np.median(arr[selected],axis=0).astype(int).tolist() for arr in (ref,a,b)]}
        # Fixed portrait regions inside the same material on BOTH images. Record
        # the distribution as well as the median: blurred reeds lose their dark
        # cavities and pale tips even when the median is right.
        patches = {
            "st-2046-thatch": {"green-net": (.30,.22,.80,.43), "bare-reed": (.46,.008,.86,.04),
                               "north-board-face": (.36,.652,.42,.679)},
            "2052-t25": {"wire-over-straw": (.22,.035,.78,.22),
                         "west-board-face": (.46,.47,.55,.50)},
            "st-2051-cap": {"bare-reed": (.10,.59,.38,.76),
                            "cap-roll-above-paint": (85/390,183/844,97/390,187/844)},
        }
        for name,(x0,y0,x1,y1) in patches.get(key, {}).items():
            sy = slice(round(y0*a.shape[0]),round(y1*a.shape[0]))
            sx = slice(round(x0*a.shape[1]),round(x1*a.shape[1]))
            data[name] = {label: np.percentile(im[sy,sx],(10,50,90),axis=(0,1)).round().astype(int).tolist()
                          for label,im in zip(("photo","before","after"),(ref,a,b))}
        metrics[key] = data
    (out/"metrics.json").write_text(json.dumps(metrics,indent=2)+"\n")


if __name__ == "__main__":
    main()

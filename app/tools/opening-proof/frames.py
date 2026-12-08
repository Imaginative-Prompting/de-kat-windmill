"""Compare decoded RGB pixels at native resolution and at the phone's CSS size."""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

folder = Path(sys.argv[1])
images = {name: Image.open(folder / f"{name}-native.png").convert("RGB")
          for name in ("first", "final", "reference", "repeat")}
if len({im.size for im in images.values()}) != 1:
    raise ValueError("Frame sizes differ")

def diff(a, b):
    errors = np.abs(np.asarray(a).astype(np.int16) - np.asarray(b)).max(axis=2)
    return {"p99": int(np.quantile(errors, .99, method="higher")),
            "max": int(errors.max()), "mean": round(float(errors.mean()), 3),
            "over8Percent": round(100 * float((errors > 8).mean()), 3)}

def metrics(frames):
    return {key: diff(frames[a], frames[b]) for key, a, b in (
        ("firstVsFinal", "first", "final"), ("endVsCanonical", "final", "reference"),
        ("canonicalRepeat", "reference", "repeat"))}

small = {key: im.resize((390, 844), Image.Resampling.LANCZOS) for key, im in images.items()}
for key in ("first", "final"):
    small[key].save(folder / f"{key}.png")
print(json.dumps({"native": metrics(images), "phone": metrics(small),
                  "phoneLowFrequency": diff(small["first"].filter(ImageFilter.GaussianBlur(2)),
                                            small["final"].filter(ImageFilter.GaussianBlur(2))) }))

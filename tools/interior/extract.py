"""Extract native 4K frames of one of the clips by zero-based presentation ordinal (decode order sorted by PTS, as
tools/track/decode.py names them). usage: python extract.py <clip> <out-dir> <a-b[:step]|n> ...
Reads data/capture-2026-11-30/IMG_<clip>.mov sequentially (no seeking: exact ordinals); writes f<NNNNNN>.jpg (q95)."""
import sys
from pathlib import Path
import cv2

ROOT = Path(__file__).resolve().parents[2]
MAIN = ROOT   # data/ (the footage) and local/ are this checkout's
clip, out = sys.argv[1], Path(sys.argv[2])
want = set()
for spec in sys.argv[3:]:
    rng, _, step = spec.partition(":")
    a, _, b = rng.partition("-")
    want.update(range(int(a), int(b or a) + 1, int(step or 1)))
out.mkdir(parents=True, exist_ok=True)
cap = cv2.VideoCapture(str(MAIN / f"data/capture-2026-11-30/IMG_{clip}.mov"), cv2.CAP_FFMPEG)
last, i, n = max(want), 0, 0
while i <= last:
    ok, img = cap.read()
    if not ok:
        raise SystemExit(f"decode ended at {i}")
    if i in want and not (out / f"f{i:06d}.jpg").exists():
        assert img.shape[:2] == (2160, 3840), img.shape
        cv2.imwrite(str(out / f"f{i:06d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95]); n += 1
    i += 1
print(f"wrote {n} frames to {out}")

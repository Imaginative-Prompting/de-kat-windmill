"""Walk 2 (IMG_2053) in the ground-floor work's tools: where recon's converter is, and the raw inputs every measurement reads.

The one converter is recon's tools/recon/truemetres.py (the review, 7 Dec): IMPORTED, never copied. It is taken from this
checkout if it is there, else from the main checkout (a worktree's git common dir).

Measurements are made and stored RAW, in walk 2's own coordinates (the frame of local/track/2053/release-current: X east, Y north,
Z up, metres of walk 2), and converted only at export (export_measured.py) with walk2_place / walk2_az / W2_K."""
import importlib.util
import sys
from pathlib import Path

LANE = Path(__file__).resolve().parents[2]

def _main_checkout(here):
    """The main checkout, whose local/ every worktree shares: git's common dir's parent; a plain clone is its own."""
    import subprocess
    try:
        common = subprocess.run(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"], cwd=here,
                                capture_output=True, text=True, check=True).stdout.strip()
        return Path(common).parent
    except (OSError, subprocess.CalledProcessError):
        return here

MAIN = LANE if (LANE / "data").exists() else _main_checkout(LANE)


def _truemetres():
    roots = [LANE, MAIN]
    path = next((r / "tools/recon/truemetres.py" for r in roots if (r / "tools/recon/truemetres.py").is_file()), None)
    if path is None:
        raise SystemExit(f"tools/recon/truemetres.py not found under {' or '.join(map(str, roots))}")
    sys.path.insert(0, str(path.parent))                     # its own helpers (plyio, fit)
    try:
        spec = importlib.util.spec_from_file_location("windmill_truemetres", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(str(path.parent))
    return mod


TM = _truemetres()

CAMERAS = MAIN / "local/track/2053/cameras.json"            # walk 2's release solve (raw walk frame; the reliable frames)
CLOUD = MAIN / "local/recon/2053-ground/points-2053.ply"    # recon's dense stereo of walk 2, raw walk frame
FRAMES = MAIN / "local/ground-r13/f4k-2053"                 # the native 3840 x 2160 frames by zero-based ordinal
REVIEW = MAIN / "review/ground-r13"
LOCAL = MAIN / "local/ground-r13/56"


def read_ply(path):
    sys.path.insert(0, str(Path(TM.__file__).parent))
    try:
        from plyio import read_ply as _read
    finally:
        sys.path.pop(0)
    return _read(path)


def floor_walk(x, y):
    """Recon's fit of walk 2's ground floor in raw walk coordinates (heights are taken above it)."""
    a, b, c = TM.W2_FLOOR
    return a + b * x + c * y

"""Median depth of a trained splat, on the CPU: where the opacity built up along the pixel's ray first reaches one half.

  splat_median.py <splat.ply> <cameras.json> <out job dir> [--prefix depth-] [--width 480] [--views a,b]

gsplat's expected depth is an alpha-weighted mean, pulled toward the camera by translucent splats (here a median 6 cm);
the median does not move with them. The built-up opacity at a depth is 1 - prod(1 - alpha_i * G_i) over the splats in
front, whatever their order, so splats are taken in 400 depth slices, nearest first. The same slices give the expected
depth too, which must match gsplat's render of the same view: that is the check on this renderer.
Writes <out>/in/cameras.json (the views at the asked width) and <out>/out/renders/<name>.npz: depth (median, m along the
optical axis; 0 where opacity never reaches one half), expected (m), alpha (uint8).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from splat_render import read_ply

RADII = np.array([1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192])
SLICES = 400


def load(path):
    d = read_ply(path)
    C = np.stack([d["x"], d["y"], d["z"]], 1).astype(np.float64)
    op = 1.0 / (1.0 + np.exp(-np.asarray(d["opacity"], np.float64)))
    s = np.exp(np.stack([d["scale_0"], d["scale_1"], d["scale_2"]], 1).astype(np.float64))
    q = np.stack([d["rot_0"], d["rot_1"], d["rot_2"], d["rot_3"]], 1).astype(np.float64)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    R = np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                  2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                  2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1).reshape(-1, 3, 3)
    M = R * s[:, None, :]                                       # columns: the splat's axes times their size
    keep = op > 0.005
    return C[keep], op[keep], M[keep]


def render(C, op, M, view, width):
    V = np.array(view["viewmat"], float)
    K = np.array(view["K"], float)
    k = width / view["width"]
    W, H = width, int(round(view["height"] * k))
    fx, fy, cx, cy = K[0, 0] * k, K[1, 1] * H / view["height"], K[0, 2] * k, K[1, 2] * H / view["height"]
    X = C @ V[:3, :3].T + V[:3, 3]
    # gsplat's cull, found by matching its expected depth: in front, and centred within twice the view's half angle (splats
    # by the camera's own plane would otherwise cover the whole image)
    cone = (np.abs(X[:, 0]) <= 2 * (W / 2 / fx) * X[:, 2]) & (np.abs(X[:, 1]) <= 2 * (H / 2 / fy) * X[:, 2])
    front = (X[:, 2] > 0.01) & cone
    z = X[front, 2]
    u = fx * X[front, 0] / z + cx
    v = fy * X[front, 1] / z + cy
    A = M[front]
    A = np.einsum("ij,njk->nik", V[:3, :3], A)                  # axes in the camera frame
    J0 = (fx / z)[:, None] * A[:, 0] - (fx * X[front, 0] / z ** 2)[:, None] * A[:, 2]
    J1 = (fy / z)[:, None] * A[:, 1] - (fy * X[front, 1] / z ** 2)[:, None] * A[:, 2]
    floor = 0.3 * k * k                                         # the rasteriser's 0.3 px^2 at the view's own size, scaled
    a = np.sum(J0 * J0, 1) + floor                              # 2-D covariance in pixels
    b = np.sum(J0 * J1, 1)
    c = np.sum(J1 * J1, 1) + floor
    big = np.sqrt((a + c) / 2 + np.sqrt(((a - c) / 2) ** 2 + b * b))     # largest sigma, px
    reach = 3.34 * big                                          # where alpha 1 falls below 1/255, the rasteriser's cut
    seen = (u + reach > 0) & (u - reach < W) & (v + reach > 0) & (v - reach < H)
    idx = np.nonzero(seen)[0]
    idx = idx[np.argsort(z[idx])]
    u, v, z, a, b, c, reach = u[idx], v[idx], z[idx], a[idx], b[idx], c[idx], reach[idx]
    alpha = op[front][idx]
    det = a * c - b * b
    ia, ib, ic = c / det, -b / det, a / det                     # inverse covariance
    cls = np.searchsorted(RADII, reach)                         # len(RADII): wider than that, evaluated on every pixel
    gx, gy = np.meshgrid(np.arange(W), np.arange(H))
    whole = np.stack([gx.ravel(), gy.ravel()], 1)
    logT = np.zeros(H * W)
    median = np.zeros(H * W)
    expected = np.zeros(H * W)
    edges = np.linspace(0, len(idx), SLICES + 1).astype(int)
    half = np.log(0.5)
    offsets = {r: np.stack(np.meshgrid(np.arange(-r, r + 1), np.arange(-r, r + 1)), -1).reshape(-1, 2) for r in RADII}
    for lo, hi in zip(edges[:-1], edges[1:]):
        if hi <= lo:
            continue
        add = np.zeros(H * W)
        addz = np.zeros(H * W)                                  # the same, weighted by depth: the slice's depth per pixel
        for k_ in np.unique(cls[lo:hi]):
            members = lo + np.nonzero(cls[lo:hi] == k_)[0]
            off = offsets[RADII[k_]] if k_ < len(RADII) else whole
            step = max(1, 1_500_000 // len(off))
            for s in range(0, len(members), step):
                m = members[s:s + step]
                at = (np.floor(u[m]), np.floor(v[m])) if k_ < len(RADII) else (np.zeros(len(m)), np.zeros(len(m)))
                px = at[0][:, None] + off[None, :, 0]
                py = at[1][:, None] + off[None, :, 1]
                dx = px + 0.5 - u[m][:, None]
                dy = py + 0.5 - v[m][:, None]
                q = ia[m][:, None] * dx * dx + 2 * ib[m][:, None] * dx * dy + ic[m][:, None] * dy * dy
                w = alpha[m][:, None] * np.exp(-0.5 * q)
                ok = (px >= 0) & (px < W) & (py >= 0) & (py < H) & (w >= 1 / 255)
                if ok.any():
                    flat = (py[ok] * W + px[ok]).astype(np.int64)
                    l = np.log1p(-np.minimum(w[ok], 0.999))
                    add += np.bincount(flat, weights=l, minlength=H * W)
                    addz += np.bincount(flat, weights=l * np.broadcast_to(z[m][:, None], ok.shape)[ok], minlength=H * W)
        zs = np.divide(addz, add, out=np.zeros(H * W), where=add < 0)
        new = logT + add
        expected += (np.exp(logT) - np.exp(new)) * zs
        crossed = (median == 0) & (new <= half) & (logT > half)
        median[crossed] = zs[crossed]
        logT = new
    total = 1 - np.exp(logT)
    expected = np.where(total > 1e-3, expected / np.maximum(total, 1e-3), 0)
    return (median.reshape(H, W).astype(np.float32), expected.reshape(H, W).astype(np.float32),
            np.round(np.clip(total, 0, 1) * 255).astype(np.uint8).reshape(H, W), (W, H, fx, fy, cx, cy))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ply")
    ap.add_argument("cameras")
    ap.add_argument("out")
    ap.add_argument("--prefix", default="depth-")
    ap.add_argument("--width", type=int, default=480)
    ap.add_argument("--views", help="names, instead of --prefix")
    a = ap.parse_args()
    C, op, M = load(a.ply)
    views = json.loads(Path(a.cameras).read_text())["views"]
    wanted = a.views.split(",") if a.views else None
    out = Path(a.out)
    (out / "in").mkdir(parents=True, exist_ok=True)
    (out / "out" / "renders").mkdir(parents=True, exist_ok=True)
    done = []
    t0 = time.time()
    for view in views:
        if wanted and view["name"] not in wanted or not wanted and not view["name"].startswith(a.prefix):
            continue
        depth, expected, alpha, (W, H, fx, fy, cx, cy) = render(C, op, M, view, a.width)
        np.savez_compressed(out / "out" / "renders" / f"{view['name']}.npz", depth=depth, expected=expected, alpha=alpha)
        done.append(dict(view, width=W, height=H, K=[[fx, 0, cx], [0, fy, cy], [0, 0, 1]]))
        print(f"{view['name']} ({time.time() - t0:.0f} s)", flush=True)
    (out / "in" / "cameras.json").write_text(json.dumps(dict(views=done)))
    print(f"{len(done)} views in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()

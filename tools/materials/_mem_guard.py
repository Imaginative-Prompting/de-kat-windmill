#!/usr/bin/env python3
"""Shared memory, array-shape, and worker/thread budget guard for tools/materials/*.py.

Background (docs/RULES.md, 2 Dec 2026):
  - An accidental 4D NumPy broadcast in recolor_wp21_img2053.py (`size=(16, 1)` + `[..., None]`
    -> `(2048, 2048, 2048, 3)` float32 = 96.00 GiB) triggered macOS out-of-application-memory.
  - Uncapped `basisu` subprocesses (and multi-worker pools spawning uncapped `basisu`) can fan out
    to 24-256 threads and gigabytes of concurrent encoder state.
  - Preloading 4-9 full-res 4K/5.7K frames or 7 float32 2K textures simultaneously wastes 0.5-1.5 GiB.

Every materials script imports this module to enforce:
  1. Stated peak-RSS budget (default 1536 MiB; 256-1024 MiB for lighter scripts), logged at exit
     via `resource.getrusage(RUSAGE_SELF / RUSAGE_CHILDREN)`.
  2. Strict `float32` / `uint8` image loading inside `with Image.open(...)` context managers.
  3. Single-frame streaming (`SingleFrameCache`, maxsize=1) so at most ONE full-res footage frame
     lives in RAM at any time.
  4. Shape-checked broadcasting (`assert_image_array`, `safe_scale_rgb`) that fails fast in
     microseconds if a broadcast would exceed 3D or 128 MiB.
  5. Bounded `basisu` threads (`-max_threads <= 4`, or `<= 2` per worker when `workers=2`) and
     bounded worker pools (`MAX_POOL_WORKERS = 2`).
"""

from __future__ import annotations

import atexit
import gc
import os
import resource
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

PEAK_RSS_BUDGET_MB: int = 1536
MAX_POOL_WORKERS: int = 2
BASISU_MAX_THREADS: int = max(1, min(4, int(os.environ.get("WINDMILL_BASISU_THREADS", "4"))))

_REGISTERED_BUDGETS: set[str] = set()


def _rss_mib(who: int) -> float:
    raw = resource.getrusage(who).ru_maxrss
    # macOS reports ru_maxrss in bytes; Linux reports kilobytes.
    if sys.platform == "darwin":
        return raw / (1024.0 * 1024.0)
    return raw / 1024.0


def enable_budget(name: str, budget_mb: int = PEAK_RSS_BUDGET_MB) -> None:
    """Register an atexit peak-RSS report against the script's stated memory budget."""
    if name in _REGISTERED_BUDGETS:
        return
    _REGISTERED_BUDGETS.add(name)

    def _report() -> None:
        self_mb = _rss_mib(resource.RUSAGE_SELF)
        child_mb = _rss_mib(resource.RUSAGE_CHILDREN)
        peak_mb = max(self_mb, child_mb)
        status = "OK" if peak_mb <= budget_mb else "EXCEEDED"
        print(
            f"[mem-guard] {name}: peak_rss={peak_mb:.1f} MiB "
            f"(self={self_mb:.1f}, child={child_mb:.1f}) / budget={budget_mb} MiB [{status}]",
            file=sys.stderr,
        )

    atexit.register(_report)


def cap_workers(requested: int, ceiling: int = MAX_POOL_WORKERS) -> int:
    """Clamp worker-pool concurrency to [1, ceiling] so total basisu threads stay <= 4."""
    return max(1, min(int(requested), int(ceiling)))


def basisu_threads_for_workers(workers: int) -> int:
    """Divide the global 4-thread basisu budget across `workers` concurrent encoders."""
    w = max(1, int(workers))
    return max(1, BASISU_MAX_THREADS // w)


def run_basisu(
    cmd: list[str],
    *,
    max_threads: int | None = None,
    check: bool = True,
    stdout: Any = subprocess.DEVNULL,
    stderr: Any = subprocess.PIPE,
) -> subprocess.CompletedProcess[bytes]:
    """Run `basisu` with an explicit `-max_threads` cap on every non-validate invocation."""
    full_cmd = list(cmd)
    is_validate = "-validate" in full_cmd
    if not is_validate and "-max_threads" not in full_cmd and "-no_multithreading" not in full_cmd:
        t = BASISU_MAX_THREADS if max_threads is None else max(1, min(4, int(max_threads)))
        # Insert right after executable name
        full_cmd = [full_cmd[0], "-max_threads", str(t), *full_cmd[1:]]
    return subprocess.run(full_cmd, check=check, stdout=stdout, stderr=stderr)


def assert_image_array(
    arr: np.ndarray,
    *,
    name: str = "array",
    max_ndim: int = 3,
    max_mb: float = 128.0,
    allow_float64: bool = False,
) -> np.ndarray:
    """Fail fast if an array accidentally broadcasts past 3D, uses float64, or exceeds max_mb."""
    if arr.ndim > max_ndim:
        raise ValueError(f"[mem-guard] {name}: ndim={arr.ndim} > {max_ndim} (shape={arr.shape})")
    if not allow_float64 and arr.dtype == np.float64:
        raise ValueError(f"[mem-guard] {name}: unexpected float64 image array (shape={arr.shape})")
    mb = arr.nbytes / (1024.0 * 1024.0)
    if mb > max_mb:
        raise ValueError(f"[mem-guard] {name}: size {mb:.1f} MiB exceeds guard {max_mb:.1f} MiB (shape={arr.shape})")
    return arr


def safe_scale_rgb(rgb_hw3: np.ndarray, scale_hw: np.ndarray, *, name: str = "scale_rgb") -> np.ndarray:
    """Multiply (H, W, 3) float32 image by a strictly 2D (H, W) scalar map — prevents 4D broadcast OOMs."""
    if rgb_hw3.ndim != 3 or rgb_hw3.shape[2] not in (3, 4):
        raise ValueError(f"[mem-guard] {name}: expected (H,W,3|4) RGB array, got {rgb_hw3.shape}")
    if scale_hw.ndim != 2 or scale_hw.shape != rgb_hw3.shape[:2]:
        raise ValueError(
            f"[mem-guard] {name}: scale map must be 2D {rgb_hw3.shape[:2]}, got {scale_hw.shape}"
        )
    out = np.asarray(rgb_hw3, dtype=np.float32) * np.asarray(scale_hw, dtype=np.float32)[..., None]
    return assert_image_array(out, name=name)


def load_rgb_u8(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def load_rgb_f32(path: Path, size: tuple[int, int] | None = None) -> np.ndarray:
    with Image.open(path) as im:
        im_c = im.convert("RGB")
        if size is not None and im_c.size != size:
            im_c = im_c.resize(size, Image.Resampling.LANCZOS)
        return np.asarray(im_c, dtype=np.float32) / np.float32(255.0)


def load_rgba_f32(path: Path, size: tuple[int, int] | None = None) -> np.ndarray:
    with Image.open(path) as im:
        im_c = im.convert("RGBA")
        if size is not None and im_c.size != size:
            im_c = im_c.resize(size, Image.Resampling.LANCZOS)
        return np.asarray(im_c, dtype=np.float32) / np.float32(255.0)


def load_l_f32(path: Path, size: tuple[int, int] | None = None) -> np.ndarray:
    with Image.open(path) as im:
        im_c = im.convert("L")
        if size is not None and im_c.size != size:
            im_c = im_c.resize(size, Image.Resampling.LANCZOS)
        return np.asarray(im_c, dtype=np.float32) / np.float32(255.0)


class LazyFrame:
    """Array-like streaming proxy backed by a 1-slot SingleFrameCache.

    Supports `.shape` (header-only, zero pixel decode), slicing `frame[y0:y1, x0:x1]`,
    and `np.asarray(frame)` — while guaranteeing at most ONE full-res frame lives in RAM.
    """

    def __init__(self, path: Path, cache: "SingleFrameCache") -> None:
        self.path = Path(path)
        self._cache = cache
        self._shape: tuple[int, int, int] | None = None

    @property
    def shape(self) -> tuple[int, int, int]:
        if self._shape is None:
            with Image.open(self.path) as im:
                self._shape = (im.height, im.width, 3)
        return self._shape

    def __getitem__(self, key: Any) -> np.ndarray:
        return self._cache.get(self.path)[key].copy()

    def __array__(self, dtype: Any = None, copy: Any = None) -> np.ndarray:
        arr = self._cache.get(self.path)
        return np.asarray(arr, dtype=dtype) if dtype is not None else arr


class SingleFrameCache:
    """1-slot streaming frame loader: holds at most ONE decoded full-res image in RAM at any instant."""

    def __init__(self, as_float32: bool = False) -> None:
        self._path: Path | None = None
        self._arr: np.ndarray | None = None
        self._as_float32 = as_float32

    def lazy(self, path: Path) -> LazyFrame:
        return LazyFrame(path, self)

    def get(self, path: Path) -> np.ndarray:
        p = Path(path)
        if self._path == p and self._arr is not None:
            return self._arr
        # Evict previous frame before allocating the next one!
        self._arr = None
        self._path = None
        gc.collect()
        self._arr = load_rgb_f32(p) if self._as_float32 else load_rgb_u8(p)
        self._path = p
        return self._arr

    def clear(self) -> None:
        self._arr = None
        self._path = None
        gc.collect()


def release() -> None:
    """Explicit GC checkpoint between material/variant build stages."""
    gc.collect()


def srgb_to_lin_f32(x: np.ndarray) -> np.ndarray:
    """Strict float32 sRGB -> linear (never promotes to float64 via Python float constants)."""
    a = np.clip(np.asarray(x, dtype=np.float32), np.float32(0.0), np.float32(1.0))
    lo = a / np.float32(12.92)
    hi = np.power((a + np.float32(0.055)) / np.float32(1.055), np.float32(2.4), dtype=np.float32)
    return np.where(a <= np.float32(0.04045), lo, hi).astype(np.float32, copy=False)


def lin_to_srgb_f32(x: np.ndarray) -> np.ndarray:
    """Strict float32 linear -> sRGB (never promotes to float64 via Python float constants)."""
    a = np.clip(np.asarray(x, dtype=np.float32), np.float32(0.0), np.float32(1.0))
    lo = a * np.float32(12.92)
    hi = np.float32(1.055) * np.power(np.maximum(a, np.float32(1e-7)), np.float32(1.0 / 2.4), dtype=np.float32) - np.float32(0.055)
    return np.where(a <= np.float32(0.0031308), lo, hi).astype(np.float32, copy=False)

# WP-29 Phone Budget Gate (`tools/perf/`)

Owned by `the bake` (transferred from parked Codex worker on 30 Nov 2026).

## Usage

Run the performance gate through the Forge timing queue. From the load worktree use:

```bash
python3 ../../../pipelines/lyric-video/tools/gpu.py run --class stills --timing \
  --who the load work --label "windmill phone perf <name>" -- \
  node tools/perf/check.mjs <dist dir> [--label <name>] [--browsers webkit,chromium] [--budget tools/perf/budget.json]
```

Options:
- `--browsers webkit` — gated phone browser only (default `webkit,chromium` adds Chrome for Testing diagnostics: `performance.memory` JS heap + `EXT_disjoint_timer_query_webgl2` Metal GPU frame time).
- `--profile phone-slow` measures at 3 Mbit/s and 200 ms RTT. Each request incurs a round trip, and a new connection incurs another. `--rtt 150` reproduces the earlier calibration for the full ride.
- The release verdict includes all 12 public links, each in a cold WebKit context with the normal simulation, fully transparent overlay and a working drag. The five-second limit is strict. The 20 Mbit/s opening times remain available for comparison.
- `--public-openings-only` runs the 12 cold links. Add `--trace --opening-tracks water,runners-open,drive-loop` to measure through actual reveal, even after a deadline breach, and retain bytes per path including partial responses. This mode reports opening checks only.
- `--static-only` — run static rail frustum sampling + KTX2/lightmap/HDRI inventory without launching a browser.
- `--skip-report` — write `review/perf/<label>.json` and `review/perf/<label>.md` without overwriting `review/perf/report.md`.

## Phone budget ceilings (`tools/perf/budget.json`, decimal MB, inclusive)

| Per-phone metric | Inclusive ceiling |
| --- | ---: |
| Peak draw calls per frame (static + live WebKit) | 150 |
| Peak triangles in view (static + live WebKit) | 1,000,000 |
| Resident texture memory after full 12-track ride (incl. mips) | 250 MB |
| Finished public opening per cold track (WebKit 390×844 @3x, 3 Mbit/s, 200 ms) | < 5 s |
| Session total download after riding all 12 tracks (phone tier) | 60 MB |
| Per-track p95 raw rAF interval (WebKit 390×844 @3x) | 20 ms |

Exits `0` when all ceilings pass, `1` on any breach.

## Verified runs (30 Nov 2026)

1. **`local/release/current` (`firstlook-2-lab`) — PASS (exit 0)**
   - Report: `review/perf/report.md` (`review/perf/current.json`)
   - Peak draw calls: **134** `<= 150` (static 134, live WebKit 134)
   - Peak triangles: **29,981** `<= 1,000,000` (static 29,981, live WebKit 29,981)
   - Resident texture memory: **6.29 MB** `<= 250 MB` (staged `app/public/bake/` 4 areas = `0.77 MB` 1K KTX2 / `5.59 MB` ASTC VRAM, kept separate until shipped)
   - First cold download: **1.25 MB** `<= 60 MB` (6 HTTP responses)
   - Worst WebKit p95 rAF: **18.00 ms** `<= 20 ms` (`water`/`dyke`, `0/60` frames > 20 ms; actual framebuffer `780×1688`, DPR `3 → 2` capped by `scene.ts`; Chromium Metal GPU p95 `0.18–0.30 ms`, JS heap `8.03 MB`).

2. **`app/dist-check` (textured candidate with live shadows) — FAIL / BREACH (exit 1)**
   - JSON: `review/perf/dist-check.json`
   - **BREACH — Peak draw calls: 275 `> 150`** (static 136, live WebKit **275** — live directional shadow map in `environment.ts` doubles every draw call and renders all shadow casters every frame even on phone).
   - Peak triangles: **139,009** `<= 1,000,000` (static 69,551, live WebKit 139,009 — 2× from shadow pass).
   - Resident texture memory: **77.60 MB** `<= 250 MB` (45 material KTX2 on disk = `33.52 MB`, live WebKit walk 45 textures = `61.52 MB` incl. `48.93 MB` compressed ASTC + HDRI/PMREM + 1K shadow map).
   - First cold download: **34.39 MB** `<= 60 MB` (55 HTTP responses).
   - Worst WebKit p95 rAF: **19.00 ms** `<= 20 ms` (`tail`/`cap-orbit`; Chromium Metal GPU p95 `0.39–0.60 ms`, JS heap `66.53 MB`).
   - Disabling live shadows on phone (once WP-23 wires in WP-22 baked lightmaps + probes) will cut live draw calls in half (`~136 <= 150`) and return the release well inside budget.

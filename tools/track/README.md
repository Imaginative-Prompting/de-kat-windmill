# Full-rate camera tracking

Run the configured clip from the windmill project root.

```sh
nice -n 10 local/venv/bin/python tools/track/run.py 2053
nice -n 10 local/venv/bin/python tools/track/run.py 2052
```

The clip JSON beside the runner records its matching schedule, learned-feature budgets, motion intervals, physical surveys and output bins. The source is the original movie under `data/capture-2026-11-30/`. Each exposure keeps its zero-based presentation ordinal and exact PTS. The local environment uses pycolmap 4.2.1, OpenCV, NumPy, SciPy, Pillow and trimesh. The learned stages use the local HLoc and LightGlue checkouts under `local/track/vendor/`, the cached COLMAP 32K vocabulary and the RAFT checkpoint named in the configuration. Each GPU process runs under a short gpu.py ticket. Image decoding and reconstruction run on CPU.

Use `--from` and `--through` to rerun a stage against existing intermediate files. Use `--destination` to verify a candidate in a separate directory. The standard run exposes verified files through `local/track/<clip>/release-current`, with `cameras.json`, `keyframes.json`, `points.ply` and `report.json` at their stable paths. The plan is in `review/audit/<clip>-track-plan.png`.

For inventory or placement work, select `frames[].reliable` in the camera manifest or use the keyframe manifest directly. The full camera manifest retains measured poses for flagged exposures and identifies the reason. The alignment report includes per-point residuals, all external camera checks, and the independent chalk revisit check. The ground-floor north bed is a model check only. Keep the IMG_2053 proxies for the all-frame inventory pass.

The published PLY and section use points observed by at least two reliable cameras. The report records how many points this removes from each reconstruction.

IMG_2052 has one connected image reconstruction and three independent world alignments. Each camera identifies its segment. The stage fit uses the visitor door, its west gate bracket and two thatch-window sills. The stair and drive-floor fits use the gear train. Each segment reports its structural residuals, held-out image measurements and external camera disagreements. The accepted metric inputs cover the stage and stair. The entire drive segment is uncertified for metric work. Its adjusted poses remain in `cameras.json`, and its 167 native viewing-angle photographs have a separate `inspection_keyframes.json` manifest and `inspection/` directory. The drive recheck uses four robust orientation priors, gear-train image observations and photographed verticals. The report includes the independent f1261 check, two-view epipolar residuals and the upright-shaft height discrepancy.

### Registering a short clip to a walk (r13, the tracking work)
- `register_clip.py <clip> --refs <walk>:<a-b>:<step> --focal-mm F --destination D`: a joint SfM of the clip with reference frames of a walk
  held at their world poses (decode, extract, match, map, align); `--range a-b` re-solves a walk's own stretch; `--merge-into` writes it back.
- `learned_pairs.py match|augment <D>`: SuperPoint + LightGlue on `D/pairs-learned.txt` (fixed shapes on MPS, ~5 GB), merged into
  the SIFT database (restored from `db.sqlite.sift` on every run). For clips that see the walk's structure from far-off viewpoints.
- `chains/learned-chain.sh`: match → augment → map/align for 2040 and the two 2053 stretches (a bash script: zsh doesn't word-split).
- `sails.py candidates|measure|caps`: sail phase per frame (circular fit, 90° period, true time_s) and the cap heading (a sweep at the
  fitted sail angles, scored where the cap candidates differ).

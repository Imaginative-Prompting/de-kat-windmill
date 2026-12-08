# From a phone walk to a 3D tour

A reusable workflow for turning handheld phone videos and photos into a tourable 3D model where walls, props, textures and light match what you actually filmed — with zero clipping and clean phone loading.

**Where it stands today:** the tool automatically handles the footage prep, camera tracking, floor-plan math, edge/clipping/speed checks and phone checklist. **Building the model itself** — modelling walls, doors, cabinets and props from the floor plan and inventory, assembling materials from your frames, and baking the lighting — is still done by AI sessions by hand today, with the tool measuring and checking every step.

On De Kat (test case 1 — a complex multi-floor windmill), getting this far took **about two days across several sessions**; a single furnished room will be much smaller. Everything stays local on your machine.

## Start a new space

1. **Film the space (~5 min):** follow [FILM-A-ROOM.md](FILM-A-ROOM.md) with your phone, a tape measure and four tape tabs. Keep two extra photos and a second length aside for scoring at the end.
2. **List your files:** put your originals in a folder beside a short `capture.json` listing your clips, photos and measured length.
3. **Run the automated checks & prep:**
   ```sh
   node tool/capture.mjs <project> run
   ```
4. **Read your phone checklist:**
   ```sh
   node tool/capture.mjs <project> checklist
   ```

Individual steps use the same command (`plan`, `ingest`, `frames`, `sheets`, `solve`, `world`, `inventory`, `geometry`, `shell`, `project`, `floorplan`, `placement`, `clash`, `reprojection`, `materials`, `light`, `bake`, `tour`, `package`).

## Roughly how long it takes (De Kat, 21 files / 911 MB)

**Automated prep & checks** (measured in the De Kat dry run):

| Automated step | Time |
|---|---:|
| Index originals & verify cached frames | ~5 s (first 4K unpack: a few min) |
| Build contact sheets & 4K coordinate grids | ~10 s / clip |
| Track camera through a 2-min 4K walk | ~8 min |
| Lock real-world size & direction | < 1 s |
| Validate inventory & draw floor plan | ~15 s |
| Fit wall planes, corners & openings from cloud | ~4 s |
| Build starter 3D room shell GLB from fitted plan | < 1 s |
| Project & de-light wall textures (3 walls, 4K views) | ~25 s |
| Check wall & cabinet edges (380 views) | ~6 min |
| Zero-clipping sweep (moving parts & paths) | ~4.5 min |
| Sample a surface patch / fit room light | ~2 s each |
| Check tour paths, labels & phone speed | 7 s static / 4 min live phone test |

**Work still done by reviewers and AI sessions by hand:**
- **Watching the footage:** ~1–2 hours per floor for each independent pass (two passes, then fresh omission checks until nothing new turns up).
- **Building & baking:** modelling rooms/props to the floor plan, adopting or painting remaining surfaces, and running GPU light bakes (hours per area on De Kat).

## What it will ask a person

The `checklist` command shows only the short calls that need human eyes — answerable from a phone by number:

1. **Settle disagreements** — when two reviewers saw different details in a doorway or corner, look at the full-resolution frame and call keep, remove or fix.
2. **Judge the worst edge overlays** — if a wall or cabinet line misses across many angles, rebuild it; if it jumps in one view only, re-solve that frame.
3. **Approve projected walls & sampled materials** — check that projected walls have no visitor ghosts or shadows baked in, and repeated tiles show no seam.
4. **Check the lighting** — confirm every bright pool or shadow matches a real window or lamp you filmed.
5. **Spot-check the phone tour** — confirm the first view appears whole (no pop-in) and switching rooms feels smooth.

## Next to automate, in order

1. Extending `shell` with optional projected wall albedo attachment (`project` → `shell`) and multi-room floor polygon stitching.
2. Turning the manual inventory watching pass into a guided native-frame contact-sheet assistant.

For full technical details, schemas and stage commands, see [WORKFLOW.md](WORKFLOW.md).

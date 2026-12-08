# Footage audit tools

Run these local CPU tools with Node 24 and the dependencies installed in `app/`. PNG plans use `rsvg-convert`. Image measurements and evidence thumbnails use Python 3 with OpenCV, NumPy, SciPy, Numba and Pillow. The source clip's presentation timestamps can be read with `ffprobe`.

| Command from the project root | Result under `review/audit/` |
| --- | --- |
| `node tools/audit/plan.mjs ground-floor` | North-up metric section, contact map and per-item measurements in `ground-floor-plan.{png,json}` |
| `node tools/audit/reconcile.mjs ground-floor` | Both independent inventories compared in `ground-floor-reconcile.{md,json}`, with linked evidence crops |
| `node tools/audit/reproject.mjs 2053` | All selected world-aligned track keyframes scored in `reproject-2053/{report.json,worst.png}` |
| `node tools/audit/reproject.mjs 2053 --anchors` | A separate baseline for saved anchor solves in `reproject-2053-anchors/` |

The modules export `buildPlan(root,floor)`, `writePlan(root,floor)`, `reconcile(root,floor)`, `mergeInventory(root,comparison,positions)` and `runReprojection(root,clip)` for the capture tool. The floor names and inventory schema are in `docs/decisions.md#the-footage-audit`. To create a merged inventory after human review, `node tools/audit/merge-inventory.mjs ground-floor provisional` writes `spec/inventory/ground-floor.json`. This command regenerates the file from both drafts and the reconciliation table. Preserve subsequent director edits when refining an accepted inventory.

## Reading the plan and reconciliation

The plan uses the reconciled inventory when present. Before reconciliation it preserves each pass's item IDs. Measurements use the exact source clip and frame ordinal. A legacy saved grid can be resolved by pixel matching. A miss or an ambiguous exposure appears in `needs_camera`. A saved image may be isotropically resized when its source dimensions are recorded. Track rays include the measured RADIAL lens parameters. Heights are relative to model floor anchors.

The grey section is a horizontal triangle cut one metre above the floor. Numbered points and lines join contacts from individual observations. Dashed marks flag unchecked or failed camera controls. Black dashes follow observed boundary walls. The track cloud contributes 10 cm density cells in the 0.2–2 m height band. The JSON keeps source pixels, intersections, pose quality and the GLB hash. Its offset compares the observed contact centroid to nearest points on the named model contour. A separate largest contact discrepancy exposes differences which cancel in the mean.

Reconciliation retains the two inventories, their boundaries and the data behind each proposed match. Shared evidence, nearby independent measured positions (0.5 m) and distinguishing description terms contribute to pairing. Ambiguous, grouped and single-pass rows remain visible. Crop provenance distinguishes a labelled contact, an observed time interval, an inspection-sheet tile and a model-only section. Ground-floor reviewed assemblies and the review's native-frame garland finding are project-specific.

## Reading the reprojection gate

Every selected keyframe must have a world camera and readable source image. The gate uses native stored image pixels, rectifies measured distortion, and depth-tests architectural silhouettes and creases against the opaque scene. Glazing transmits sight. It measures each visible contour against Canny image edges with tangent directions within 15 degrees. Optical depth and focal length convert pixel residuals to centimetres. The report records image dimensions, individual-object and frame scores, and the worst frames.

The approved per-object target is p90 at most 10 cm and at most 12 px at 1080p, scaled to the saved image resolution, with at least 32 visible edge pixels. Unscorable frames remain incomplete. The CLI exits with status 1 for a failed or incomplete gate. Missing model geometry is listed from the inventory. A projection residual can have a camera or geometry cause. The diagnosis lists objects that pass in other frames and objects that fail repeatedly across distinct views. These lists guide inspection.

Run `node --test tools/audit/*.test.mjs` and `PYTHONDONTWRITEBYTECODE=1 python3 tools/audit/test_score_edges.py` for the CPU regression cases.

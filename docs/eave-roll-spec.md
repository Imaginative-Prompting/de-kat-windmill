# Thatch Eave Roll Section Spec (`part:thatch` bottom lip at stage)

Measured from the 30 Nov 2026 4K corner-profile frames (`st-2046-thatch`, `2052-t25`, `2051-f195`, `2042-f93`), calibrated against the verified 4-course mint-green boarding pitch (`22.6 cm/board`, `7.264..8.168 m`).
- 4K corner-profile crops: `review/materials/r12-mat-review/eave-roll-profile-4k.jpg`
- Annotated section spec & flat-cut comparison: `review/materials/r12-mat-review/eave-roll-section-spec.jpg`

## 1. Visual Finding (`ef6de825` Flat Cut = FAIL vs the Rounded Roll)

In `ef6de825`, the thatch ends in a sharp flat planar cut at `z = 8.166 m` (`+16 cm` overhang). Across all four 4K profile views (`st-2046-thatch` NE corner, `2052-t25` door-jamb return & lip, `2051-f195` SW corner, `2042-f93` E/SE corner), *De Kat*'s lower thatch terminates in a **thick rounded cushion/bullnose roll** (`R ≈ 8–9 cm`) that gently pillows outward `~2.5–3 cm` past the straight lower slope and then curves smoothly underneath back to the green boards, with the green wire netting wrapping continuously around the belly and underneath the tuck.

## 2. Measured Section Profile (`r_cm` past `weeg` board face, `z_cm` above `z_lip = 8.165 m`)

- **Lowest point:** **Keep `z_lip = 8.165 m` (`8.16–8.17 m`)**, flush with the top edge of Board 4 (`weeg_top_z = 8.17 m`), preserving all 4 full visible green boards (`7.264..8.168 m`) with a soft natural curved contact shadow and zero hard black tunnel.
- **Roll radius:** `R ≈ 8–9 cm` over the lower `~20 cm` of thatch height (`z = 8.165..8.365 m`).
- **Radial bulge past flat lower thatch slope:** `+2.5–3.0 cm` gentle pillow at `z = 8.230 m` (`r_nose = +18.0 cm` past `weeg` face vs `+15.5 cm` extrapolated straight slope).

| Point | `r_cm` past `weeg` face | `z_cm` above `8.165 m` (`z_world` m) | Role in Section |
|---|---:|---:|---|
| `P0` | `+11.0 cm` | `+36.0 cm` (`8.525 m`) | Straight lower thatch flank slope |
| `P1` | `+13.8 cm` | `+20.0 cm` (`8.365 m`) | Roll onset (smooth tangent transition) |
| `P2` | `+16.8 cm` | `+12.0 cm` (`8.285 m`) | Upper shoulder (`+1.5 cm` gentle convex start) |
| `P3` | `+18.0 cm` | `+6.5 cm` (`8.230 m`) | Outer roll nose / belly (`+2.5–3 cm` bulge past flat slope) |
| `P4` | `+15.2 cm` | `+1.8 cm` (`8.183 m`) | Lower rounded bullnose curve |
| `P5` | `+9.5 cm` | `+0.0 cm` (`8.165 m`) | Lowest tangent point (flush with Board 4 top) |
| `P6` | `+3.0 cm` | `+1.2 cm` (`8.177 m`) | Tucked rounded underside |
| `P7` | `+0.0 cm` | `+3.0 cm` (`8.195 m`) | Closes cleanly onto `weeg` wall behind Board 4 top (`<= 5 mm` joinery) |

*(Note: where the thatch meets the vertical white/red stage door jamb in `2052-t25`, apply the same `~8–9 cm` horizontal quarter-round fillet tucking into the jamb rather than a sharp 90° chop.)*

## 3. How the Green Wire Netting Follows the Roll

- Both the reed-butt surface and the green wire-mesh netting wrap **continuously around `P1 → P2 → P3 → P4 → P5 → P6`** (`~0.8 cm` outward offset on the outer curve, with a soft `~1–1.5 cm` wire-mesh lip visible just beneath `P4–P5` in `2052-t25` and `st-2046-thatch`) — zero planar bottom cut seam, zero unwrapped bare stripe.

## 4. Who Does What

- **`the model build` (`lanes/model`):** Replace the flat bottom bevel/cut at `prof[0]` (`z = 8.166 m`) on `part:thatch` with smooth radial rings following `P1..P7` (keeping lowest tangent at `z_lip = 8.165 m` and `P7` sealed `<= 5 mm` against `part:weeg`), plus smooth normals across `P1..P6` so light wraps continuously around the roll.
- **`the material work` (`lanes/mat-r12`):** Ensure the green wire-netting shader/band extends smoothly over the curved underside rings `P3 → P6` (following UV `v` down onto the tuck) with zero hard cutoff at `P3` or `P5`.

# Cap Underside Soffit & Curb Collar Spec (`part:cap`)

Verified across the 30 Nov 2026 4K exterior cap frames:
- `local/bake/coverage_refs/st-2051-cap.png` (front-port flank looking up from stage)
- `local/bake/coverage_refs/st-2041-brake.png` (aft-port flank looking up beside brake lever)
- `local/material-refs/ref_2051_sails_close.png` (starboard flank looking up behind sails)
- `data/capture-2026-11-30/IMG_2058.jpeg` (horizontal NE view showing outer curb collar)
- Annotated 4K crop & colour-sample sheet: `review/materials/r12-mat-review/cap-soffit-spec-crops.jpg`
- Closest 4K forensic audit (IMG_2051 t=1.4s/2.0s/8.1s/9.2s & IMG_2041 t=3.5s vs `ef6de825`): `review/materials/r12-mat-review/cap-band-4k-audit.jpg`

## 1. Part & Architectural Structure (`part:cap`)

Looking up from the stage, the painted trim under *De Kat*'s thatched cap comprises **two distinct stacked assemblies** on `part:cap` (`blender/build_mill.py` lines ~2205–2259):

1. **Ring A — Inner curb collar (`kruiwerk` / collar band, `z ≈ curb + 0.015..0.200 m`, already built in `build_mill.py:2208–2227`):**
   - Lower dark Zaans-green curb ring (`~6–8 cm`, `paint` → `ext-mill-paint/zaans-green`) resting on the octagon thatch rim;
   - Lower white moulding stripe (`~4 cm`, `paint-light` → `ext-mill-paint/rail-white`);
   - Continuous bold Dutch-red horizontal pinstripe (`~3.5 cm`, `paint-red` → `ext-mill-paint/wheel-red`) — must remain cleanly visible from stage viewpoints (not eclipsed by Ring B);
   - Upper white moulding stripe (`~4–5 cm`, `paint-light`).
   - *(This is the green/white/red collar visible from horizontal distance in `IMG_2058`.)*

2. **Ring B — Overhanging cap soffit & coffered radial rafter ribs (`onderkant kapoverstek`):**
   - Spans radially outward `~0.40–0.45 m` from the top of Ring A out to the overhanging cap thatch eave on **both curved flanks** (running continuously from the front `baard` return beam back to the rear `achterkeuvelens` return beam).
   - **Recessed teal-Prussian blue soffit bays (`paint-blue` → `ext-mill-paint/cap-blue`):** Continuous curved underside boarding painted **SOLID, UNINTERRUPTED Zaanse maritime teal-blue** — closest 4K frames (`IMG_2051 t=1.4s, 2.0s, 8.1s, 9.2s` & `IMG_2041 t=3.5s`, see `cap-band-4k-audit.jpg`) confirm **ZERO diagonal red-and-white motifs inside the blue bays**.
   - **Proud white radial rafter ribs (`klossen`, `paint-light` → `ext-mill-paint/rail-white`):** Evenly spaced radial timber ribs sitting `~3–5 cm` proud below the blue soffit, running from the inner white collar out to the outer eave fascia:
     - **Count / spacing:** `~10–12` blue bays per curved flank (`~22–24` radial ribs total around both sides), angular pitch `~12–13°` (`~0.50–0.55 m` along outer perimeter);
     - **Proportions:** rib width `~12–14 cm`, blue bay width between ribs `~36–40 cm` (`~1 : 3.0` white rib : blue bay — ribs slightly wider/more prominent than `ef6de825`).
   - **Rib paint accents (`paint-red` → `ext-mill-paint/wheel-red`):**
     - At the outer end of **every** white radial rib (set right into the outer white fascia), a bold red-painted rectangular end-cap block (`~7–8 cm` radially × full rib width `~12–14 cm`);
     - Directly inboard of the red end-cap on the center of each white rib underside, a small downward red peg/teardrop accent (`~2.5 × 3 cm`, clearly visible on every rib across `IMG_2051 t=8.1s, 9.2s` and `IMG_2041 t=3.5s`).
   - **Outer white eave fascia border (`paint-light`):** Continuous **wide `~11–13 cm`** white trim band tucked just under the overhanging cap thatch edge (nearly 2× wider than `ef6de825`'s thin strip), framing the outside of every blue bay.
   - **Front & rear terminal return beams:** Heavier white-painted end return boards (`~16–20 cm` deep, `paint-light`) closing both ends of the overhang at the front `baard` (`st-2051-cap`) and rear `achterkeuvelens` (`st-2041-brake`, `ref_2051_sails_close`), each capped with a bold red outer cheek block (`paint-red`).

## 2. Colours Sampled from the Closest 4K Frames (`IMG_2051` & `IMG_2041`)

Exposure-normalized against the immediately adjacent white rib (`ext-mill-paint/rail-white`, `#dbe1e4`, `linY = 0.757`) in the same frame across `IMG_2051 t=1.4s/8.1s/9.2s` and `IMG_2041 t=3.5s` (`cap-band-4k-audit.jpg`):

| Surface | Shaded in 4K Frames (`p50..p75`) | Exposure-Normalized PBR Albedo Target | Library Material / Slot |
|---|---|---|---|
| **Blue soffit bays** | `sRGB (3,20,44)..(13,31,50)` (`G/B = 0.51–0.65` teal-blue; `ef6de825` `#0e2a52` rendered too navy `G/B = 0.42`) | **`sRGB (13, 56, 84)` `#0d3854`** (`linY ≈ 0.034`, `G/B = 0.67`, roughness `0.55–0.72`) — shifts out of purplish navy into the lighter maritime teal-blue under cool overcast sky | Update `ext-mill-paint/cap-blue` (`paint-blue`) |
| **White ribs, fascia & collar bands** | `sRGB (136–157)` neutral | Existing `sRGB (219, 225, 228)` `#dbe1e4` (`linY = 0.757`) | Existing `ext-mill-paint/rail-white` (`paint-light`) |
| **Red rib tips, teardrop dots & pinstripe** | `sRGB (77,28,37)..(95,41,52)` | Delit `(123, 54, 66)` `#7b3642` — matches existing `ext-mill-paint/wheel-red` (`sRGB (122,54,56)`, `linY = 0.071`) | Existing `ext-mill-paint/wheel-red` (`paint-red`) |
| **Dark Zaans-green lower curb collar** | `sRGB (63, 81, 77)` `#3f514d` | Existing `ext-mill-paint/zaans-green` (`#126a58`, `linY = 0.112`) | Existing `ext-mill-paint/zaans-green` (`paint`) |

## 3. Who Does What (Updated 5 Dec 4K Forensic Audit)

- **`the material work` (`lanes/mat-r12`, paint/material):**
  1. **Lighten & shift `ext-mill-paint/cap-blue` from navy `#0e2a52` (`14,42,82`, `G/B 0.51`) → maritime teal-blue `#0d3854` (`13,56,84`, `G/B 0.67`, `linY ≈ 0.034`)** so the bays render slightly lighter teal-blue (`G/B ~0.52`) instead of indigo-navy under overcast sky bounce.
  2. **NO bay diagonal motif needed** — the closest 4K frames confirm the blue bays are solid uninterrupted paint.
  3. Include all 4 `ext-mill-paint` variants (`cap-blue`, `rail-white`, `wheel-red`, `zaans-green`) in the painted-timber normal + height pass.
- **`the model build` (`lanes/model`, optional small geometry polish on `part:cap` Ring A/B):**
  1. Widen the white outer eave fascia (`~7–9 cm → ~11–13 cm`) and radial white ribs slightly (`~10–12 cm → ~12–14 cm`, bolder `~7–8 cm` red outer end-blocks, optional `~2.5 × 3 cm` red rib peg dot inboard of each red block).
  2. Ensure Ring A's `~3.5 cm` red inner pinstripe sits cleanly visible below Ring B from stage viewpoints (`st-2051-cap`).
- **Lighting (`the bake`):** Automatic in the whole-mill bake.

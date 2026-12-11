<div align="center">

# De Kat: a working 18th-century Dutch paint mill, in your browser

**A photoreal, mechanically accurate, interactive 3D reconstruction of De Kat at the Zaanse Schans — built from phone video and photos, running smoothly on desktop and mobile browsers.**

[![Code License: MIT](https://img.shields.io/badge/Code-MIT-blue.svg)](LICENSE)
[![Media License: CC BY 4.0](https://img.shields.io/badge/Models%20%26%20Media-CC%20BY%204.0-lightgrey.svg)](LICENSE-CC-BY-4.0.txt)
[![City Data: ODbL 1.0](https://img.shields.io/badge/City%20Data-ODbL%201.0-green.svg)](NOTICE)
[![Node >= 24](https://img.shields.io/badge/Node-%3E%3D%2024-339933.svg)](https://nodejs.org)

![De Kat from across the Zaan](docs/images/across-the-water.jpg)

</div>

---

A paint mill has stood here since 1646; today's De Kat, an 18th-century mill reassembled here in 1960, is the only working wind-powered paint mill left in the world. This repository holds the complete, working digital twin — inside and out: the wind turns the four 21.8 m sails, the brake wheel drives the upright shaft and wooden gear train, and the gears roll two 3,000 kg edge-runner stones over a bed of chalk while curved wooden sweeps guide the powder back into their path.

<div align="center">
  <img src="docs/images/hero-exploded.gif" width="720" alt="Exploded view of De Kat opening smoothly while the sails, gears, and stones keep turning">
  <br>
  <sub><em>The exploded view slides the hull, cap, floors, and machinery apart while every shaft, cog, stamper, and millstone stays in gear.</em></sub>
</div>

---

## What you can do

<img src="docs/images/phone.jpg" width="230" align="right" alt="De Kat running in a mobile browser over the Zaan">

- **Ride 13 curated camera tracks** — from across the Zaan and up onto the stage behind the sails, down beside the chalk stones, between the wooden cogs, up the upright shaft, and inside the thatched cap where visitors cannot stand. Drag to look around or switch to free flight anywhere.
- **Turn the mill to glass** — pull back into the whole-mill overview to see every camera path glowing inside the shell, then tap any track to fly straight into it.
- **Inspect any part (EN / NL)** — tap gears, beams, stones, or cap machinery for measured dimensions, live RPM, and what each part does, with its Dutch name and Dutch labels.
- **Control the wind** — run on live Zaandam wind from Open-Meteo, the filmed 30 November morning, or your own settings while a virtual miller brakes the sails, winds the cap into the wind, and restarts.
- **Be the miller** — shovel chalk onto the stone bed, sweep it under the turning stones, and sieve finished pigment into the bag.
- **Slide the whole mill apart** — scrub the exploded-view slider from closed to fully open while the entire drive train keeps turning.

<br clear="right" />

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/images/runners.jpg" alt="Edge-runner chalk stones and sweeps"><br>
      <sub><strong>Chalk edge-runner stones</strong> — granite millstones, wooden sweeps, chalk bed, and miller controls</sub>
    </td>
    <td width="50%" valign="top">
      <img src="docs/images/drive-floor.jpg" alt="Drive floor wooden gear train"><br>
      <sub><strong>Drive floor</strong> — wooden cogs, upright shaft, stone wheels, and measured joinery</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/images/exploded.jpg" alt="Exploded view of De Kat"><br>
      <sub><strong>Exploded view</strong> — hull, stage, floors, cap, and sheds sliding apart while running</sub>
    </td>
    <td width="50%" valign="top">
      <img src="docs/images/inside-the-cap.jpg" alt="Inside the cap and brake wheel"><br>
      <sub><strong>Inside the cap</strong> — windshaft, 65-cog brake wheel, and part inspection with Dutch names</sub>
    </td>
  </tr>
</table>

---

## Quick start

Requires **[Node.js](https://nodejs.org) 24 or newer**.

```sh
git clone https://github.com/Imaginative-Prompting/de-kat-windmill.git
cd de-kat-windmill/app
npm ci
npm run media      # fetches, SHA-256 checks, and unpacks models, baked light, and textures
npm run dev        # opens on http://127.0.0.1:7470
```

> **Note:** Git stores the code, measurements, and build scripts; the binary media bundle is verified against [`media/manifest.json`](media/manifest.json) by `npm run media` (or `npm run media -- --from <path-to-tar.gz>` if you already have the archive locally). The first `npm run dev` takes ~2–3 minutes to match and index static lightmaps; subsequent starts take ~2 seconds.

### Common commands

```sh
cd app
npm run build      # production static build in app/dist/ (+ opening packets & Brotli sidecars)
npm run typecheck  # TypeScript check (tsc --noEmit)
npm test           # viewer, physics, kinematics, and geometry test suite
```

For the Python build and verification tools (Blender rebuild, material pipeline, city generator), see [`docs/BUILDING.md`](docs/BUILDING.md).

---

## By the numbers

| Metric | Value |
|---|---|
| **Packed 3D model (`mill-grey.glb`)** | `286,209` triangles (`9.71 MB` meshopt-packed) |
| **Cycles baked lightmaps (day + night)** | `184 / 184` static units baked (`4096×4096` desktop · `2048×2048` phone) |
| **Media bundle (`npm run media`)** | `763` verified files (`265.5 MB` unpacked · `21.7 MB` phone texture tier) |
| **Guided tour & PBR materials** | `13` camera tracks · `92` PBR materials (with `128 px` progressive previews) |
| **Automated verification** | `468` passing app tests + Blender mesh, clash, and gate-clearance checks |

---

## What's in this repository

| Directory | Contents |
|---|---|
| [`app/`](app/) | Browser viewer & real-time simulation (three.js, TypeScript, Vite): drive physics, chalk grinding, tour camera, exploded view, wind/weather, and English/Dutch UI |
| [`blender/`](blender/) | Parametric Python model scripts (`build_mill.py`, `dimensions.json`), mesh/clash gates, and Cycles lightmap baker |
| [`spec/`](spec/) | Mechanical drive ratios (`drive.json`), connectivity rules, and measured wood/prop inventories |
| [`assets/`](assets/) | Material cards with per-texture provenance and licenses, plus environment configurations |
| [`tools/`](tools/) | Material calibration, OpenStreetMap/3DBAG city builder, GLB meshopt packer, media bundler, and license audits |
| [`tool/`](tool/) | Frame-by-frame camera tracking and stereo measurement pipeline used on the source walkthroughs |
| [`site/`](site/) | Cloudflare Worker for serving the built static site with Brotli sidecars and caching headers |
| [`docs/`](docs/) | Build guide ([`BUILDING.md`](docs/BUILDING.md)), architectural decisions ([`decisions.md`](docs/decisions.md)), research notes, and full license audit |

---

## How it was built

Built by a team of AI coding sessions (Claude Code, Codex and Antigravity) directed by Imaginative Prompting.

1. **Camera tracking** — Two handheld walkthroughs and exterior clips were solved frame-by-frame for camera pose using COLMAP with SuperPoint + LightGlue feature matching.
2. **Real-world scale** — Known-size references visible in the footage (including a printed A4 notice already on the drive-floor wall at `29.7 cm`) anchored the reconstruction to true meters alongside published mill dimensions.
3. **Parametric reconstruction** — Every beam, cog, stone, sweep, and prop was measured from the solved frames and generated procedurally in Blender from [`blender/dimensions.json`](blender/dimensions.json) and [`spec/drive.json`](spec/drive.json). Unfilmed upper-cap interiors follow published photographs and traditional Dutch millwright references ([`docs/research.md`](docs/research.md)).
4. **Pre-baked lighting & mobile packing** — Interior and exterior global illumination is baked ahead of time in Cycles (day and night lamps-only passes), then packed with meshopt and KTX2 (Basis Universal) into progressive preview, phone, and desktop tiers so the mill opens quickly on a mobile connection.
5. **Real surroundings** — The Zaan river, neighboring Zaanse Schans mills, and Zaandam skyline are generated from open geospatial data (`tools/city/build_city.py`).

Everything in the media bundle can be rebuilt from source scripts where source data is public; see [`docs/BUILDING.md`](docs/BUILDING.md) for which steps require the unpublished original walkthrough footage.

Building De Kat inspired a more general project, [video-to-scene](https://github.com/Imaginative-Prompting/video-to-scene): give it a video and a prompt, and it makes a model, a scene or an animation.

---

## Credits, attribution, and licenses

This repository uses three licenses depending on the asset type (see [`NOTICE`](NOTICE) for full terms):

- **Code** (`app/`, `blender/`, `tools/`, `tool/`, `site/`, tests): **[MIT License](LICENSE)**
- **3D models, baked lightmaps, measurements, and original textures**: **[CC BY 4.0](LICENSE-CC-BY-4.0.txt)**
- **Surrounding city database** (`app/public/city/city.json`, `city.bin`): **[Open Database License (ODbL 1.0)](https://opendatacommons.org/licenses/odbl/1-0/)**

### Third-party data, textures, and libraries

| Resource | Source & Attribution | License |
|---|---|---|
| **Map, buildings, water & land use** | © [OpenStreetMap](https://www.openstreetmap.org/copyright) contributors | ODbL 1.0 |
| **3D building heights (simplified)** | © [3DBAG](https://3dbag.nl) by tudelft3d and 3DGI | CC BY 4.0 |
| **Ground elevation** | [AHN](https://www.ahn.nl) via PDOK | CC0 1.0 |
| **PBR surface textures** | [Poly Haven](https://polyhaven.com) & [ambientCG](https://ambientcg.com) | CC0 1.0 |
| **Live & historical wind / weather** | [Open-Meteo](https://open-meteo.com) | CC BY 4.0 |
| **Upper-cap color references** | Wikimedia Commons photographers (Rasbak, APK — see [`ATTRIBUTION.md`](ATTRIBUTION.md)) | CC BY-SA 3.0 / 4.0 |
| **3D engine & BVH raycasting** | [three.js](https://threejs.org), meshoptimizer, three-mesh-bvh | MIT |
| **GPU texture transcoder** | Basis Universal (Binomial LLC) | Apache 2.0 |

Every individual texture, photograph reference, and library is itemized in **[`ATTRIBUTION.md`](ATTRIBUTION.md)** and **[`docs/LICENSES-AUDIT.md`](docs/LICENSES-AUDIT.md)**.

---

<div align="center">
  Made by <a href="https://www.youtube.com/@ImaginativePrompting"><strong>Imaginative Prompting</strong></a>
</div>

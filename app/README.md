# De Kat, working: the app

The interactive model of De Kat (project 27): the grey mill on the designated camera tracks, every wheel turning at
the true ratios. Vite 8 + TypeScript 6 + three.js 0.187, WebGL renderer. The simulation is in `src/sim/`, the sound in
`src/audio/`; the material library is `../assets/materials/`, its textures media in `public/textures*/`.

## Run

```sh
npm install
npm run media      # the media archive into public/ (../media/manifest.json; ../docs/BUILDING.md rebuilds it)
npm run dev        # asset step, then http://127.0.0.1:7470 (?model=standin, ?track=<id>, ?heading=<deg>, ?rpm=<n>)
npm run build      # asset step + tsc + vite → dist/, then the opening packets (a browser renders them)
npm test           # node --test, the whole app (drive, tour camera, rig, sim, sound, materials)
npx tsc --noEmit   # the typecheck
```

## Check

```sh
npm run build:check     # → dist-check/ (never the live dist/)
npm run browsers        # once: Playwright's Chrome for Testing and WebKit
node tools/check.mjs --dist dist-check --out ../review/check/<name>
```

In iPhone-size WebKit (390×844, touch) and desktop Chrome for Testing (1440×900), through tools/browser.mjs (muted Chrome for Testing and WebKit),
it checks:

- a clean still of every track;
- the UI stills;
- touch schemes A and B, then mouse, wheel and keys;
- that the camera stays on its track, the look stays inside its limits, and the path ends rubber-band;
- idle drift and the free camera;
- node angles read from the scene against `spec/drive.json`;
- each track's clearance at 8 phases of the machine's motion, and whether its subject is in view;
- frame interval, JS time, GPU time (Chrome's timer query), and console errors.

## The model and the tracks

- **Assets:** `tools/assets.mjs` packs `../blender/out/mill-grey.glb` into `public/models/` and copies the other GLBs
  (or uses the downloaded model when there is no Blender build). It writes
  `models/index.json`, and bakes the camera tracks for each GLB into `models/<name>.tracks.json`, keyed by the GLB's
  sha-256, so a phone never fits them at load. It re-bakes when the GLB or the track code changes.
- **Contract:** `node src/model/inspect-glb.ts <file.glb>` checks a GLB against `docs/contract.md` without a browser:
  - missing names;
  - pitch velocities at each mesh anchor;
  - runners rolling;
  - axes, extras, anchors.
- **Tracks:** `src/tour/tracks.ts` builds the 12 designated tracks on the model's anchors. A fitter places each point
  with room round it (exact nearest-surface distance, at every phase of the motion), turns a ring that can't close into
  its longest clear arc, smooths and refines the spline, and starts each track with its subject in view.
- **Track maps:** `node src/tour/trackmap.ts --out <dir> --glb <file.glb> [--track <id>]` draws a top-down clearance
  map per track. It is the way to see why a track sits where it does.
- **The stand-in:** `src/model/standin.ts` is the mill drawn in code, with the same names and axes (`?model=standin`).
- **Opening heading:** `src/config.ts`, 191° (sails SSW), solved from the photos.

## Layout

| Path | What |
|---|---|
| `src/drive/` | kinematics from `spec/drive.json`: shaft angles from the teeth, the cap dragging the upright shaft, rolling runners, cam-lifted chisels in free fall; pure TS, tested |
| `src/model/` | GLB loading and contract index (names from `userData.name`: GLTFLoader strips ':'), the rig (rotates about each node's local +Y, never flips a sign, reports geometry it disagrees with), the BVH probe, phased room |
| `src/tour/` | track data and fitter, the tour camera (momentum, soft limits, idle drift, fly/fade between tracks), input (schemes A/B, mouse, keys), the free camera |
| `src/render/` | renderer, light, grey materials |
| `src/ui/` | styles; the DOM is in `index.html` |
| `tools/` | asset step, browser check |

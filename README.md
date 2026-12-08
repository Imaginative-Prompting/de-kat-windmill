# De Kat: a working windmill in the browser

![De Kat from across the Zaan](docs/images/across-the-water.jpg)

<img src="docs/images/phone.jpg" width="240" align="right" alt="De Kat from the Zaan on a phone, with the stop's caption">

De Kat is a paint mill at the Zaanse Schans, just outside Amsterdam: the last wind-powered paint mill in the world
that still works. This is the whole of it, inside and out, built from about five minutes of phone video and five
photographs, and every part of it works. The wind turns the sails, the sails turn the wooden gears, and the gears
roll two great stones on their edges over a bed of chalk.

It runs in the browser, on a desktop or a phone.

## What you can do

- **Take the tour.** Thirteen camera paths go from across the river, up onto the stage behind the sails, down
  beside the stones, between the wooden gear teeth, up the main shaft and around the cap, where nobody can stand.
  Drag to look around on any of them, or fly freely.
- **See it whole.** Pull back and the mill turns to glass, with the camera paths glowing inside; tap one to fly to
  it.
- **Ask what a part does.** Tap a part for a card that says what it is and what it does, in English or Dutch.
- **Set the wind.** Use the wind at the mill right now, the wind of the day it was filmed, or your own. A virtual
  miller stops the sails, turns the cap into the wind and lets them go again.
- **Be the miller.** Shovel chalk in, sweep it under the stones and sieve it into a bag.
- **Take it apart.** Slide the mill apart to see how it fits together, still turning.

| | |
|---|---|
| ![The two stones on their bed of chalk](docs/images/runners.jpg) | ![The drive floor, where the upright shaft's power divides](docs/images/drive-floor.jpg) |
| ![The mill taken apart, still turning](docs/images/exploded.jpg) | ![Inside the cap: the wind shaft and its brake wheel](docs/images/inside-the-cap.jpg) |

## Run it

You need [Node.js](https://nodejs.org) 24 or newer.

```sh
cd app
npm ci
npm run media      # downloads the models, the baked light and the textures (240 MB), checks and unpacks them
npm run dev        # then open http://127.0.0.1:7470
```

Git holds the code, the measurements and the records; the media is a separate archive that `npm run media` fetches
and checks against `media/manifest.json`. If you already have the archive, `npm run media -- --from <file>`.

`npm run build` makes a static site in `app/dist/`. The tests are `npm test` in `app/`, and
`local/venv/bin/python -m pytest` at the top for the Python tools ([docs/BUILDING.md](docs/BUILDING.md#tests)).

## Rebuild it

Everything in the media can be rebuilt from this repository: the model from its measurements in Blender, the
textures from the material library, the baked light in Cycles, the city from open data. Some steps need the
footage the mill was measured from, which is not published. [docs/BUILDING.md](docs/BUILDING.md) goes through
each step and what it needs.

## How it was made

It was built with AI agents. Claude Code ran the project and wrote the viewer. Codex did the physics and the first
camera tracking, and Gemini did much of the modeling and the lighting.

- **Where the phone was.** The clips, two long walks through the mill among them, were solved frame by frame for
  where the phone stood and where it pointed (COLMAP, with SuperPoint and LightGlue matching).
- **The real size.** Things of known size in the frames, a printed sheet of paper on one wall among them, and the
  mill's published dimensions set the scale.
- **The building.** It was measured from those frames and rebuilt in Blender from
  [`blender/dimensions.json`](blender/dimensions.json), right down to the barrels and the signs. What the phone
  couldn't see, such as the inside of the cap and the upper floors, comes from published photographs and how such
  mills are built ([docs/research.md](docs/research.md)). The drive train, from the sails to the stones, is
  specified in [`spec/drive.json`](spec/drive.json).
- **The light.** It is baked ahead of time in Cycles, so a phone doesn't have to work it out.
- **The size.** The model and textures are packed small enough to load over a phone connection (meshopt and
  KTX2), with a phone tier and tiny previews that draw first.

[docs/decisions.md](docs/decisions.md) records what the measuring settled, with the numbers.

## What's here

| Folder | What it holds |
|---|---|
| `app/` | The viewer: three.js and TypeScript, built with Vite. The simulation, the tour, the miller and the interface |
| `blender/` | The model, built from its measurements by script, its checks and the light bake |
| `spec/` | The drive train and the measured inventory and placement of every part |
| `assets/` | The material cards (every texture's sources and license) and the skies |
| `tools/` | The materials, the city, the measuring, the media packing and the audits |
| `tool/` | The capture-and-solve workflow the footage went through |
| `site/` | A Cloudflare Worker that can serve the built app |
| `docs/` | How to build it, the decisions, the dimensions and the license audit |

## Licenses and credits

The code is under the [MIT License](LICENSE). The models and media are under
[CC BY 4.0](LICENSE-CC-BY-4.0.txt), and the city around the mill under the Open Database License, as it is derived
from OpenStreetMap ([NOTICE](NOTICE)).

It stands on open work by others: textures and skies from [Poly Haven](https://polyhaven.com) and
[ambientCG](https://ambientcg.com), the city from [OpenStreetMap](https://www.openstreetmap.org/copyright),
[3DBAG](https://3dbag.nl) and [AHN](https://www.ahn.nl), the weather from [Open-Meteo](https://open-meteo.com),
color references from Wikimedia Commons photographers, and [three.js](https://threejs.org).
[ATTRIBUTION.md](ATTRIBUTION.md) credits every one, and [docs/LICENSES-AUDIT.md](docs/LICENSES-AUDIT.md) lists every
third-party input and its license.

Made by [Imaginative Prompting](https://www.youtube.com/@ImaginativePrompting).

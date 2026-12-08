# License audit

Every input this repository and its media are made from that someone else made or owns, with its source, its
license and a verdict: **ship**, **ship with attribution**, **don't ship** or **rebuild**. The credits themselves are
in [ATTRIBUTION.md](../ATTRIBUTION.md); the licenses proposed for this repository's own work are in
[LICENSE](../LICENSE) and [NOTICE](../NOTICE).

## Summary: the owner's calls, and what doesn't ship

**The owner's calls** (open until decided; this section is rewritten once they are):

1. **The licenses.** Proposed: MIT for the code; CC BY 4.0 for the models and media, the footage-derived textures
   included; the city database under ODbL, as OpenStreetMap requires. The copyright holder is named in LICENSE and
   NOTICE as "Imaginative Prompting".
2. **One footage label.** The `ground-projected` card calls its footage source "CC0", while every other card's
   footage is proposed as CC BY 4.0. Proposed: relabel that card CC BY 4.0, so all the footage-derived media is
   under one license.
3. **Hosting the media.** `npm run media` fetches a 240 MB archive (`media/manifest.json`). Proposed: a GitHub
   Release asset of this repository. Publishing it is the owner's word.
4. **Footage file names.** The measurement records cite the footage by its camera file names (`IMG_2036.mov`
   and so on), 7,040 times in 334 files. The names carry no place, date or person, and the tools join on them.
   Proposed: keep them.
5. **The Commons color references.** Four cap materials take only the mean and spread of each color channel of a
   patch of a CC BY-SA photograph on Wikimedia Commons, and no pixels. Proposed: treat that as no copy (no
   share-alike), and keep crediting the photographers, as ATTRIBUTION.md does.
6. **Open-Meteo.** The app shows the live sky and wind from Open-Meteo's free API, called from each visitor's
   browser. Its terms ask for CC BY 4.0 attribution and allow the free API for non-commercial use only. The
   credit is in ATTRIBUTION.md but not yet in the app's interface (asked separately). Proposed: credit it in the
   interface, and treat the viewer as non-commercial.
7. **The optional measuring tools.** The learned matcher in `tools/track/` and `tools/recon/` needs the SuperPoint
   weights, under Magic Leap's license for non-commercial research only. They are never shipped; a user fetches
   them, and BUILDING.md says to read that license first. Proposed: keep the tools with that warning.
8. **The repository's name and its publication.** Proposed: `de-kat-windmill` under the Imaginative Prompting
   GitHub account. Pushing, creating the repository and making it public are each the owner's word.

**Don't ship** (none of it is in this repository or its media):

1. The footage itself: the video and photographs of De Kat. Textures and measurements made from it ship; the
   clips and photos don't.
2. The sound bank: four windows of the footage's audio and four CC0 recordings. The build this release comes from
   shipped no sound, so neither does this release; `tools/audio/` can rebuild it.
3. The SuperPoint weights and the LightGlue and hloc checkouts: fetched by `tools/track/setup-vendor.sh`.
4. Any copy of a map before its people and pictures were cleared (below).

## The proposed licenses

| What | License | Files |
|---|---|---|
| The code: the app, the tools, the Blender scripts, the tests | MIT | [LICENSE](../LICENSE) |
| The models, the baked light, the textures (the footage-derived ones included), the measurements and records | CC BY 4.0 | [NOTICE](../NOTICE), [LICENSE-CC-BY-4.0.txt](../LICENSE-CC-BY-4.0.txt) |
| The city database, `app/public/city/city.json` and `city.bin` (derived from OpenStreetMap) | ODbL 1.0 | [NOTICE](../NOTICE) |

The Blender scripts run inside Blender (GPL). MIT is GPL-compatible, which is what Blender asks of scripts that use
its API. The models Blender writes are output, not covered by Blender's license.

## The footage and what ships from it

Imaginative Prompting filmed and photographed De Kat on 30 November 2026. Its owner agreed to the footage-derived
textures and media shipping on two conditions, and both were checked:

- **No metadata.** None of the shipped media is a photo or a video: it is KTX2 textures, glTF models, HDR skies
  and JSON. All 763 files of the archive were scanned. There is no EXIF or XMP block, no GPS tag and no device
  name, and the only key/value entry in the 754 KTX2 files is the encoder's (`KTXwriter: Basis Universal 2.50`).
  One baked model's material notes named the person who filmed. They now read as the material cards do.
- **No people, no pictures by others.** All 99 footage-derived maps were looked at by eye at full size. Visitors
  walked through the footage, and the exhibits show other people's pictures. Four maps carried them, and they are
  cleared before publishing (`assets/materials/cleared.json`, `tools/materials/clear_regions.py`):
  - the ground-floor displays atlas: a screen showing a person, a painting, a tile picture, the mill's cat logo
    sign, photographs, prints, a faint map and a QR card, each made a plain surface in its wall or backing color;
  - the signs atlas: a framed print of the Zaan (a photograph of a bridge and boats over a painted panorama) and two
    small frames above it, made a plain mount in its frame; and the Krommenie linoleum factory's K logo with its
    frame, made plain board blue. The word KROMMENIE stays, as the board reads;
  - the ground-floor partitions: a framed map on the east partition wall, made plain paper in its frame;
  - the skyline backdrop: eight distant passers-by, filled from their surroundings.

  The library copies these atlases are pasted from (the two display halves, the Krommenie board, the panorama print
  and the east partition) are cleared the same way, so a rebuild can't bring them back.

  The Krommenie board also carried two captions, in Dutch and English, that were written for the texture: the
  board's small print can't be read in the footage. They are cleared with the logo, so the board doesn't present
  made-up text as the mill's.

  CC BY 4.0 can't cover a picture someone else made, so the clearing removes them rather than blurring them: a
  blurred copy is still a copy. Every tier of those maps (1K, phone, preview) was re-encoded from the cleared
  source, and the surface relief rebuilt from it; running each map's recipe on the cleared sources gives the shipped
  files byte for byte. Every shipped color map differs from its uncleared one. The signs atlas's normal map is
  unchanged, because it is flat where the pictures were (decoded: (128, 128, 255) throughout those regions).

Kept, and why: lettering and notices that are part of the building as it stands (the EXIT and safety signs, the
painted header, the souvenir shop board, the mill's own "DE KAT" name board, generated here), unreadable text
cards, plain panels, and the objects in the display cases, which are rendered from a distance as part of the room.

## Third-party inputs

### Textures and skies

| Input | Source | License | Verdict |
|---|---|---|---|
| 15 materials made wholly from downloads, and the fine grain blended into the footage maps | Poly Haven, ambientCG ([ATTRIBUTION.md](../ATTRIBUTION.md) lists each asset) | CC0 1.0 | ship |
| Two skies, `overcast_30nov` and `clearer_day` (`app/public/env/hdri/`) | Poly Haven: [kloofendal_misty_morning_puresky](https://polyhaven.com/a/kloofendal_misty_morning_puresky), [kloofendal_48d_partly_cloudy_puresky](https://polyhaven.com/a/kloofendal_48d_partly_cloudy_puresky) | CC0 1.0 | ship |
| Color references for four cap materials: color statistics of a patch, no pixels | Wikimedia Commons photographs by Rasbak and APK ([ATTRIBUTION.md](../ATTRIBUTION.md)) | CC BY-SA 3.0, CC BY-SA 4.0 | ship with attribution (the owner's call 5) |

### Open data

| Input | Source | License | Verdict |
|---|---|---|---|
| Buildings, water, land use, roads round the mill | [OpenStreetMap](https://www.openstreetmap.org/copyright), fetched by `tools/city/fetch_city.py` | ODbL 1.0 | ship with attribution; the derived city database is offered under ODbL (NOTICE). The app credits it on screen while the city is shown |
| Building heights | [3DBAG](https://3dbag.nl) by tudelft3d and 3DGI | CC BY 4.0 | ship with attribution (credited on screen and in ATTRIBUTION.md) |
| Ground elevation | [AHN](https://www.ahn.nl) via PDOK | CC0 1.0 | ship |
| The stored wind of 30 November (`app/src/sim/data/`) and the live sky and wind | [Open-Meteo](https://open-meteo.com) | CC BY 4.0; free API for non-commercial use | ship with attribution (the owner's call 6) |

### Code that ships in the app

| Input | License | Verdict |
|---|---|---|
| [three.js](https://threejs.org) 0.187 and the addons the app imports (glTF, KTX2 and HDR loaders, the meshopt decoder from [meshoptimizer](https://github.com/zeux/meshoptimizer)) | MIT | ship |
| [three-mesh-bvh](https://github.com/gkjohnson/three-mesh-bvh) 0.9 | MIT | ship |
| The [Basis Universal](https://github.com/BinomialLLC/basis_universal) transcoder, copied from three.js into `app/public/basis/` by the asset step | Apache-2.0 | ship with its notice (NOTICE) |
| Fonts | none shipped; the app uses the system's fonts | n/a |

### Build and development dependencies

- **npm, development only:** `npm ci` installs 35 packages: the 2 the app ships (above) and 33 for building and
  testing (Vite, TypeScript, Playwright, glTF Transform, gltfpack, meshoptimizer and their dependencies). Of the
  33, 24 are MIT, 5 Apache-2.0, 1 ISC and 1 BSD-3-Clause. The other 2 are `lightningcss` and its binary, under
  MPL-2.0: a CSS tool inside Vite, not distributed with anything built here. All are compatible with an MIT
  repository. Verdict: not shipped; fetched by `npm ci`.
- **Python** (`requirements.txt`): NumPy, SciPy, scikit-image, Numba (BSD); OpenCV and flatbuffers (Apache-2.0);
  Pillow (MIT-CMU); onnxruntime, jsonschema, pytest (MIT); soundfile (BSD); and their dependencies, all permissive.
  Verdict: not shipped; installed by pip.
- **The measuring extras** (`requirements-recon.txt`): pycolmap and PyTorch (BSD-3-Clause), torchvision, h5py,
  OmegaConf (BSD-3-Clause), kornia (Apache-2.0), einops and trimesh (MIT). `tools/track/setup-vendor.sh` clones
  [LightGlue](https://github.com/cvg/LightGlue) and [hloc](https://github.com/cvg/Hierarchical-Localization)
  (Apache-2.0), which fetch the [SuperPoint](https://github.com/magicleap/SuperPointPretrainedNetwork) weights
  (Magic Leap's license: non-commercial research only). Verdict: not shipped; fetched by the user (the owner's
  call 7).
- **Fetched by a tool at run time:** `tools/audio/analyse.py` downloads the Silero VAD model (MIT) from the
  faster-whisper repository; `tools/audio/prepare.py` downloads four CC0 recordings from Freesound
  (`app/public/audio/SOURCES.md`). Verdict: not shipped.
- **Tools:** Blender 5.2 (GPL), Basis Universal (Apache-2.0), COLMAP (BSD). Used, not shipped.

### Names

De Kat is the mill's name, used here to say what the model is. The mill's cat logo is not in the media (above), nor
is the Krommenie linoleum factory's K logo; that board keeps the word KROMMENIE, as it reads on the wall.

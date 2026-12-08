# De Kat audio sources

All seven runtime files are mono, 24 kHz, 16-bit PCM. This keeps decode portable on phones and lets the mill position each source in world space. The WAV bank totals 929,588 bytes. Media stays local. Rebuild from the project root with `python3 tools/audio/analyse.py data/capture-2026-11-30 local/audio`, then `python3 tools/audio/prepare.py local/audio app/public/audio`.

## The recordings

| Runtime file | Source | Treatment |
|---|---|---|
| runner.wav | IMG_2036, 6.60–9.72 s, beside the working runners | Recorded 22–172 Hz rumble plus random-phase 172–4500 Hz grit shaped by the same window's mean spectrum. Low-shelf correction centred below 83 Hz matches the full recording at the near-bed listener. Circular 240 ms crossfade. |
| tooth.wav | IMG_2037, 5.02–5.22 s, drive floor | Measured attack spectrum on a 65 ms noise impulse. The engine excites it afresh at each wooden-cog contact. |
| sail.wav | IMG_2039, 7.96–8.60 s, beneath the sails | Recording's energy envelope on air shaped by its mean spectrum, with 170/290 ms edge tapers. |
| wind.wav spectral reference | IMG_2044, 1.20–4.45 s, exposed stage facing the river | Spectral envelope only, applied to the CC0 wind recording below. |

These four measured windows come from the project's own footage (Imaginative Prompting). The CC0 dedications below cover only the outside sources.

## CC0 gap recordings

Each recordist's sound page links the [CC0 1.0 Universal dedication](https://creativecommons.org/publicdomain/zero/1.0/). The builder validates that link, the published HQ preview URL and the preview's SHA-256. The exact media URLs and hashes are in `tools/audio/prepare.py`. Downloads and page captures live in `local/audio/sources/`.

| Runtime file | Recording and excerpt | Source |
|---|---|---|
| creak.wav | Farm wood creaking, 12.48–13.16 s. Used at a passing sail. | [Wood Creak.wav — claretcanelon](https://freesound.org/people/claretcanelon/sounds/346140/) |
| thump.wav | Wood dropped onto a wooden floor, 7.805–8.43 s. A lowered pitch and the tub's resonance give the chisel impact its body. | [piece_of_wood_thrown_or_dropped.wav — vibe_crc](https://freesound.org/people/vibe_crc/sounds/59319/) |
| rope.wav | A hammock's hemp rope moving over a timber beam, 109.50–112.85 s. Looped friction supplies the brake groan and a brief strain at a sail pass. | [hamp rope creaks — 6polnic](https://freesound.org/people/6polnic/sounds/231438/) |
| wind.wav | Field recording in Nolde Forest, 34–46 s. Stage-matched spectral envelope, bass adjustment below 85 Hz and a 650 ms circular crossfade. | [Nolde Forest – Wind Through Trees.wav — movingplaid](https://freesound.org/people/movingplaid/sounds/165288/) |

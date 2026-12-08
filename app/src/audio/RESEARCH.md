# De Kat from the microphone

the iPhone footage supplies the runner and sail material. The clearest mechanical contrast is between the ground floor (IMG_2036, −29.1 dBFS RMS) and the stage facing the river (IMG_2044, −42.4 dBFS). These are digital recording levels. The phone's gain and distance to each source are unknown, so the levels cannot establish sound pressure in the building.

## Capture inventory

The table uses the first audio stream, a 48 kHz stereo mix. Levels are arithmetic-mid RMS. “Speech” is the percentage of 32 ms windows with a Silero v6 speech probability of at least 0.5 in either channel. The last column combines the shot inventory with the numerical review. A zero in the speech column gives no guarantee of a clear sample.

| IMG | Audio, s | RMS, dBFS | Speech, % | Source and use |
|---|---:|---:|---:|---|
| 2036 | 9.98 | −29.1 | 0.3 | Open working runners. Use 6.60–9.72 s for stone texture. |
| 2037 | 18.75 | −26.5 | 0.0 | Drive-floor wood, cam wheel and lantern. 5.02–5.22 s gives the spectral colour of a short attack. Several mechanisms share the room. |
| 2038 | 5.03 | −37.5 | 0.0 | Stage, close sail pass. Short reference for the broadband transient. |
| 2039 | 16.92 | −38.7 | 2.5 | Stage, sails overhead. 7.96–8.60 s contains an energy rise centred near 8.29 s. |
| 2040 | 8.64 | −42.9 | 2.2 | Stage, tail side. Wind reference beyond 2.18 s. |
| 2041 | 5.33 | −41.4 | 0.0 | Stage and brake rope. Ambient reference, no identified brake stop. |
| 2042 | 3.31 | −42.7 | 0.0 | Stage deck and winding gear. Short wind reference. |
| 2043 | 5.10 | −41.9 | 0.0 | Stage facing the Zaan. Outdoor wind and distant activity. |
| 2044 | 4.59 | −42.4 | 0.0 | River-facing stage. Wind-spectrum reference 1.20–4.45 s. |
| 2045 | 6.63 | −43.1 | 23.6 | Winding wheel and visitors. Exclude from the library. |
| 2046 | 5.93 | −45.3 | 0.0 | Thatch and tail, quiet stage reference. |
| 2051 | 11.35 | −45.3 | 0.0 | Stage and sail details. Reference only. |
| 2052 | 91.88 | −27.7 | 6.8 | Walk from stage to drive floor. Changing perspective and visitor speech. |
| 2053 | 109.50 | −26.0 | 6.8 | Walk among runners, tub and exhibits. No isolated, confirmed chisel stroke. |
| 2054 | 6.61 | −27.3 | 0.0 | Pigment display. Interior reference, mixed with room activity. |
| 2066 | 5.03 | −45.7 | 0.0 | Across the water. Visual rotor-speed reference, distant outdoor audio. |

For asset selection the stricter threshold is 0.15, with a 256 ms guard on each side of any suspect frame. The selected runner, gear and sail windows clear that guard. Only the runner's low band enters as a continuous recording. The higher stone texture, sail air and gear attack preserve a window's measured spectrum using random phase, removing coherent speech and fixing the repetition rate independently of the loop. Neither walk-through is used as a sample.

## What the spectra and envelopes show

* **Stone.** Within 20–180 Hz, IMG_2036's 10th, 50th and 90th cumulative energy percentiles are 46, 73 and 149 Hz. The 20–80 and 80–180 Hz bands are −38.9 and −39.4 dBFS. The surrounding wood and room are louder at 180–500 Hz (−32.8 dBFS). These numbers describe the mic beside a working pair, with the rest of the mill in the room.
* **Wind.** IMG_2044 measures −46.5, −45.8, −50.9 and −58.7 dBFS in the 20–80, 80–180, 180–500 and 500–1800 Hz bands. The exposed iPhone captures considerable low-frequency buffeting. Use this shape for calibration.
* **Sails.** The independent visual measurement of IMG_2066 gives 5–6.5 rpm, or 2.31–3.00 s per pass. IMG_2039's 800–3200 Hz envelope has its strongest positive lag peak at 2.30 s (Pearson r = 0.186). The other bands favour 3.78–3.97 s, and IMG_2038 covers only about two passes. The audio is weak corroboration at the fast end. The rotor phase determines the runtime timing. IMG_2066 was filmed about 26 minutes later.
* **Gears.** At 5–6.5 sail rpm, 65 brake-wheel cogs give 5.42–7.04 contacts/s. The 15-stave lantern on the 65/32 upright gives 2.54–3.30 contacts/s per engaged stone wheel. The 21-cog lower wallower gives 3.55–4.62 contacts/s at the chopping drive. In IMG_2037 the drive-floor envelope peaks at 4.27, 2.72 and 2.61 Hz in the 180–800 Hz band, and at 3.89 Hz in the 800–3200 Hz band. The audio mixes all wheels, voices and footsteps, and does not resolve an isolated cap gear above the floor. IMG_2036's separate visual spindle estimate of ~3.3 rpm implies ~8.7 sail rpm at the runner shot.
* **Brake and chisel.** No stop or identified loaded chisel impact in the recordings establishes either sound's absolute level. Their material and envelopes are reconstructions. Timing and braking power come from the simulation.

## Reproduce the capture measurements

From the project root, run `python3 tools/audio/analyse.py data/capture-2026-11-30 local/audio` (FFmpeg, NumPy, SciPy, soundfile, Pillow and ONNX Runtime CPU). The script extracts each stereo track, fetches checksum-pinned Silero v6 weights, and writes one labelled log-frequency spectrogram per clip under `local/audio/spectra/`. Full-clip band levels use 8192-sample Welch spectra. For timing, 10 ms band-energy windows are correlated across lags 0.7–4 s, and a Hann periodogram of their log energy gives modulation peaks from 2–12 Hz. Results and guarded low-speech windows are in `local/audio/measurements.json`. Shot descriptions and the independent motion measurements are in `docs/footage.md`.

## App wiring

Import `createMillAudio` and `resumeMillAudioOnGesture` from `src/audio/index.ts`. The app owns one AudioContext. To start on a dedicated sound button, create or resume the context directly in its click handler, before any await. If the app prepares a suspended context ahead of the tap, attach `resumeMillAudioOnGesture(ctx)` and call its returned cleanup on teardown. Use `createMillAudio(ctx, sim.snapshot(), ctx.listener)` and handle its `ready` promise, which fetches and decodes the seven samples. Each animation frame calls `audio.update(elapsedSeconds, sim.snapshot(), worldCameraPose)`. The pose accepts the tour's position/quaternion vectors. `setVolume(0…1)` and `setMuted(boolean)` ramp the mix. Initialise any slider from the exported `DEFAULT_MILL_VOLUME` (0.39). The graph starts at digital silence and reaches 95% of its default trim in 0.39 s. `dispose()` stops sources and disconnects the graph. Context closure belongs to the app. A fetch or decode failure rejects `ready`, and the graph disconnects its nodes.

All machinery uses separate HRTF emitters in glTF metres. The sail-pass emitter follows the cap and sits at the bottom of the sail sweep, beside the stage. Independent runner beds and gear contacts retain their locations. The diffuse wind bed grows with the hub wind and is sheltered under the stage. Resume from a long frame skips stale impacts. The optional fourth argument of `update` schedules an offline frame on the Web Audio clock.

## Offline render gate · 30 November 2026

Each scenario runs the actual 240 Hz mill simulation, feeds snapshots to the production graph at 60 Hz and renders 20 s of 44.1 kHz stereo PCM. Runs used Chrome for Testing and WebKit on macOS. The harness forbids constructing a real-time AudioContext. All measurements were made from files, with zero playback.

| Scenario and listener | Integrated LUFS at startup volume | True peak, dBTP at startup volume | True peak, dBTP at maximum volume | Greatest transient above bed, dB |
|---|---:|---:|---:|---:|
| Braked idle, wind on stage | −23.1 | −15.6 | −7.6 | 9.20 |
| Bft 4, beside the south runner | −24.4 | −15.4 | −7.4 | 11.82 |
| Bft 5, both stone pairs working | −23.8 | −14.7 | −6.9 | 11.63 |
| Brake applied, inside the cap | −23.2 | −15.1 | −7.1 | 9.46 |
| Chisels engaged, beside the tub | −23.8 | −14.9 | −7.0 | 11.54 |

The table gives the highest true peak across the two browsers and the greatest transient across both browsers and both volume settings. FFmpeg's EBU R128 meter supplied integrated loudness and true peak. For the transient measurement, each ear's highest 4× oversampled peak in each 20 ms block is compared to that ear's preceding 1 s RMS bed. The first second uses its own RMS as the reference. At startup volume the hottest first 20 ms was −66.6 dBFS. The runtime master uses a linked compressor ahead of the user trim and a 4× oversampled soft limiter after it. The default 0.39 trim retains about 8.2 dB of user-adjustable level above the startup setting. Maximum-volume integrated loudness was −16.2 to −14.9 LUFS.

The mean wind at 10 m was set to 6.2 m/s (Bft 4) or 9.0 m/s (Bft 5). Each case includes seeded turbulence and a 1.2 m/s gust beginning at 4 s. The Bft 4 case uses half cloth and one engaged runner pair, giving 5.80–6.19 sail rpm at a constant test charge of 4200 Nm per engaged spindle. Bft 5 uses full cloth and both pairs, reaching 12.26 rpm from 8.50. Weather, camera and charge are test conditions. The recordings cover several different moments of an actual visit.

### Spectra and timing

| Measurement | Field or mechanical reference | From rendered PCM |
|---|---|---|
| Stone, 20–180 Hz energy percentiles (10/50/90%) | IMG_2036 ground floor, 46.2 / 73.3 / 149.1 Hz | Bft 4 isolated south runner, 48.6 / **75.8** / 128.7 Hz. Full bedside mix median 78.4 Hz. The high end of the isolated rumble is narrower than the recording. |
| Wind, same low-band percentiles | IMG_2044 exposed stage, 45.6 / 82.6 / 150.1 Hz | Idle on stage, 43.7 / **86.8** / 155.2 Hz. |
| Sail interval | Visual 2.31–3.00 s, with a weak stage audio lag at 2.30 s | **2.453–2.573 s** between complete whoosh peaks. Seven complete crests. The eighth pass starts at 19.942 s and its crest falls beyond the 20 s file. |
| Cap mesh | 5.42–7.04 Hz from recorded visual speed and 65 teeth | **6.521 Hz**, 130 peaks. Mean from simulated shaft angle is 6.521 Hz. |
| Lantern to south stone | 2.54–3.30 Hz by ratio, with drive-floor modulation near 2.61 and 2.72 Hz | **3.056 Hz**, 61 peaks. Mean from shaft angle is 3.056 Hz. |
| Lower wallower to cam wheel | 3.55–4.62 Hz by ratio. IMG_2037 has modulation at 3.89 and 4.27 Hz | **4.279 Hz**, 85 peaks. Mean from shaft angle is 4.279 Hz. |
| Chisels | 19 individual simulator impact-counter increments. The field recording has no isolated identified strike | **19 distinct thumps**, 0.937–1.170 s apart. Largest interval error 6.7 ms. |

These rates are measured by peak-picking the RMS envelopes of isolated PCM layers. Mechanical predictions are calculated separately from the unwrapped angles and counters. The diagnostic renders silence the other samples and isolate the selected mesh at the telemetry input. At an otherwise identical camera orientation the isolated runner fell from −26.95 dBFS RMS at the bed to −47.03 dBFS RMS outdoors, a 20.08 dB drop. In the brake scenario the lever drops at 2.0 s and rotor speed first reads zero at 9.1 s on the 100 ms trace. The isolated friction track reaches all-zero PCM by one second after the stop. The cap mix retains wind.

### Reproduction

From the project root, with the asset bank prepared, run the renderer through the channel queue. The harness starts a private loopback server and closes it after the run. Each browser writes five default mixes, five maximum-volume mixes and eight diagnostic renders, plus their telemetry and a machine-readable gate report.

```sh
python3 ../pipelines/lyric-video/tools/gpu.py run --who the sound work --label "windmill offline audio" -- node tools/audio/render.mjs local/audio/renders
python3 tools/audio/check_renders.py local/audio/renders
python3 ../pipelines/lyric-video/tools/gpu.py run --who the sound work --label "windmill offline WebKit audio" -- node tools/audio/render.mjs local/audio/renders/webkit --webkit
python3 tools/audio/check_renders.py local/audio/renders/webkit
node --test app/src/audio/*.test.ts
```

Phone speaker response, physical-device audio unlock and the listening judgment remain unverified. App wiring is owned by the engine lane.

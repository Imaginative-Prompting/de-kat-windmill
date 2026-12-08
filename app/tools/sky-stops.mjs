// node tools/sky-stops.mjs <sky.hdr> --lighting <lighting.json> --stops <sky-stops.ts> [--target <sky-target.json>]
//                          [--preset id] [--write]
// The visible sky and the preset's air, derived from the sky HDR that lights the scene (release 12; the review,
// 5 Dec: "KEEP the dome ... but DERIVE its stops from the balanced HDR, so the sky you see and the light it casts can't
// disagree ... Generate the stops with a tool from the HDR file (no hand-typed hex), so the next balance regenerates
// them"; later the same day: "generate the dome from it with no gain"). From the HDR (tools/sky-hdr.mjs) and the preset's
// backgroundIntensity and toneMappingExposure:
//  - the dome's stops (sky.ts): at each stop the HDR's azimuth-averaged sky over the band round it, as the screen shows
//    it (Neutral, sRGB), since the dome is drawn untoned; below the horizon, the lowest band;
//  - the preset (preset.threejs in --lighting): aerial.color and fog.color = the horizon's light before the tone mapping
//    (environment.ts divides the air's colour by the exposure and the surfaces tone-map it, so far things fade into
//    exactly the dome's horizon); hemisphere.skyColor = the HDR's up-facing irradiance hue, sun.color = its brightest
//    1%'s hue, each at the old colour's luminance (the lights' strengths stay; only their hue follows the sky); and the
//    file's footage_sky_reference = the gates the sky is judged by (--target), which tune nothing.
// The eye's white balance (white-balance.ts) then acts on the dome, the air and everything else alike. Prints
// everything; writes --stops (a generated .ts: SKY_STOPS and SKY_SOURCE, the HDR's sha256) and --lighting only with
// --write (the preset through Python's json, so its own formatting stays). Every target is explicit (a tool that
// writes data never defaults to where it runs). Exit 2 on bad input.
import { execFileSync } from "node:child_process";
import { readFileSync, writeFileSync } from "node:fs";
import { basename, resolve } from "node:path";
import { bandMean, brightest, display, hexOf, linear, ratios, readHdr, rgbOf, upIrradiance } from "./sky-hdr.mjs";

const [file, ...rest] = process.argv.slice(2);
const opt = (k) => { const i = rest.indexOf(`--${k}`); return i >= 0 ? rest[i + 1] : null; };
const need = ["lighting", "stops"].filter((k) => !opt(k));
if (!file || need.length) { console.error(`usage: node tools/sky-stops.mjs <sky.hdr> --lighting <lighting.json> --stops <sky-stops.ts> [--target <sky-target.json>] [--preset id] [--write]${need.length ? ` (missing --${need.join(", --")})` : ""}`); process.exit(2); }
const write = rest.includes("--write");
const lightingFile = resolve(opt("lighting")), stopsFile = resolve(opt("stops"));
const lighting = JSON.parse(readFileSync(lightingFile, "utf8"));
const presetId = opt("preset") ?? lighting.default_preset, preset = lighting.presets.find((p) => p.id === presetId);
if (!preset) { console.error(`sky-stops: no preset "${presetId}" in ${lightingFile}`); process.exit(2); }
const t = preset.threejs;
// The HDR must be the one the preset names (the app loads that file for its light).
if (basename(t.hdri_url) !== basename(file)) { console.error(`sky-stops: ${file} is not the preset's sky (${t.hdri_url})`); process.exit(2); }
// The gates the sky is judged by (tools/sky-check.mjs), recorded in the preset's footage_sky_reference; they tune nothing.
const target = opt("target") ? JSON.parse(readFileSync(resolve(opt("target")), "utf8")) : null;
if (opt("target") && !target.gates) { console.error(`sky-stops: ${opt("target")} has no gates`); process.exit(2); }
const luma = (c) => 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
const toSrgb = (v) => 255 * (v <= 0.0031308 ? 12.92 * v : 1.055 * Math.min(1, v) ** (1 / 2.4) - 0.055);

const hdr = readHdr(file);
const bg = (a, b) => bandMean(hdr, a, b).map((v) => v * t.backgroundIntensity); // the sky's light before the tone mapping
const shown = (a, b) => display(bandMean(hdr, a, b), t.backgroundIntensity, t.toneMappingExposure);
// The dome: every stop the HDR's azimuth-averaged band round it, as the screen shows it (no gain, no target: the
// review, 5 Dec, "generate the dome from it with no gain"); below the horizon the lowest band's colour.
const BANDS = [[-90, 0, 5], [2.5, 0, 5], [7.5, 5, 10], [12.5, 10, 15], [17.5, 15, 20], [22.5, 20, 25], [27.5, 25, 30], [35, 30, 40], [45, 40, 50], [55, 50, 60], [67.5, 60, 75], [82.5, 75, 90], [90, 80, 90.001]];
const stops = BANDS.map(([e, a, b]) => [e, hexOf(shown(a, b))]);
const horizon = stops[1][1];
// The air (environment.ts: its colour's linear light, divided by the exposure, is mixed in before the tone mapping):
// the horizon's light before the tone mapping, so the far air tone-maps to exactly the dome's horizon.
const airLin = bg(0, 5).map((v) => v * t.toneMappingExposure);
if (Math.max(...airLin) > 1) console.error(`sky-stops: WARNING the air's colour clips (${airLin.map((v) => v.toFixed(3)).join(", ")} > 1): the horizon is brighter than a hex can hold`);
const air = hexOf(airLin.map(toSrgb));
// The lights keep their luminance (linear), take the sky's hue.
const atLuminanceOf = (hueLin, oldHex) => {
  const old = rgbOf(oldHex).map(linear), y = luma(old) / luma(hueLin);
  return hexOf(hueLin.map((v) => toSrgb(v * y)));
};
const hemi = atLuminanceOf(upIrradiance(hdr), t.hemisphere.skyColor), sun = atLuminanceOf(brightest(hdr).linear, t.sun.color);

console.log(`HDR ${file} (sha256 ${hdr.sha256.slice(0, 12)}); preset ${presetId} (background x${t.backgroundIntensity}, exposure ${t.toneMappingExposure})`);
console.log(`horizon ${horizon} on the dome (B/R ${ratios(rgbOf(horizon)).BR} G/R ${ratios(rgbOf(horizon)).GR}); the air ${air}, its light before the tone mapping`);
for (const [e, h] of stops) console.log(`  stop ${String(e).padStart(5)} deg ${h}  B/R ${ratios(rgbOf(h)).BR} G/R ${ratios(rgbOf(h)).GR}`);
const changes = { "aerial.color": [t.aerial?.color, air], "fog.color": [t.fog?.color, air], "hemisphere.skyColor": [t.hemisphere.skyColor, hemi], "sun.color": [t.sun.color, sun] };
for (const [k, [a, b]] of Object.entries(changes)) console.log(`  ${presetId}.${k}: ${a} -> ${b}`);
if (!write) { console.log("(dry run: --write writes the stops and the preset)"); process.exit(0); }

const stamp = new Date().toISOString().replace(/\.\d+Z$/, "Z");
const ts = `// GENERATED by tools/sky-stops.mjs (${stamp}); never edit by hand. Re-run it whenever the sky HDR changes:
//   node tools/sky-stops.mjs public/env/hdri/${basename(file)} --lighting ../assets/env/lighting.json --stops src/render/sky-stops.ts \\
//     --target ../assets/env/sky-target.json --write
// The dome's stops (sky.ts) from ${basename(file)} (sha256 ${hdr.sha256}), preset ${presetId}: each stop is its
// azimuth-averaged sky over the band round it as the screen shows it (x${t.backgroundIntensity}, exposure ${t.toneMappingExposure}, Neutral, sRGB), no
// gain; below the horizon its lowest band. The preset's air is the horizon's light before the tone mapping (${air}).
// src/render/sky.test.ts checks the HDR in public/env/hdri is this one.

/** Where the stops came from. */
export const SKY_SOURCE = { hdr: ${JSON.stringify(basename(file))}, sha256: ${JSON.stringify(hdr.sha256)}, preset: ${JSON.stringify(presetId)}, horizon: ${JSON.stringify(horizon)}, air: ${JSON.stringify(air)} } as const;

/** [elevation in degrees, sRGB colour], ascending; [1] is the horizon (main.ts: the water's far shore). */
export const SKY_STOPS: [number, string][] = [
${stops.map(([e, h]) => `  [${e}, ${JSON.stringify(h)}],`).join("\n")}
];
`;
writeFileSync(stopsFile, ts);
// The preset is rewritten by Python's json (load, set, dump with indent 2), as blender/props/build_lighting.py writes it:
// its floats (25.0) and escapes survive, so the diff shows only what changed (a JavaScript rewrite reformats numbers).
const patch = {
  preset: presetId,
  set: { "aerial.color": t.aerial ? air : null, "fog.color": t.fog ? air : null, "hemisphere.skyColor": hemi, "sun.color": sun },
  footage_sky_reference: {
    method: "the sky against the white paint in the same frame (a phone white-balances each shot, one gain on everything): the gates in assets/env/sky-target.json, (A) lit white paint B/R and (B) sky B/R over paint B/R in the cleanly exposed frames (the review, 5 Dec 2026). IMG_2065's absolute sample (source_file, upper_sky, horizon_sky) is kept as measured, no longer a target. The dome, the air and the lights' hues are derived from the HDR with no gain (app/tools/sky-stops.mjs).",
    decided: target?.decided ?? null, gates: target?.gates ?? null, source: target ? "assets/env/sky-target.json" : null,
    derived: { by: "app/tools/sky-stops.mjs", at: stamp, hdr_sha256: hdr.sha256, horizon, air },
  },
};
execFileSync("python3", ["-I", "-c", `
import json, sys
f = sys.argv[1]; patch = json.load(sys.stdin); d = json.load(open(f))
t = next(p for p in d["presets"] if p["id"] == patch["preset"])["threejs"]
for k, v in patch["set"].items():
    if v is None: continue
    a, b = k.split(".")
    t[a][b] = v
# Added to what is there: IMG_2065's measured sample (source_file, upper_sky, horizon_sky, note; blender/props/
# build_lighting.py wrote it, render_lit_test.py prints it) stays, as measured, no longer a target.
d["footage_sky_reference"] = {**d.get("footage_sky_reference", {}), **patch["footage_sky_reference"]}
open(f, "w").write(json.dumps(d, indent=2) + "\\n")
`, lightingFile], { input: JSON.stringify(patch), stdio: ["pipe", "inherit", "inherit"] });
console.log(`wrote ${stopsFile} and ${lightingFile}`);

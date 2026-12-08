// node tools/sky-colours.mjs <sky.hdr> [--lighting ../assets/env/lighting.json] [--preset overcast_30nov] [--json out.json]
// The sky HDR's own colours (release 12; the review, 5 Dec: the HDR is white-balanced to the frames, and the dome's
// stops and the preset's air are derived from it by tools/sky-stops.mjs). Prints, per elevation band (0..5, 5..15, 15..40,
// 40..90 degrees) and for the up-facing hemisphere's cosine-weighted irradiance (a HemisphereLight's sky colour), the
// mean linear radiance and how the background would show it (x backgroundIntensity, x toneMappingExposure, Neutral,
// sRGB), with B/R and G/R; the brightest 1% of the upper sky (the sun's side of an overcast); and the preset's current
// colours with their ratios. Pure arithmetic on the file (tools/sky-hdr.mjs).
import { readFileSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";
import { bandMean, brightest, display, hexOf, lightHex, linear, ratios, readHdr, rgbOf, upIrradiance } from "./sky-hdr.mjs";

const [file, ...rest] = process.argv.slice(2);
const opt = (k, d) => { const i = rest.indexOf(`--${k}`); return i >= 0 ? rest[i + 1] : d; };
if (!file) { console.error("usage: node tools/sky-colours.mjs <sky.hdr> [--lighting lighting.json] [--preset id] [--json out.json]"); process.exit(2); }
const lighting = JSON.parse(readFileSync(resolve(opt("lighting", resolve(import.meta.dirname, "../../assets/env/lighting.json"))), "utf8"));
const preset = lighting.presets.find((p) => p.id === opt("preset", lighting.default_preset));
if (!preset) { console.error(`sky-colours: no preset "${opt("preset", lighting.default_preset)}"`); process.exit(2); }
const t = preset.threejs, hdr = readHdr(file);
const r3 = (c) => c.map((v) => +v.toFixed(4)), r1 = (c) => c.map((v) => +v.toFixed(1));
const out = { file: resolve(file), sha256: hdr.sha256, size: [hdr.width, hdr.height], preset: preset.id, backgroundIntensity: t.backgroundIntensity, toneMappingExposure: t.toneMappingExposure, bands: [], preset_colours: {} };
console.log(`${file} (sha256 ${hdr.sha256.slice(0, 12)}): ${hdr.width} x ${hdr.height}; preset ${preset.id} (background x${t.backgroundIntensity}, exposure ${t.toneMappingExposure}, ${t.toneMapping})`);
for (const [a, b] of [[0, 5], [5, 15], [15, 40], [40, 90]]) {
  const lin = bandMean(hdr, a, b), shown = display(lin, t.backgroundIntensity, t.toneMappingExposure);
  out.bands.push({ elevation_deg: [a, b], linear: r3(lin), linearRatios: ratios(lin), shown_srgb: r1(shown), shownHex: hexOf(shown), shownRatios: ratios(shown) });
  console.log(`sky ${String(a).padStart(2)}..${String(b).padStart(2)} deg: linear [${r3(lin).join(", ")}] B/R ${ratios(lin).BR} G/R ${ratios(lin).GR}; shown ${hexOf(shown)} [${r1(shown).join(", ")}] B/R ${ratios(shown).BR} G/R ${ratios(shown).GR}`);
}
const E = upIrradiance(hdr);
out.hemisphere = { linear: r3(E), linearRatios: ratios(E), lightHex: lightHex(E) };
console.log(`up-facing irradiance / pi: linear [${r3(E).join(", ")}] B/R ${ratios(E).BR} G/R ${ratios(E).GR}; as a light colour ${lightHex(E)}`);
const B = brightest(hdr);
out.brightest = { linear: r3(B.linear), linearRatios: ratios(B.linear), azimuth_u_deg: +B.azimuth_u_deg.toFixed(1), elevation_deg: +B.elevation_deg.toFixed(1), lightHex: lightHex(B.linear) };
console.log(`brightest 1% of the upper sky: linear [${r3(B.linear).join(", ")}] B/R ${ratios(B.linear).BR} G/R ${ratios(B.linear).GR}, at the file's azimuth ${out.brightest.azimuth_u_deg} deg, elevation ${out.brightest.elevation_deg} deg; as a light colour ${out.brightest.lightHex}`);
const named = { "aerial.color": t.aerial?.color, "fog.color": t.fog?.color, "hemisphere.skyColor": t.hemisphere?.skyColor, "hemisphere.groundColor": t.hemisphere?.groundColor, "sun.color": t.sun?.color };
for (const [k, hex] of Object.entries(named)) {
  if (!hex) continue;
  const s8 = rgbOf(hex), lin = s8.map(linear);
  out.preset_colours[k] = { hex, srgbRatios: ratios(s8), linearRatios: ratios(lin) };
  console.log(`preset ${k} ${hex}: sRGB B/R ${ratios(s8).BR} G/R ${ratios(s8).GR}; linear B/R ${ratios(lin).BR} G/R ${ratios(lin).GR}`);
}
if (opt("json")) writeFileSync(resolve(opt("json")), JSON.stringify(out, null, 1) + "\n");

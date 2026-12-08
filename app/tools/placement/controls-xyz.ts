// node tools/placement/controls-xyz.ts --labels <spec/placement> --sheets <review/placement> <shipped.glb> <camera ...|--all>
// One-off (the review, 1 Dec): turns each control's MODEL side from a pixel read off app.png into the feature's world
// position, "model_xyz" (Blender world, m), so a re-solve never makes a control stale: the pixel is ray-cast onto its
// "on" node through the camera app.png was rendered at (<sheets>/<camera>/objects.json). The label keeps the pixel,
// gains model_xyz and loses "model". Writes the named cameras' label files in place, so it takes both folders and the
// cameras explicitly (no defaults). It refuses a camera whose app.png is older than its objects.json (the render isn't
// of the camera as solved now) or whose census was made from another GLB, and leaves a control whose pixel misses its
// node as it was (reported: re-read it).

import { createHash } from "node:crypto";
import { existsSync, readFileSync, readdirSync, statSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { loadModel, setState } from "../clash/analyze.ts";
import { castBlender, imageSize, isLabelFile } from "./check.ts";

const args = process.argv.slice(2), opt = (k: string) => { const i = args.indexOf(`--${k}`); return i >= 0 ? args[i + 1] : null; };
const labels = opt("labels"), sheets = opt("sheets");
const rest = args.filter((a, i) => !a.startsWith("--") && !["--labels", "--sheets"].includes(args[i - 1] ?? ""));
const [glb, ...named] = rest;
if (!labels || !sheets || !glb || (!named.length && !args.includes("--all"))) {
  console.error("usage: node tools/placement/controls-xyz.ts --labels <dir> --sheets <dir> <shipped.glb> <camera ...|--all>");
  process.exit(2);
}
const model = await loadModel(resolve(glb), fileURLToPath(new URL("../../../spec/drive.json", import.meta.url)));
const glbSha = createHash("sha256").update(readFileSync(glb)).digest("hex");
const files = readdirSync(labels).filter(isLabelFile);
let converted = 0, missed = 0, refused = 0;
for (const f of files) {
  const path = join(labels, f), L = JSON.parse(readFileSync(path, "utf8"));
  if (!args.includes("--all") && !named.includes(L.camera)) continue;
  const todo = (L.controls ?? []).filter((k: { model?: unknown; model_xyz?: unknown }) => k.model && !k.model_xyz);
  if (!todo.length) { console.log(`${L.camera}: nothing to convert`); continue; }
  const dir = join(sheets, L.camera), meta = join(dir, "objects.json"), app = join(dir, "app.png"), cen = join(dir, "census.json");
  if (!existsSync(meta) || !existsSync(app)) { console.log(`${L.camera}: REFUSED: no outline pass (objects.json, app.png)`); refused++; continue; }
  if (statSync(app).mtimeMs < statSync(meta).mtimeMs) { console.log(`${L.camera}: REFUSED: app.png is older than objects.json (re-run placement-sheet.py, re-read the pixels)`); refused++; continue; }
  const census = existsSync(cen) ? JSON.parse(readFileSync(cen, "utf8")) : null;
  if (!census || census.glb_sha256 !== glbSha) { console.log(`${L.camera}: REFUSED: its census isn't of this GLB (re-run the outline pass)`); refused++; continue; }
  const m = JSON.parse(readFileSync(meta, "utf8")), c = m.camera, [W, H] = imageSize(m.frame);
  setState(model, { sailDeg: c.sailDeg, capYawDeg: c.capYawDeg, label: L.camera });
  for (const k of todo) {
    const xyz = castBlender(model, c, k.model, W, H, k.on);
    if (!xyz) { console.log(`${L.camera}: control on ${k.on} at ${k.model}: the pixel misses ${k.on}: left as it was (re-read it)`); missed++; continue; }
    k.model_xyz = xyz.map((v) => +v.toFixed(4));
    delete k.model;
    converted++;
  }
  writeFileSync(path, JSON.stringify(L, null, 2) + "\n");
  console.log(`${L.camera}: ${todo.length} controls; model_xyz ${todo.filter((k: { model_xyz?: unknown }) => k.model_xyz).map((k: { model_xyz: number[] }) => `[${k.model_xyz.join(", ")}]`).join(" ")}`);
}
console.log(`controls-xyz: ${converted} converted, ${missed} left (pixel misses its node), ${refused} cameras refused`);
process.exit(missed || refused ? 1 : 0);

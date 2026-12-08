// The asset step (docs/contract.md): copy ../blender/out/*.glb into public/models/ (ignored by git). Never writes in
// blender/. APFS clones (cp -c) when it can, so a big GLB costs no disk.
import { copyFileSync, constants, existsSync, mkdirSync, readFileSync, readdirSync, statSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { registerBoarding } from "./register-boarding.mjs";
import { registerPlinth } from "./register-plinth.mjs";
import { registerWetStage } from "./register-wet-stage.mjs";
import { registerReed, registerRelief } from "./surface-relief.mjs";
import { DUST, MAPS, gltfMeshes, materialFailures, usedPicks } from "../src/render/library-map.ts";
import { densityFailures } from "../src/render/uv-density.ts";
import { uvDensities } from "./uv-density.ts";
import { fileURLToPath } from "node:url";
import { takePackLock } from "../../tools/pack/lock.mjs";
import { writeTargetProblems } from "./public-guard.ts";
import { getPriority, setPriority } from "node:os";
import { nightBakeFiles } from "./night-bake-files.ts";

const app = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const src = resolve(app, "../blender/out");
const dst = join(app, "public/models");
// Only into this checkout's own public/ (tools/public-guard.ts; 2 Dec: a lane's run wrote main's library.json and
// ship.json through its symlinked textures/).
{
  const problems = writeTargetProblems(app);
  if (problems.length) {
    console.error(`assets: refusing to run: ${problems.join("; ")}. This checkout's public/ folders that the asset step writes must be its own (copy or unlink them).`);
    process.exit(1);
  }
}
mkdirSync(dst, { recursive: true });
// The app reads models/index.json to know what it can load (so it never probes for a missing file).
const writeIndex = () => {
  const models = readdirSync(dst).filter((f) => f.endsWith(".glb")).sort();
  writeFileSync(join(dst, "index.json"), JSON.stringify({ models }, null, 2) + "\n");
  return models;
};
// Two ways in: a Blender build in ../blender/out (packed here), or the downloaded media (npm run media), whose packed model
// is already in public/models. With neither, the app draws its stand-in.
const fromBlender = existsSync(src);
if (!fromBlender) {
  if (!existsSync(join(dst, "mill-grey.glb"))) {
    writeIndex();
    console.log("assets: no blender/out and no downloaded media (npm run media); the app uses its stand-in");
    process.exit(0);
  }
  console.log("assets: no blender/out; using the downloaded model in public/models");
}
// The shipped model goes through the packer's clash-safe packer (tools/pack/pack.mjs, WP-31): it picks the
// smallest pack the clash gate passes on the exact output bytes (checked against the source with --reference) and exits
// nonzero otherwise, which fails this step and the build. It is CPU work at nice 10, never on the GPU queue, and one pack
// runs at a time across every session (tools/pack/lock.mjs): this step takes the lock BEFORE it checks the stamp, so a
// run that waited behind another session's pack of the same source finds it done and skips it. Other GLBs (not shipped)
// are copied as they are. The pack is redone when the source, the packer or the clash gate changes (a stamp beside it).
const SHIPPED = "mill-grey.glb";
// The whole step is CPU work (the pack, the bake cut-downs, the track fit): at nice 10, which every child inherits, so the
// machine's interactive work (the desktop, a render) keeps the CPU first.
try { setPriority(Math.max(getPriority(), 10)); } catch { /* already lower, or not allowed: run as is */ }
let n = 0;
const sha = (f) => createHash("sha256").update(readFileSync(f)).digest("hex");
const codeHash = () => {
  const h = createHash("sha256");
  for (const dir of [resolve(app, "../tools/pack"), join(app, "tools/clash")]) {
    if (!existsSync(dir)) continue;
    for (const f of readdirSync(dir).sort()) if (/\.(mjs|ts|json)$/.test(f)) h.update(f).update(readFileSync(join(dir, f)));
  }
  return h.digest("hex");
};
for (const f of fromBlender ? readdirSync(src).filter((f) => f.endsWith(".glb")) : []) {
  const a = join(src, f), b = join(dst, f);
  if (f === SHIPPED) {
    const stampFile = join(dst, `${f}.pack.json`);
    const want = { source: sha(a), code: codeHash() };
    const fresh = () => {
      const stamp = existsSync(stampFile) ? JSON.parse(readFileSync(stampFile, "utf8")) : null;
      return existsSync(b) && stamp?.source === want.source && stamp?.code === want.code && stamp?.packed === sha(b);
    };
    if (fresh()) continue;
    const release = takePackLock(`assets ${b}`);
    try {
      if (fresh()) { console.log(`assets: ${f} already packed for this source (another run did it while this one waited)`); continue; }
      console.log(`assets: packing ${f} with tools/pack/pack.mjs (the clash gate runs on the result)…`);
      execFileSync(process.execPath, [resolve(app, "../tools/pack/pack.mjs"), a, b], { stdio: "inherit" });
      writeFileSync(stampFile, JSON.stringify({ ...want, packed: sha(b), by: "tools/pack/pack.mjs", when: new Date().toISOString() }, null, 1) + "\n");
      console.log(`assets: ${f} packed ${(statSync(a).size / 1e6).toFixed(2)} → ${(statSync(b).size / 1e6).toFixed(2)} MB, clash gate passed`);
    } finally { release(); }
  } else {
    if (existsSync(b) && statSync(b).mtimeMs >= statSync(a).mtimeMs && statSync(b).size === statSync(a).size) continue;
    copyFileSync(a, b, constants.COPYFILE_FICLONE);
    console.log(`assets: ${f} copied as it is (not shipped)`);
  }
  n++;
}
// Fit the camera tracks to each model once, here, so the app doesn't on a phone (src/tour/bake-tracks.ts).
for (const f of readdirSync(dst).filter((f) => f.endsWith(".glb"))) {
  const glb = join(dst, f), baked = join(dst, f.replace(/\.glb$/, ".tracks.json"));
  if (existsSync(baked) && statSync(baked).mtimeMs >= statSync(glb).mtimeMs && statSync(baked).mtimeMs >= newestSource()) continue;
  try {
    execFileSync(process.execPath, [join(app, "src/tour/bake-tracks.ts"), glb, baked], { stdio: ["ignore", "inherit", "pipe"] });
  } catch (e) {
    // Not fatal: the app fits the tracks at load when there's no bake for a model.
    console.log(`assets: couldn't bake tracks for ${f}: ${String(e.stderr ?? e.message).trim().split("\n").find((l) => /Error/.test(l)) ?? "see above"}`);
  }
}
// The stage gate's reach zones (tools/gate-zones.ts; contract "The stage gate"), for the shipped model when it has a
// hinged gate: re-made when the model, the tool or the rule changes. The tool fails the step if the OPEN gate is within
// reach of the sails or the tail at any cap yaw.
{
  const glb = join(dst, SHIPPED), out = join(dst, SHIPPED.replace(/\.glb$/, ".gate.json"));
  const sources = ["tools/gate-zones.ts", "src/model/gate.ts", "tools/clash/analyze.ts"].map((p) => statSync(join(app, p)).mtimeMs);
  if (existsSync(glb) && !(existsSync(out) && statSync(out).mtimeMs >= Math.max(statSync(glb).mtimeMs, ...sources))) {
    execFileSync(process.execPath, [join(app, "tools/gate-zones.ts"), glb, out], { stdio: ["ignore", "inherit", "inherit"] });
  }
}
function newestSource() {
  // A change to the track or fitting code re-bakes too.
  return Math.max(...["src/tour/tracks.ts", "src/tour/bake-tracks.ts", "src/model/probe.ts", "src/model/phased.ts", "src/model/mill.ts"].map((p) => statSync(join(app, p)).mtimeMs));
}
// The material library (the material library's, assets/materials/*): a compact list for the app, and the exact texture files
// it can use, which is all the build ships of public/textures/ (vite.config.ts).
const shippedMeshes = checkMaterials();
await checkUvDensity();
const bakeFiles = bakeAreas();
writeLibrary();
// The lighting preset the app reads (env/lighting.json): its tracked source is assets/env/lighting.json (windmill's
// WP-15, blender/props/build_lighting.py writes both); the served copy is out of git, so a clean checkout gets it from
// here. The sky it names is media that script makes; the build fails without it rather than ship a page that 404s.
{
  const from = resolve(app, "../assets/env/lighting.json"), to = join(app, "public/env/lighting.json");
  mkdirSync(dirname(to), { recursive: true });
  if (!existsSync(to) || !readFileSync(to).equals(readFileSync(from))) { copyFileSync(from, to); console.log("assets: env/lighting.json from assets/env"); }
  const preset = JSON.parse(readFileSync(to, "utf8"));
  const hdris = [...new Set(preset.presets.map((p) => p.threejs.hdri_url.replace(/^\//, "")))];
  const gone = hdris.filter((u) => !existsSync(join(app, "public", u)));
  if (gone.length) {
    console.error(`assets: the lighting preset's sky is missing: public/${gone.join(", public/")} (made by blender/props/build_lighting.py; out of git)`);
    process.exit(1);
  }
}
// The KTX2 transcoder that matches the installed three (public/basis/, shipped).
mkdirSync(join(app, "public/basis"), { recursive: true });
for (const f of ["basis_transcoder.js", "basis_transcoder.wasm"]) copyFileSync(join(app, "node_modules/three/examples/jsm/libs/basis", f), join(app, "public/basis", f), constants.COPYFILE_FICLONE);
// The materials contract (docs/contract.md): every visible mesh of the shipped model is dressed by the model's
// extras.library or the app's fallback, with a catalog material and variant, and a tileable has its UVs. Checked on the
// packed bytes the app loads, and against the source so a pack can't drop the model's assignments. Fails the build.
function readGlbJson(f) {
  const b = readFileSync(f);
  return JSON.parse(b.subarray(20, 20 + b.readUInt32LE(12)).toString("utf8"));
}
function checkMaterials() {
  const shipped = join(dst, SHIPPED);
  if (!existsSync(shipped)) return [];
  const catalogFile = resolve(app, "../assets/materials/catalog.json");
  const catalog = new Map(JSON.parse(readFileSync(catalogFile, "utf8")).materials.map((m) => [m.id, new Set(m.variants.map((v) => v.id))]));
  const meshes = gltfMeshes(readGlbJson(shipped));
  const failures = materialFailures(meshes, catalog);
  const own = (ms) => ms.filter((m) => m.extras && typeof m.extras === "object" && "library" in m.extras).length;
  const fromSource = existsSync(join(src, SHIPPED)) ? own(gltfMeshes(readGlbJson(join(src, SHIPPED)))) : 0;
  if (own(meshes) < fromSource) failures.push(`the packed ${SHIPPED} has extras.library on ${own(meshes)} meshes, its source on ${fromSource}: the pack dropped them`);
  if (failures.length) {
    console.error(`assets: ${SHIPPED} breaks the materials contract (docs/contract.md, "Materials: the model decides"):\n  ${failures.join("\n  ")}`);
    process.exit(1);
  }
  console.log(`assets: materials ok: ${meshes.length} meshes, ${own(meshes)} dressed by the model, the rest by the fallback or the environment`);
  return meshes;
}
// The UVs as the app samples them (the packed bytes, through three's loader): a tileable's median density within ±10% of
// 1 / uv_scale_m, and no material's UVs degenerate (docs/contract.md). Fails the build.
async function checkUvDensity() {
  const shipped = join(dst, SHIPPED);
  if (!existsSync(shipped)) return;
  const list = await uvDensities(shipped);
  const failures = densityFailures(list);
  if (failures.length) {
    console.error(`assets: ${SHIPPED}'s UVs break the materials contract (docs/contract.md; measure with node tools/uv-density.ts <glb>):\n  ${failures.join("\n  ")}`);
    process.exit(1);
  }
  // Projected materials the model hasn't given grain UVs yet (contract faf953c): listed; the detail blend samples
  // them on the object-space plane until it does.
  const absent = list.filter((d) => d.grain === "absent").map((d) => d.key.replace(/ TEXCOORD_2$/, ""));
  if (absent.length) console.log(`assets: ${absent.length} projected materials without grain UVs (TEXCOORD_2) yet: ${absent.join(", ")}`);
  console.log(`assets: UV density ok for ${list.filter((d) => !d.grain).length} UV sets`);
}
// WP-23: the bake's baked areas (public/bake/<area>/: manifest, probes and lightmaps tracked or shipped; the
// area GLB is media), each cut down by tools/bake-static.ts to the units the app lights with that area's lightmap,
// checked against the shipped model; re-made when the bake, the shipped model or the extractor changes. A unit that no
// longer matches the model is left out (lit live) and named in models/bake/<area>.report.json.
function bakeAreas() {
  const idxFile = join(app, "public/bake/index.json");
  if (!existsSync(idxFile) || !existsSync(join(dst, SHIPPED))) return [];
  const index = JSON.parse(readFileSync(idxFile, "utf8"));
  const outDir = join(dst, "bake");
  mkdirSync(outDir, { recursive: true });
  const tool = join(app, "tools/bake-static.ts");
  const shippedSha = sha(join(dst, SHIPPED)), toolSha = sha(tool);
  const files = ["bake/index.json", "models/bake/index.json"], areas = [];
  for (const area of Object.keys(index.areas)) {
    const dir = join(app, "public/bake", area);
    const m = JSON.parse(readFileSync(join(dir, "manifest.json"), "utf8"));
    const glb = join(dir, m.glb.url.split("/").pop());
    const maps = [m.lightmap?.phone_1k?.url, m.lightmap?.desktop_2k?.url].filter(Boolean);
    // the bake's per-room probe grids (release 10: baked.ts draws them with the area's): shipped with it, and the area
    // is lit live without one, as without its lightmap (baked.ts would fail to load the area).
    const extras = (m.extra_probes ?? []).map((e) => e.url);
    const missing = [glb, ...[...maps, ...extras].map((u) => join(app, "public", u))].filter((f) => !existsSync(f));
    if (missing.length) { console.log(`assets: bake ${area}: ${missing.map((f) => f.replace(app + "/", "")).join(", ")} missing (media out of git): lit live`); continue; }
    const out = join(outDir, `${area}.static.glb`), report = join(outDir, `${area}.report.json`), stampFile = join(outDir, `${area}.stamp.json`);
    const want = { area: sha(glb), shipped: shippedSha, tool: toolSha };
    const stamp = existsSync(stampFile) ? JSON.parse(readFileSync(stampFile, "utf8")) : null;
    if (!existsSync(out) || !existsSync(report) || stamp?.area !== want.area || stamp?.shipped !== want.shipped || stamp?.tool !== want.tool) {
      execFileSync(process.execPath, [tool, dir, join(dst, SHIPPED), out, "--report", report], { stdio: ["ignore", "inherit", "pipe"] });
      writeFileSync(stampFile, JSON.stringify(want, null, 1) + "\n");
    }
    const r = JSON.parse(readFileSync(report, "utf8"));
    areas.push({ area, units: r.kept, left: r.left.length, glb: `models/bake/${area}.static.glb`, bytes: statSync(out).size });
    files.push(`models/bake/${area}.static.glb`, `bake/${area}/manifest.json`, `bake/${area}/probes.json`, ...extras, ...maps);
    files.push(...nightBakeFiles(join(app, "public"), area));
  }
  writeFileSync(join(outDir, "index.json"), JSON.stringify({ areas }, null, 1) + "\n");
  if (areas.length) console.log(`assets: baked areas: ${areas.map((a) => `${a.area} ${a.units.length} units${a.left ? ` (${a.left} lit live)` : ""}`).join(", ")}`);
  return files;
}
function writeLibrary() {
  const lib = resolve(app, "../assets/materials");
  if (!existsSync(join(lib, "catalog.json")) || !existsSync(join(app, "public/textures"))) { console.log("assets: no material library yet"); return; }
  const strip = (p) => p.replace(/^app\/public\//, "");
  const out = { materials: {} };
  for (const m of JSON.parse(readFileSync(join(lib, "catalog.json"), "utf8")).materials) {
    const card = JSON.parse(readFileSync(join(lib, m.id, "material.json"), "utf8"));
    const inCatalog = new Map(m.variants.map((v) => [v.id, v]));
    const pbr = card.pbr ?? {};
    out.materials[m.id] = {
      scale_m: card.scale_m ?? m.scale_m, double_sided: !!pbr.double_sided, alpha: pbr.alpha_mode ?? "OPAQUE",
      metallic: pbr.metallic ?? 0, roughness: pbr.roughness_range ?? [0.6, 0.9], normal_strength: pbr.normal_strength ?? 1,
      // Its maps carry the chalk dust already (material.json "dust": "in-texture"): the app draws none over them.
      ...(card.dust === "in-texture" ? { dust: "in-texture" } : {}),
      variants: Object.fromEntries(card.variants.map((v) => [v.id, {
        color: v.target_srgb_hex ?? pbr.target_srgb_hex ?? "#999999",
        ...(v.roughness_range ? { roughness: v.roughness_range } : {}),
        ...(v.clearcoat ? {clearcoat: v.clearcoat, clearcoatRoughness: v.clearcoatRoughness,
          clearcoatIor: v.clearcoatIor, plankGrain: v.plankGrain} : {}),
        ...(v.orm_height_mm ? { orm_height_mm: v.orm_height_mm } : {}),
        // A colour multiplier (the bake applies it too), and where the app blends it elsewhere (a floor's hue by area).
        ...(v.diffuseGain ? { diffuseGain: v.diffuseGain } : {}),
        ...(v.tintByArea ? { tintByArea: { chalk: v.tintByArea.chalk, plain: v.tintByArea.plain } } : {}),
        // Alpha per variant (a sign's danger plate is MASK in an otherwise opaque material): MASK cuts at the cutoff, BLEND blends.
        alpha: inCatalog.get(v.id)?.alpha_mode ?? v.alpha_mode ?? pbr.alpha_mode ?? "OPAQUE",
        alpha_cutoff: v.alpha_cutoff ?? pbr.alpha_cutoff ?? 0.5,
        // A camera-projected variant's tileable partner for the detail blend (the material library's, release 6).
        ...((v.detail ?? inCatalog.get(v.id)?.detail) ? { detail: v.detail ?? inCatalog.get(v.id).detail } : {}),
        // The tiers (3c): a 128 px preview of every material up front, then the phone tier on phones, 1K on desktops,
        // 2K with ?tex=2k. the material library's catalog names them (ktx2_preview, ktx2_phone; textures-preview/, textures-phone/).
        maps: {
          preview: mapsOf(v.files?.ktx2_preview ?? inCatalog.get(v.id)?.ktx2_preview),
          phone: mapsOf(v.files?.ktx2_phone ?? inCatalog.get(v.id)?.ktx2_phone),
          "1k": mapsOf(v.files?.ktx2_1k), "2k": mapsOf(v.files?.ktx2_2k),
        },
      }])),
    };
    function mapsOf(f) { return f ? Object.fromEntries(Object.entries(f).filter(([, v]) => typeof v === "string").map(([k, v]) => [k, strip(v)])) : {}; }
  }
  // Byte-identical maps under two names (weathered-oak's default and chalk-dusted share their colour and ORM) are
  // listed once, so a phone fetches them once.
  const canonical = new Map();
  const TIERS = ["preview", "phone", "1k", "2k"];
  for (const m of Object.values(out.materials)) for (const v of Object.values(m.variants)) for (const res of TIERS) {
    for (const [k, u] of Object.entries(v.maps[res])) {
      const f = join(app, "public", u);
      if (!existsSync(f)) continue;
      const h = createHash("sha256").update(readFileSync(f)).digest("hex");
      if (!canonical.has(h) || u < canonical.get(h)) canonical.set(h, u);
      v.maps[res][k] = { hash: h };
    }
  }
  for (const m of Object.values(out.materials)) for (const v of Object.values(m.variants)) for (const res of TIERS) {
    for (const [k, u] of Object.entries(v.maps[res])) if (typeof u === "object") v.maps[res][k] = canonical.get(u.hash);
  }
  // Every listed map's size in bytes: the loading screen's progress bar counts real bytes (release 8, the design note of 1 Dec).
  // And its width in pixels (the KTX2 header's pixelWidth): a phone-tier map covers a view that needs no more texels.
  out.sizes = {};
  out.widths = {};
  for (const m of Object.values(out.materials)) for (const v of Object.values(m.variants)) for (const res of TIERS) {
    for (const u of Object.values(v.maps[res])) {
      const f = join(app, "public", u);
      if (typeof u !== "string" || !existsSync(f)) continue;
      const buf = readFileSync(f);
      out.sizes[u] = buf.length;
      if (buf.length >= 28) out.widths[u] = buf.readUInt32LE(20);
    }
  }
  const reliefFiles = [...registerRelief(join(app,"public"), out), ...registerReed(join(app,"public"), out), ...registerBoarding(join(app,"public"), out), ...registerPlinth(join(app,"public"), out),
    // Wet deck v4 (the material work, signed 3/3): the same pinned files the release packager registers (tools/perf/opening-release.mjs).
    ...(existsSync(join(app, "public/textures/wet-stage/index.json")) ? registerWetStage(join(app, "public"), out) : [])];
  writeFileSync(join(app, "public/textures/library.json"), JSON.stringify(out) + "\n");
  const used = new Set(["textures/library.json", ...bakeFiles, ...reliefFiles]);
  // Only what the shipped model wears (and the dust pattern).
  for (const pk of [...usedPicks(shippedMeshes), DUST]) {
    const v = out.materials[pk.material]?.variants?.[pk.variant];
    if (!v) { console.log(`assets: the library has no ${pk.material}/${pk.variant}`); continue; }
    // 1K ships by default (29 MB, phones and desktops); the 2K desktop set (+160 MB) only with WINDMILL_SHIP_2K=1.
    // The dust overlay is only its colour map's pattern (library.ts streams nothing else of it).
    const maps = pk === DUST ? ["basecolor"] : MAPS;
    // Every tier the app can ask for: previews and the phone tier always, 1K, and 2K only with WINDMILL_SHIP_2K=1.
    for (const res of ["preview", "phone", "1k", ...(process.env.WINDMILL_SHIP_2K ? ["2k"] : [])]) for (const k of maps) if (v.maps[res]?.[k]) used.add(v.maps[res][k]);
  }
  // The detail partners of what it wears: their colour maps (library.ts streams nothing else of a partner), at the tiers
  // the app can ask for (its own tier, else 1K).
  const partners = [...usedPicks(shippedMeshes)].map((pk) => out.materials[pk.material]?.variants?.[pk.variant]?.detail).filter(Boolean)
    .map((d) => { const v = out.materials[d.material]?.variants?.[d.variant]; if (!v) console.log(`assets: no detail partner ${d.material}/${d.variant}`); return v; }).filter(Boolean);
  for (const v of partners) for (const res of ["phone", "1k", ...(process.env.WINDMILL_SHIP_2K ? ["2k"] : [])]) if (v.maps[res]?.basecolor) used.add(v.maps[res].basecolor);
  const missing = [...used].filter((u) => !existsSync(join(app, "public", u)));
  if (missing.length) console.log(`assets: ${missing.length} library files missing, e.g. ${missing[0]}`);
  const files = [...used].filter((u) => existsSync(join(app, "public", u))).sort();
  const bytes = files.reduce((a, u) => a + statSync(join(app, "public", u)).size, 0);
  // What a phone can fetch over a whole session: the previews and its own tier (1K where a material has no phone tier).
  const phoneSet = new Set([out.relief?.phone, out.reedPhoto].filter(Boolean));
  for (const pk of [...usedPicks(shippedMeshes), DUST]) {
    const v = out.materials[pk.material]?.variants?.[pk.variant];
    if (!v) continue;
    for (const res of ["preview", Object.keys(v.maps.phone ?? {}).length ? "phone" : "1k"]) for (const k of pk === DUST ? ["basecolor"] : MAPS) if (v.maps[res]?.[k]) phoneSet.add(v.maps[res][k]);
  }
  for (const v of partners) { const res = Object.keys(v.maps.phone ?? {}).length ? "phone" : "1k"; if (v.maps[res]?.basecolor) phoneSet.add(v.maps[res].basecolor); }
  const phone = [...phoneSet].filter((u) => existsSync(join(app, "public", u))).reduce((a, u) => a + statSync(join(app, "public", u)).size, 0);
  writeFileSync(join(app, "public/textures/ship.json"), JSON.stringify({ files }, null, 1) + "\n");
  const tiers = (t) => [...usedPicks(shippedMeshes)].filter((pk) => Object.keys(out.materials[pk.material]?.variants?.[pk.variant]?.maps?.[t] ?? {}).length).length;
  console.log(`assets: textures shipped ${files.length} files, ${(bytes / 1e6).toFixed(1)} MB; a phone's whole session ${(phone / 1e6).toFixed(1)} MB (previews for ${tiers("preview")}, phone tier for ${tiers("phone")} of ${usedPicks(shippedMeshes).length} materials)`);
}
const models = writeIndex();
if (!n) console.log(`assets: models up to date (${models.join(", ") || "none"})`);

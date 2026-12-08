// node tools/pack/pack.mjs <in.glb> <out.glb>
import { spawnSync } from "node:child_process";
import { createHash, randomUUID } from "node:crypto";
import { existsSync, mkdtempSync, readFileSync, renameSync, rmSync, statSync, writeFileSync } from "node:fs";
import { getPriority, setPriority, tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { isDeepStrictEqual } from "node:util";
import { takePackLock } from "./lock.mjs";
import { gzipSync } from "node:zlib";
import { pack } from "../../app/node_modules/gltfpack/library.js";
import { loadModel, staticClashes } from "../../app/tools/clash/analyze.ts";
import { deriveAllGateZones } from "../../app/tools/gate-zones.ts";
import { meshLocalInput, readGlb, restoreContract, taggedSource, withoutTextures, writeGlb } from "./glb.mjs";

import { clashInventory, completeClearances, referenceGeometry, matchesGeometry } from "./fidelity.mjs";

const script = fileURLToPath(import.meta.url);
const root = resolve(dirname(script), "../..");
const app = join(root, "app");
const digest = bytes => createHash("sha256").update(bytes).digest("hex");
const description = c => `${c.grid} ${c.flags.join(" ")}`;

function* profiles(local) {
  // gltfpack 1.3 caps -vp at 16 (larger values clamp). With an explicit -ce, -cz
  // and -cc produce identical streams. Try both supported meshopt bitstreams.
  for (const grid of local ? ["scene", "mesh-local"] : ["scene"]) {
    const positions = grid === "scene" ? ["-vpi", "-vpn", "-vpf", "-noq"] : ["-vpi", "-vpn"];
    for (const position of positions) {
      const bits = position === "-noq" ? [null] : Array.from({ length: 16 }, (_, i) => i + 1);
      for (const n of bits) for (const level of ["-c", "-cc"]) for (const extension of ["ext", "khr"]) {
        const flags = [level, "-ce", extension, position];
        if (n !== null) flags.push("-vp", String(n));
        yield { grid, flags };
      }
    }
  }
}

async function search(input, output, work) {
  const bytes = readFileSync(input);
  // The contract: no textures in the shipped model (glb.mjs withoutTextures; 2 Dec: 41.8 MB of unused PNGs got through).
  const read = readGlb(bytes), source = withoutTextures(read.json), bin = read.bin;
  const dropped = (read.json.images ?? []).length;
  if (dropped) console.log(`pack: dropped ${dropped} embedded image(s) and ${(read.json.textures ?? []).length} texture(s): the app supplies every texture`);
  const geometry = await referenceGeometry(bytes, source);
  const spec = join(root, "spec/drive.json");
  const snapshot = join(work, "source.glb");
  writeFileSync(snapshot, bytes);
  const sourceModel = await loadModel(snapshot, spec);
  const inventory = clashInventory(sourceModel);
  // The hinged stage gate's reach zones (contract "The stage gate"): without them the pre-filter below would pose the
  // gate closed at every cap yaw, and reject every candidate where the tail parks over it at rest. Derived once, on the
  // source: a candidate reaches the pre-filter only within the decoded displacement budget of the source (sub-mm) and
  // the zones carry a 10 cm margin; the full gate (check.mjs) re-derives them on the candidate's own bytes.
  const gateZones = deriveAllGateZones(sourceModel);
  for (const [id, z] of Object.entries(gateZones)) console.log(`pack: ${id} reach zones ${z.zones.map(([a, b]) => `${a}°..${b}°`).join(", ")}`);
  const tagged = taggedSource(source);
  const inputs = { scene: writeGlb(tagged, bin), "mesh-local": meshLocalInput(tagged, bin) };
  async function encode(c) {
    let result;
    // -kv -vtf: keep the model's UVs as float. Its materials carry no textures (the app supplies them), so gltfpack would
    // otherwise drop TEXCOORD_0/1 as unused, and a quantized UV's dequantizing transform could only ride on a texture.
    await pack(["-i", "in.glb", "-o", "out.glb", "-kn", "-km", "-ke", "-kv", "-vtf", ...c.flags], {
      read(path) {
        if (path === "in.glb" || path === "/in.glb") return inputs[c.grid];
        throw new Error(`Expected a self-contained input GLB; external resource ${path}`);
      },
      write(path, data) {
        if (path !== "out.glb" && path !== "/out.glb") throw new Error(`Unexpected output ${path}`);
        result = Buffer.from(data);
      },
    });
    return restoreContract(source, readGlb(result));
  }

  // Rank precisely the bytes that would be served, using tools/serve/serve.mjs's gzip level.
  // Regenerate shortlisted bytes instead of keeping hundreds of model copies on disk or in RAM.
  const ranked = [], seen = new Set(), errors = new Set();
  for (const c of profiles(inputs["mesh-local"])) {
    let result;
    try { result = await encode(c); }
    catch (e) { errors.add(e.message); continue; }
    const packed = result.bytes;
    const sha = digest(packed);
    if (seen.has(sha)) continue;
    seen.add(sha);
    ranked.push({ ...c, sha, size: packed.length, gzip: gzipSync(packed, { level: 9 }).length });
  }
  for (const message of errors) console.error(`pack: skipped profile(s): ${message}`);
  if (!ranked.length) throw new Error("No pack preserved the source contract");
  ranked.sort((a, b) => a.gzip - b.gzip || a.size - b.size);
  console.log(`pack: source ${digest(bytes)}; ${ranked.length} distinct candidates ranked by gzip bytes`);

  const file = join(work, "candidate.glb");
  const allowed = JSON.parse(readFileSync(join(app, "tools/clash/allowed.json"), "utf8")).allowed;
  console.log(`pack: decoded triangle displacement budget ${(geometry.budget * 1000).toFixed(3)} mm`);
  let rejected = 0;
  for (const c of ranked) {
    const { bytes: packed, nodeIds } = await encode(c);
    if (digest(packed) !== c.sha) throw new Error("Candidate changed between ranking and validation");
    if (!await matchesGeometry(packed, nodeIds, geometry)) { rejected++; continue; }
    writeFileSync(file, packed);
    const model = await loadModel(file, spec);
    model.gates = gateZones;
    if (!isDeepStrictEqual(inventory, clashInventory(model)) ||
        staticClashes(model, allowed).some(clash => !clash.allowed)) {
      rejected++;
      continue;
    }

    console.log(`pack: full gate on ${description(c)} (${c.gzip} B gzip; ${rejected} smaller candidates rejected)`);
    const reportFile = join(work, "report.json");
    rmSync(reportFile, { force: true });
    const check = spawnSync(process.execPath, ["tools/clash/check.mjs", file, "--reference", snapshot, "--out", work, "--no-stills"],
      { cwd: app, stdio: "inherit" });
    if (check.error) throw check.error;
    if (!existsSync(reportFile)) throw new Error(`Clash gate produced no report (exit ${check.status}, signal ${check.signal})`);
    const report = JSON.parse(readFileSync(reportFile, "utf8"));
    if (report.sha256 !== c.sha) throw new Error("Clash report has the wrong SHA-256");
    if (check.status === 1) { rejected++; continue; }
    if (check.status !== 0) throw new Error(`Clash gate exited ${check.status} (${check.signal})`);
    if (!completeClearances(report)) {
      console.log("pack: incomplete or invalid clearance measurements");
      rejected++;
      continue;
    }
    if (!readFileSync(input).equals(bytes)) throw new Error("Source changed during packing; retry with the new source");
    const pending = join(dirname(output), `.windmill-${randomUUID()}.tmp`);
    try {
      writeFileSync(pending, packed, { flag: "wx" });
      renameSync(pending, output);
    } finally { rmSync(pending, { force: true }); }
    console.log(`pack: wrote ${output}; ${description(c)}; ${c.size} B, ${c.gzip} B gzip; sha256 ${c.sha}`);
    return;
  }
  throw new Error(`None of ${ranked.length} candidates passed the clash gate`);
}

async function main() {
  if (process.argv.length !== 4) throw new Error("Usage: node tools/pack/pack.mjs <in.glb> <out.glb>");
  const [input, output] = process.argv.slice(2).map(p => resolve(p));
  const src = statSync(input);
  if (existsSync(output)) {
    const dst = statSync(output);
    if (src.dev === dst.dev && src.ino === dst.ino) throw new Error("Input and output must be different files");
  }
  // CPU work (gltfpack's candidates, then the clash gate with no stills), so never the GPU queue (review, 1 Dec: it held
  // the channel's queue 18 min while the release waited): at nice 10, which the clash gate's child inherits, and one
  // pack at a time across every session (tools/pack/lock.mjs; an asset step holding it hands it down).
  try { setPriority(Math.max(getPriority(), 10)); } catch { /* already lower, or not allowed: run as is */ }
  const release = takePackLock(`pack ${input}`);
  const work = mkdtempSync(join(tmpdir(), "windmill-pack-"));
  try { await search(input, output, work); }
  finally { rmSync(work, { recursive: true, force: true }); release(); }
}

main().catch(e => { console.error(`pack: ${e.message}`); process.exitCode = 1; });

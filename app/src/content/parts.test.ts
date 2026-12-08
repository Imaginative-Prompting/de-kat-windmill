import { existsSync, readFileSync } from "node:fs";
import assert from "node:assert/strict";
import { test } from "node:test";
import { parts } from "./parts.ts";
import { dimsFile, driveFile, modelFile, researchFile } from "./facts.ts";
import type { Fact, Source } from "./facts.ts";
import { openSide, redSide } from "./pairs.ts";

const base = new URL("../../../", import.meta.url);
const read = (file: string) => readFileSync(new URL(file, base));
/**
 * The model, whole. It is the shared tree's export (blender/out), which another session's build may be writing as this
 * runs (30 Nov: one unexplained failure came in the minute the release 2 model was exported). A GLB states its own
 * length (bytes 8-11): a shorter read is still being written, so wait for the rest, up to 30 s; a file that never
 * completes still fails the asserts below.
 */
function readWholeGlb(file: string): Buffer {
  const until = Date.now() + 30_000;
  for (;;) {
    const b = read(file);
    if (b.length >= 12 && b.toString("ascii", 0, 4) === "glTF" && b.readUInt32LE(8) === b.length) return b;
    if (Date.now() > until) return b;
    Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, 200); // at import: a synchronous wait
  }
}
// Without a Blender build (a clone with the media download) the packed model stands in: the packer keeps every part's
// name and extras (tools/pack/glb.mjs checks them against the source), so the cited facts read the same.
const glb = readWholeGlb(existsSync(new URL(modelFile, base)) ? modelFile : "app/public/models/mill-grey.glb");
assert.equal(glb.toString("ascii", 0, 4), "glTF");
assert.equal(glb.readUInt32LE(4), 2);
assert.equal(glb.toString("ascii", 16, 20), "JSON");
const nodes = JSON.parse(glb.toString("utf8", 20, 20 + glb.readUInt32LE(12))).nodes as
  {name?: string; extras?: Record<string, unknown>}[];
const glbParts = new Map(nodes.filter(n => n.name?.startsWith("part:")).map(n => [n.name!.slice(5), n.extras!]));
const dims = JSON.parse(read(dimsFile).toString());
const drive = JSON.parse(read(driveFile).toString());
const chapters = read(researchFile).toString().split(/^## /m).slice(1);

function evidence(s: Source): unknown {
  if (s.file === researchFile) {
    const section = chapters.find(text => text.startsWith(s.at + "\n"));
    assert.ok(section, s.at); return section;
  }
  if (s.file === modelFile) {
    const [name, extras, key] = s.at.split("/");
    assert.equal(extras, "extras");
    const node = glbParts.get(name.slice(5));
    assert.ok(node, name);
    return key ? node[key] : node;
  }
  let value = s.file === dimsFile ? dims : drive;
  for (const key of s.at.split("/").slice(1)) {
    assert.ok(Object.hasOwn(value, key), `${s.file} ${s.at}`); value = value[key];
  }
  return value;
}
function checkFact(id: string, f: Fact) {
  const message = `${id}: ${f.label} (${f.source.file} ${f.source.at})`;
  assert.ok(Number.isFinite(f.value) && f.unit.length > 0 && f.label.length > 0, message);
  assert.ok(["record", "measured", "estimated"].includes(f.confidence), message);
  const raw = evidence(f.source);
  if (f.calculation === "granite-disc-mass") {
    const { diameter, width } = raw as { diameter: number; width: number };
    const tonnes = Math.PI * (diameter / 2) ** 2 * width * 2.7;
    assert.equal(f.source.at, `/dims/runners.${id.split("-")[1]}/value`, message);
    assert.equal(f.value, Number(tonnes.toFixed(1)), message);
    assert.equal(f.confidence, "estimated", message);
    assert.equal(f.unit, "t", message);
  } else if (f.rolling) {
    assert.equal(typeof raw, "string", message);
    const { spindle, trackRadius, diameter } = f.rolling;
    const speed = Number(evidence(spindle)), track = Number(evidence(trackRadius)), radius = Number(evidence(diameter)) / 2;
    assert.equal(f.value, speed * track / radius, message);
    assert.equal(glbParts.get(id)?.track_radius_m, track, message);
    assert.equal(glbParts.get(id)?.runner_radius_m, radius, message);
  } else if (f.source.excerpt) {
    assert.equal(typeof raw, "string", message);
    const escape = (s: string) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    const [before, after] = f.source.excerpt.split("{n}").map(escape);
    const pattern = new RegExp(before + "(-?\\d+(?:\\.\\d+)?)" + after, "g");
    const values = Array.from((raw as string).matchAll(pattern), m => Number(m[1]));
    assert.ok(values.includes(f.value), `${message}: expected ${f.value} in ${f.source.excerpt}, found ${values}`);
  } else {
    assert.equal(f.value, raw, message);
    if (f.source.file === dimsFile) {
      const origin = dims.dims[f.source.at.split("/")[2]].confidence;
      if (f.confidence !== origin) {
        assert.ok(f.confidence === "estimated" && f.note, `${message}: explain extrapolation from ${origin}`);
      }
    }
  }
}

test("each published label and number resolves to its source", () => {
  for (const [id, entry] of Object.entries(parts)) {
    assert.ok(glbParts.has(id), id);
    assert.ok(entry.nl && entry.en && entry.what && entry.location && entry.numbers.length, id);
    entry.sources.forEach(s => assert.ok(evidence(s), id));
    for (const fact of entry.numbers) checkFact(id, fact);
  }
});

test("each floor reads its own height (floors.z) and the stage deck its own (octagon.stage_z): floor 2 is not the stage", async () => {
  // Release 11's re-stack puts floor 2 at 8.70 m, above the stage deck's 7.10; floor 2 used to borrow the stage's number.
  const { floors } = await import("./parts.ts");
  const dims = JSON.parse(read(dimsFile).toString("utf8")).dims;
  const z = dims["floors.z"].value as Record<string, number>;
  const fact = (id: string, label: string) => parts[id].numbers.find(n => n.label === label);
  for (const id of floors.slice(1)) {
    const f = fact(id, "Floor height above ground");
    assert.ok(f, `${id} states its height`);
    assert.equal(f.value, z[id], id);
    assert.equal(f.source.at, `/dims/floors.z/value/${id}`, id);
  }
  // The landings at floor 2 are floor 2's own height too.
  assert.equal(fact("stair-1-2", "Upper landing above ground")?.value, z["floor-2"]);
  assert.equal(fact("ladder-2-3", "Lower landing above ground")?.value, z["floor-2"]);
  // The words follow the numbers: floor 2's card and glossary entry don't call it level with the stage when it isn't.
  const { glossary } = await import("./parts.ts");
  if (Math.abs(z["floor-2"] - dims["octagon.stage_z"].value) > 0.3) {
    const said = [parts["floor-2"].what, parts["floor-2"].location, ...glossary.filter(g => g.partId === "floor-2").map(g => g.meaning)].join(" ");
    assert.match(said, /octagon/, "floor 2's words are present");
    assert.doesNotMatch(said, /level with/i, said);
  }
  // And every stage-deck number stays the stage's.
  const stage = Object.values(parts).flatMap(p => p.numbers).filter(n => n.label === "Stage deck above ground");
  assert.ok(stage.length > 0);
  for (const n of stage) {
    assert.equal(n.value, dims["octagon.stage_z"].value);
    assert.equal(n.source.at, "/dims/octagon.stage_z/value");
  }
});

test("gear counts agree independently with the GLB and the registered meshes", () => {
  for (const [id, wheel] of Object.entries(drive.wheels) as [string, {teeth: number; shaft: string}][]) {
    const label = parts[id];
    assert.equal(label.numbers.find(n => n.unit === "count" && n.source.file === driveFile)?.value, glbParts.get(id)?.teeth);
    assert.equal(glbParts.get(id)?.teeth, wheel.teeth);
    assert.equal(label.numbers.find(n => n.unit === "rev/rev")?.value, drive.shafts[wheel.shaft].ratio_to_sails);
  }
});

test("the stage and engaging beam cards include the fittings exported on their parent meshes", () => {
  const hooks = parts.stage.numbers.find(f => f.source.at === "/dims/stage.hook_count/value");
  assert.ok(hooks);
  assert.ok(String(glbParts.get("stage")?.dims).includes(`${hooks.value} deck hooks`));
  for (const id of ["wervelbalk-n", "wervelbalk-s"]) {
    const facts = parts[id].numbers;
    assert.ok(facts.some(f => f.source.excerpt === "hinged beam {n} m"));
    assert.ok(facts.some(f => f.source.excerpt === "lever {n} m"));
    assert.equal(facts.find(f => f.source.at.endsWith("/swing_deg"))?.value, glbParts.get(id)?.swing_deg);
  }
});

test("catalogue covers every named part in the exported grey mill and every tour section", async () => {
  const { floors, sections } = await import("./parts.ts");
  const { SECTION_ORDER } = await import("../tour/types.ts");
  assert.deepEqual(Object.keys(parts).sort(), [...glbParts.keys()].sort());
  assert.deepEqual([...floors].sort(), [...glbParts.keys()].filter(k => k.startsWith("floor-")).sort());
  assert.deepEqual(Object.keys(sections).sort(), [...SECTION_ORDER].sort());
  for (const [id, entry] of Object.entries(sections)) {
    assert.equal(entry.id, id);
    assert.ok(entry.nl && entry.en && entry.what && entry.location && entry.numbers.length, id);
    entry.sources.forEach(s => assert.ok(evidence(s), id));
    entry.numbers.forEach(n => checkFact(id, n));
  }
  for (const p of Object.values(parts)) assert.ok(Object.hasOwn(sections, p.section), p.id);
  assert.equal(parts["bed-n"].numbers.find(n => n.label === "Diameter")?.confidence, "estimated");
  assert.equal(parts["bed-s"].numbers.find(n => n.label === "Diameter")?.confidence, "record");
});

test("main power route follows the open chalk pair filmed in IMG_2036", async () => {
  const { followPower } = await import("./parts.ts");
  const ids = followPower.map(step => step.partId);
  assert.equal(ids[0], "sails");
  assert.equal(ids.length, 10);
  assert.equal(ids.at(-1), `bed-${openSide}`);
  assert.equal(glbParts.get(`runner-frame-${openSide}`)?.room, "open");
  assert.equal(new Set(ids).size, ids.length);
  for (const { partId, line } of followPower) assert.ok(glbParts.has(partId) && line.endsWith("."), partId);
  for (const [driver, driven] of [["brake-wheel", "wallower"], ["lantern", `stone-wheel-${openSide}`]]) {
    assert.ok(drive.meshes.some(([a, b]: string[]) => a === driver && b === driven));
    assert.equal(ids[ids.indexOf(driver) + 1], driven);
  }
  assert.deepEqual(ids.slice(-3), [`spindle-${openSide}`, `runner-${openSide}-1`, `bed-${openSide}`]);
});

test("glossary terms link to real parts and cover the simulation's cloth settings in order", async () => {
  const { glossary, sailSettings } = await import("./parts.ts");
  const { clothFraction } = await import("../sim/sails.ts");
  assert.equal(new Set(glossary.map(w => w.nl.toLowerCase())).size, glossary.length);
  for (const word of glossary) {
    assert.ok(word.en && word.meaning && glbParts.has(word.partId), word.nl);
    assert.ok(evidence(word.source), word.nl);
  }
  for (const key of ["vang", "kruien", "zeilvoering", "zwichten", "kantsteen", "wervelbalk", "neuten"]) {
    assert.ok(glossary.some(w => w.nl === key), key);
  }
  assert.deepEqual(sailSettings.flatMap(s => s.control === null ? [] : [s.control]), Object.keys(clothFraction));
  assert.equal(sailSettings.at(-1)?.nl, "blote benen en geknipte nagels");
});

test("pigment and chopping branches split at live drive parts and meet at the Red Room bed", async () => {
  const { followPower, followPowerBranches } = await import("./parts.ts");
  const [pigment, chopping] = followPowerBranches;
  assert.equal(followPowerBranches.length, 2);
  assert.equal(pigment.fromPartId, "lantern");
  assert.equal(chopping.fromPartId, "upright-shaft");
  assert.deepEqual(pigment.steps.map(s => s.partId), [`stone-wheel-${redSide}`, `runner-${redSide}-1`, `bed-${redSide}`]);
  assert.deepEqual(chopping.steps.map(s => s.partId), ["lower-wallower", "camshaft", "chisel-1", "tub", `bed-${redSide}`]);
  assert.equal(glbParts.get(`runner-frame-${redSide}`)?.room, "red-room");
  for (const branch of followPowerBranches) {
    assert.ok(followPower.some(step => step.partId === branch.fromPartId));
    for (const {partId, line} of branch.steps) assert.ok(glbParts.has(partId) && line.endsWith("."), partId);
  }
});

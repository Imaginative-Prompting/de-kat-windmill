// node --test src/render/library-map.test.ts : the materials contract's check (docs/contract.md, "Materials: the model
// decides, the app follows"): the model's extras.library comes first, the fallback covers the rest, and anything else fails.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { ENVIRONMENT, dress, gltfMeshes, materialFailures, modelPick, pickMaterial, usedPicks } from "./library-map.ts";
import type { CatalogIndex, MeshInfo } from "./library-map.ts";

const catalogFile = fileURLToPath(new URL("../../../assets/materials/catalog.json", import.meta.url));
const catalog: CatalogIndex = new Map(
  (JSON.parse(readFileSync(catalogFile, "utf8")) as { materials: { id: string; variants: { id: string }[] }[] }).materials
    .map((m) => [m.id, new Set(m.variants.map((v) => v.id))]),
);

/** Every grey name the model has exported, with parts that wear it (blender/out/mill-grey.glb, cd52900), plus the two
 * names the model build listed that it hasn't exported yet (grey-stage-deck, grey-sail, grey-sail-lattice). */
const GREYS: Record<string, string[]> = {
  "grey-bed-stone": ["bed-n", "bed-s"], "grey-cast-iron": ["sail-1", "windshaft"], "grey-cog": ["cam-wheel", "stone-wheel-n"],
  "grey-floor": ["floor-1", "floor-3"], "grey-floor-ground": ["floor-0"], "grey-iron": ["windshaft", "spindle-n", "stage"],
  "grey-paint": ["cap", "red-room", "tail"], "grey-paint-blue": ["cap"], "grey-paint-light": ["winding-wheel", "cap"], "grey-paint-red": ["winding-wheel"],
  "grey-paint-weeg": ["weeg"], "grey-post-timber": ["base"], "grey-roof": ["shed", "drying-shed"], "grey-rope": ["wervelbalk-n"],
  "grey-shed": ["base", "shed"], "grey-stone": ["runner-n-1", "bed-n"], "grey-thatch": ["cap", "thatch"], "grey-thatch-netted": ["thatch"],
  "grey-wall-interior": ["shed", "weeg", "cap"], "grey-wood": ["sail-1", "stage", "dock", "cap-frame"], "grey-wood-dark": ["quay", "brake-lever"],
  "grey-wood-dusted": ["bed-n", "floor-1", "tub"], "grey-stage-deck": ["stage"], "grey-sail": ["sail-1"], "grey-sail-lattice": ["sail-2"],
};

const mesh = (material: string, part: string, extras?: unknown, hasUv0 = false): MeshInfo => ({ material, part, extras, hasUv0 });

test("every grey name the model uses has a fallback pick in the catalog, at both heights", () => {
  const meshes = Object.entries(GREYS).flatMap(([g, parts]) => parts.map((p) => mesh(g, p)));
  assert.deepEqual(materialFailures(meshes, catalog), []);
  for (const [g, parts] of Object.entries(GREYS)) for (const p of parts) for (const below of [false, true]) assert.ok(pickMaterial(g, p, below), `${g} on ${p}`);
});

test("the winding wheel: a red rim and white handle tips, like the rest of the light paint", () => {
  assert.deepEqual(pickMaterial("grey-paint-red", "winding-wheel", false), { material: "ext-mill-paint", variant: "wheel-red" });
  assert.deepEqual(pickMaterial("grey-paint-light", "winding-wheel", false), { material: "ext-mill-paint", variant: "rail-white" });
  assert.deepEqual(pickMaterial("grey-paint-light", "cap", false), { material: "ext-mill-paint", variant: "rail-white" });
});

test("the shed and the weeg keep their outside and inside apart", () => {
  assert.deepEqual(pickMaterial("grey-shed", "shed", false), { material: "ext-shed-cladding", variant: "tarred-boarding" });
  assert.deepEqual(pickMaterial("grey-wall-interior", "shed", false), { material: "kapperij-timber", variant: "wall-boards" });
  assert.deepEqual(pickMaterial("grey-paint-weeg", "weeg", false), { material: "ext-mill-paint", variant: "skirt-green" });
});

test("the environment surfaces are deliberate; an unknown grey name fails", () => {
  for (const g of ENVIRONMENT) assert.equal(dress(mesh(g, "ground"), false).from, "environment");
  assert.deepEqual(materialFailures([mesh("grey-ground", "ground"), mesh("grey-water", "water")], catalog), []);
  assert.deepEqual(pickMaterial("grey-water", "water", false), { material: "env-zaan-water", variant: "default" });
  const f = materialFailures([mesh("grey-mystery", "cap"), mesh("grey-mystery", "cap")], catalog);
  assert.equal(f.length, 1);
  assert.match(f[0], /part:cap \(grey-mystery\): no extras\.library and no fallback pick \(2 meshes\)/);
});

test("the model's extras.library comes before the fallback", () => {
  const own = { library: { material: "ext-shed-cladding", variant: "tarred-boarding", uv_scale_m: [2, 2] } };
  const d = dress(mesh("grey-wood", "shed", own, true), false);
  assert.equal(d.from, "model");
  assert.deepEqual(d.from === "model" && d.pick, { material: "ext-shed-cladding", variant: "tarred-boarding", uvScaleM: [2, 2] });
  assert.deepEqual(materialFailures([mesh("grey-wood", "shed", own, true)], catalog), []);
  assert.deepEqual(usedPicks([mesh("grey-wood", "shed", own, true)]), [{ material: "ext-shed-cladding", variant: "tarred-boarding" }]);
});

test("a model pick fails without UVs, with an unknown material or variant, or malformed", () => {
  const lib = (material: string, variant: string) => ({ library: { material, variant, uv_scale_m: 1 } });
  const check = (m: MeshInfo) => materialFailures([m], catalog).join("\n");
  assert.match(check(mesh("grey-shed", "shed", lib("ext-shed-cladding", "tarred-boarding"), false)), /has no TEXCOORD_0/);
  assert.match(check(mesh("grey-shed", "shed", lib("oak-from-nowhere", "default"), true)), /"oak-from-nowhere" isn't in the catalog/);
  assert.match(check(mesh("grey-shed", "shed", lib("ext-shed-cladding", "purple"), true)), /"ext-shed-cladding" has no variant "purple"/);
  assert.match(check(mesh("grey-shed", "shed", { library: { material: 3 } }, true)), /extras\.library is malformed/);
  assert.match(check(mesh("grey-shed", "shed", { library: { material: "rope", variant: "indoor", uv_scale_m: [0, 1] } }, true)), /malformed/);
});

test("uv_scale_m reads as one number or a pair; it's optional (0..1 charts)", () => {
  assert.deepEqual(modelPick({ library: { material: "a", variant: "b", uv_scale_m: 2.2 } }), { material: "a", variant: "b", uvScaleM: [2.2, 2.2] });
  assert.deepEqual(modelPick({ library: { material: "a", variant: "b", uv_scale_m: [1.8, 0.35] } }), { material: "a", variant: "b", uvScaleM: [1.8, 0.35] });
  assert.deepEqual(modelPick({ library: { material: "a", variant: "b" } }), { material: "a", variant: "b" });
  assert.equal(modelPick({ other: 1 }), null);
  assert.equal(modelPick(undefined), null);
});

test("uv2_scale_m (a projected part's grain UV tile size) reads like uv_scale_m, on its own or beside it", () => {
  assert.deepEqual(modelPick({ library: { material: "exterior-projected", variant: "stage-deck", uv2_scale_m: 2.2 } }), { material: "exterior-projected", variant: "stage-deck", uv2ScaleM: [2.2, 2.2] });
  assert.deepEqual(modelPick({ library: { material: "a", variant: "b", uv_scale_m: 1, uv2_scale_m: [1.6, 0.4] } }), { material: "a", variant: "b", uvScaleM: [1, 1], uv2ScaleM: [1.6, 0.4] });
  assert.equal(modelPick({ library: { material: "a", variant: "b", uv2_scale_m: [0, 1] } }), "malformed");
  assert.equal(modelPick({ library: { material: "a", variant: "b", uv2_scale_m: "2" } }), "malformed");
});

test("gltfMeshes reads parts, materials, extras and UVs from a glTF's JSON", () => {
  const g = {
    nodes: [{ name: "mill", children: [1] }, { name: "part:shed", children: [2] }, { name: "boards", mesh: 0 }],
    meshes: [{ primitives: [{ material: 0, attributes: { POSITION: 0, TEXCOORD_0: 1 } }, { material: 1, attributes: { POSITION: 2 } }] }],
    materials: [{ name: "grey-shed", extras: { library: { material: "ext-shed-cladding", variant: "tarred-boarding" } } }, { name: "grey-wall-interior" }],
  };
  assert.deepEqual(gltfMeshes(g), [
    { part: "shed", material: "grey-shed", extras: { library: { material: "ext-shed-cladding", variant: "tarred-boarding" } }, hasUv0: true },
    { part: "shed", material: "grey-wall-interior", extras: undefined, hasUv0: false },
  ]);
});

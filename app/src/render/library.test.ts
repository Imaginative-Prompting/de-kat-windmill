// node --test src/render/library.test.ts : a library material's copy (a baked area's lightmapped copy, the highlight's
// tinted copy) is the same material: the same defines, the same program, the same shader text and the same uniforms.
// MeshStandardMaterial.copy() resets `defines`, and the copies had silently fallen back to triplanar (the model build).
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { ClampToEdgeWrapping, Mesh, PerspectiveCamera, RepeatWrapping, Scene, Texture } from "three";
import { MaterialLibrary, Triplanar, WITHOUT_NORMALS, dustFor, previewMember, wrapFor } from "./library.ts";
import type { LibMaterial, LibVariant } from "./library.ts";
import { variantForPart } from "./library-map.ts";
// @ts-expect-error The opening recipe also runs standalone in the proof browser.
import { openingRecipe } from "../../tools/opening-recipe.mjs";

const lib: LibMaterial = { scale_m: [0.55, 0.55], double_sided: false, alpha: "OPAQUE", metallic: 0, roughness: [0.7, 0.9], normal_strength: 1, variants: {} };
const variant = (alpha?: LibVariant["alpha"]): LibVariant => ({ color: "#999999", maps: {}, ...(alpha ? { alpha } : {}) });

/** What three hands onBeforeCompile: enough of a standard material's shader for every replacement to land. */
function compile(m: Triplanar) {
  const sh = {
    uniforms: {} as Record<string, unknown>,
    vertexShader: "#include <common>\n#include <begin_vertex>\n#include <project_vertex>\n",
    fragmentShader: "#include <common>\nvoid main() {\n#include <map_fragment>\n#include <roughnessmap_fragment>\n#include <metalnessmap_fragment>\n#include <normal_fragment_maps>\n#include <lights_physical_fragment>\n#include <lights_fragment_begin>\n#include <lights_fragment_maps>\n#include <aomap_fragment>\n#include <opaque_fragment>\n#include <tonemapping_fragment>\n}\n",
  };
  m.onBeforeCompile(sh as never, undefined as never);
  return sh;
}

test("the opening rebuilds the gallery plinth's face mapping and keeps the shed boarding separate", () => {
  const maps = {basecolor:"textures/plinth/phone-basecolor.ktx2", normal:"textures/plinth/phone-normal.ktx2", orm:"textures/plinth/phone-orm.ktx2"};
  const plinth: LibVariant = {color:"#5c5a58", maps:{phone:maps}, roughness:[0.57,0.74], faceTileM:[0.38,0.148], orm_height_mm:0.24};
  const boarding: LibVariant = {color:"#242426", maps:{phone:{basecolor:"textures-phone/shed.ktx2"}}, byPart:{weeg:plinth}};
  assert.equal(variantForPart(boarding,"shed"), boarding);
  assert.equal(variantForPart(boarding,"weeg"), plinth);
  const m = new Triplanar(lib, variantForPart(boarding,"weeg"), 0, false, true);
  m.name = "lib:ext-shed-cladding/tarred-boarding/0/1/uv/weeg+bake:whole-mill";
  for (const [sampler, kind] of [["tBase","basecolor"],["tNormal","normal"],["tOrm","orm"]] as const) {
    const t = new Texture();
    t.userData.sourceUrl = maps[kind];
    m.u[sampler].value = t;
  }
  const scene = new Scene();
  scene.add(new Mesh(undefined, m));
  const probes = {texture:{image:{data:new Uint16Array(4)}}, size:[1,1,1], grids:[{name:"mill"}]};
  const recipe = openingRecipe({view:{scene,camera:new PerspectiveCamera()}, baked:()=>({areas:[{id:"whole-mill",probes}],status:{active:"whole-mill"}}),
    visible:{shell:()=>null}, outdoor:{current:1}});
  const entry = recipe.materials[m.name];
  assert.deepEqual(entry.maps, maps);
  assert.deepEqual(entry.actual, maps);
  assert.deepEqual(entry.variant.faceTileM, plinth.faceTileM);
  const reconstructed = new Triplanar(entry.lib,entry.variant,0,false,true);
  // Laid by where it stands; in the exploded view, by where it stood before it moved.
  assert.match(compile(reconstructed).vertexShader, /faceAt = uExplodeOn > 0\.5 \? libRestPos : vWPos;/);
  assert.match(compile(reconstructed).vertexShader, /dot\(faceAt\.xz,along\)/);
  assert.equal(compile(reconstructed).vertexShader, compile(m).vertexShader);
  assert.deepEqual(reconstructed.u.uFaceTile.value.toArray(), m.u.uFaceTile.value.toArray());
});

for (const [name, args] of [
  ["by the model's UVs", [lib, variant(), 0, false, true, false]],
  ["triplanar", [lib, variant(), 0, false, false, false]],
  ["cut out (MASK)", [lib, variant("MASK"), 0, false, true, false]],
  ["blended (BLEND)", [lib, variant("BLEND"), 0, true, true, false]],
  ["the water", [lib, variant(), 0, false, true, true]],
] as const) {
  test(`a copy keeps every define, its program key, its shader and its uniforms: ${name}`, () => {
    const m = new Triplanar(...(args as unknown as ConstructorParameters<typeof Triplanar>));
    const c = m.clone();
    assert.deepEqual(c.defines, m.defines);
    assert.notEqual(c.defines, m.defines, "its own defines object, not the original's");
    assert.equal(c.customProgramCacheKey(), m.customProgramCacheKey());
    const a = compile(m), b = compile(c);
    assert.equal(b.vertexShader, a.vertexShader);
    assert.equal(b.fragmentShader, a.fragmentShader);
    for (const k of Object.keys(m.u)) assert.equal(b.uniforms[k], a.uniforms[k], `uniform ${k} is shared`);
    for (const k of ["side", "transparent", "depthWrite", "alphaTest", "alphaToCoverage", "roughness", "metalness"] as const) assert.equal(c[k], m[k], k);
    assert.ok(c.color.equals(m.color));
  });
}

// The eye's white balance (white-balance.ts): declared before main, so before any use (the water divides its mirror by
// it, 5 Dec: the app check's water shader failed to compile when the declaration was skipped), and taken once, last,
// just before the tone mapping, by every kind; after the rain coat's edits too (the wet deck's clearcoat, rain-coat.ts).
const wet: LibVariant = { ...variant(), clearcoat: 1, clearcoatRoughness: 0.075, plankGrain: false };
for (const [name, args] of [
  ["by the model's UVs", [lib, variant(), 0, false, true, false]],
  ["triplanar", [lib, variant(), 0, false, false, false]],
  ["the water", [lib, variant(), 0, false, true, true]],
  ["a rain coat", [lib, wet, 0, false, true, false]],
] as const) {
  test(`the white balance is declared before its first use and multiplied once, just before the tone mapping: ${name}`, () => {
    const fs = compile(new Triplanar(...(args as unknown as ConstructorParameters<typeof Triplanar>))).fragmentShader;
    const decl = fs.indexOf("uniform vec3 uWhiteBalance;"), mul = "gl_FragColor.rgb *= uWhiteBalance;";
    assert.ok(decl >= 0, "declared");
    assert.equal(fs.replace("uniform vec3 uWhiteBalance;", "").search(/uWhiteBalance/) >= decl, true, "no use before the declaration");
    assert.ok(decl < fs.indexOf("void main()"), "declared before main");
    assert.equal(fs.split(mul).length - 1, 1, "multiplied once");
    assert.ok(fs.indexOf(mul) < fs.indexOf("#include <tonemapping_fragment>"), "before the tone mapping");
    assert.ok(fs.indexOf(mul) > fs.lastIndexOf("outgoingLight ="), "after the last of the colour's own work");
    if (name === "a rain coat") assert.ok(fs.indexOf("uRainF0") >= 0 && fs.lastIndexOf("uRainF0") < fs.indexOf(mul), "the coat's light lands, before the balance");
  });
}

test("the defines are the ones each kind needs", () => {
  const keys = (...a: ConstructorParameters<typeof Triplanar>) => Object.keys(new Triplanar(...a).clone().defines ?? {}).sort();
  assert.deepEqual(keys(lib, variant(), 0, false, true, false), ["LIB_UV", "STANDARD"]);
  assert.deepEqual(keys(lib, variant(), 0, false, false, false), ["STANDARD"]);
  assert.deepEqual(keys(lib, variant("MASK"), 0, false, true, false), ["LIB_ALPHA", "LIB_UV", "STANDARD"]);
  assert.deepEqual(keys(lib, variant(), 0, false, true, true), ["LIB_UV", "LIB_WATER", "STANDARD"]);
});

test("an alpha material's copies, made while it waits for its colour map, show when it does", () => {
  const m = new Triplanar(lib, variant("MASK"), 0, false, true, false);
  assert.equal(m.visible, false);
  const early = m.clone();
  assert.equal(early.visible, false);
  m.show();
  assert.equal(m.visible, true);
  assert.equal(early.visible, true);
  assert.equal(m.clone().visible, true);
});

test("the photographs wear no drawn dust; the open pair's own stones and bed wear it all over", () => {
  assert.deepEqual(dustFor("runner-projected", "runner-n-2", true), { none: true, allOver: 0 });
  assert.deepEqual(dustFor("drive-projected", "floor-1", true), { none: true, allOver: 0 });
  assert.deepEqual(dustFor("runner-granite-red", "runner-n-2", true), { none: false, allOver: 0.5 });
  assert.deepEqual(dustFor("chalk-bed-curb", "bed-n", true), { none: false, allOver: 0.5 });
  assert.deepEqual(dustFor("chalk-bed-curb", "bed-s", false), { none: false, allOver: 0 });
  assert.deepEqual(dustFor("weathered-oak", "runner-post", true), { none: false, allOver: 0.5 });
  assert.deepEqual(dustFor("weathered-oak", "post", true), { none: false, allOver: 0 });
  // A material whose own maps carry the dust (dust: "in-texture") wears none drawn, even on the open pair's bed.
  assert.deepEqual(dustFor("chalk-bed-curb", "bed-s", true, true), { none: true, allOver: 0 });
  assert.deepEqual(dustFor("runner-floor-boards", "floor-0", false, true), { none: true, allOver: 0 });
  // The no-dust define survives a copy (a baked area's lightmapped copy of a projected stone).
  const m = new Triplanar(lib, variant(), 0, false, true, false);
  m.defines = { ...m.defines, LIB_NODUST: "" };
  assert.ok("LIB_NODUST" in (m.clone().defines ?? {}));
});

test("a card's maps repeat along it but not down it; tiling maps repeat both ways", () => {
  assert.deepEqual(wrapFor(false), { s: RepeatWrapping, t: RepeatWrapping });
  // The reeds' tall clumps reach V -0.074: clamped, their tops take the image's top row, not its dark foot.
  assert.deepEqual(wrapFor(true), { s: RepeatWrapping, t: ClampToEdgeWrapping });
});

test("each Basis parse owns an independent in-bounds member", () => {
  const original = Uint8Array.from([1,2,3,4]).buffer;
  const member = previewMember(original, [1,2])!;
  const consumed = structuredClone(member, {transfer:[member]});
  assert.deepEqual([...new Uint8Array(consumed)], [2,3]);
  assert.deepEqual([...new Uint8Array(previewMember(original,[0,4])!)], [1,2,3,4]);
  for (const range of [undefined, [], [1], [1,1,1], [-1,1], [0,0], [1,-1], [1,5], [0.5,1], [0,Infinity], [NaN,1]]) {
    assert.equal(previewMember(original,range), undefined);
  }
});

/** A library with three hand-made slots, as apply() and start() leave them: no fetching. */
function libraryWith() {
  const renderer = { extensions: { has: () => false, get: () => null }, capabilities: { isWebGL2: true }, properties: { get: () => ({}) } } as never;
  const lib = new MaterialLibrary(renderer, "phone");
  const slots = (lib as unknown as { slots: Map<string, ReturnType<typeof slot>> }).slots;
  const job = (kind: string) => ({ url: `${kind}.ktx2`, kind, apply: () => {} });
  function slot(key: string) {
    const none = { base: 0, orm: 0, normal: 0, detail: 0 };
    const u = { tNormal: { value: null as Texture | null }, uHasNormal: { value: 0 }, uNormalFade: { value: 0 } };
    return { key, material: { u }, core: [job("base"), job("orm")], normal: [job("detail"), job("normal")], lite: [], liteCap: 0,
      kinds: ["base", "orm", "normal", "detail"], landed: { ...none }, applied: { ...none }, lent: undefined as Texture | undefined };
  }
  for (const k of ["wall", "roof", "water"]) slots.set(k, slot(k));
  (lib as unknown as { started: boolean }).started = true;
  return { lib, slots, firstJobs: () => (lib as unknown as { firstJobs: { kind: string }[] }).firstJobs.map((j) => j.kind) };
}

test("behind the opening view the first view leaves the normal maps for after, and waits for everything else", async () => {
  const { lib, slots, firstJobs } = libraryWith();
  const needs = new Map([["wall", 1024], ["roof", 1024]]);
  lib.setFirstView([...needs.keys()], needs, true);
  assert.deepEqual(firstJobs().sort(), ["base", "base", "detail", "detail", "orm", "orm"]);
  assert.deepEqual(slots.get("wall")!.normal.map((j) => j.kind), ["normal"], "still queued, to come straight after");
  let done = false;
  void lib.whenCovered(needs, WITHOUT_NORMALS).then(() => { done = true; });
  const waiters = lib as unknown as { settleWaiters(): void };
  for (const k of needs.keys()) Object.assign(slots.get(k)!.landed, { base: Infinity, orm: Infinity });
  waiters.settleWaiters();
  await Promise.resolve();
  assert.equal(done, false, "a detail map is part of the colour: waited for");
  for (const k of needs.keys()) slots.get(k)!.landed.detail = Infinity;
  waiters.settleWaiters();
  await Promise.resolve();
  assert.equal(done, true);
  assert.equal(lib.covers(needs), false, "and the normals are still owed");
});

test("without the opening view the first view takes its normals as before", () => {
  const { lib, firstJobs } = libraryWith();
  lib.setFirstView(["wall"], new Map([["wall", 1024]]));
  assert.deepEqual(firstJobs().sort(), ["base", "detail", "normal", "orm"]);
});

test("the opening view's normal maps are shown at full strength until the session's own are in, never over them", () => {
  const { lib, slots } = libraryWith();
  const a = new Texture(), b = new Texture();
  slots.get("roof")!.applied.normal = Infinity; // its own landed first
  lib.lend(new Map([["wall", a], ["roof", b], ["not-yet", b]]));
  assert.equal(slots.get("wall")!.material.u.tNormal.value, a);
  assert.deepEqual([slots.get("wall")!.material.u.uHasNormal.value, slots.get("wall")!.material.u.uNormalFade.value], [1, 1]);
  assert.equal(slots.get("roof")!.material.u.tNormal.value, null);
  // A slot made after the loan (the app's materials come after the hand-over begins) gets it then.
  slots.set("not-yet", libraryWith().slots.get("water")!);
  (lib as unknown as { takeLoans(): void }).takeLoans();
  assert.equal(slots.get("not-yet")!.material.u.tNormal.value, b);
});

test("a variant's colour gain: by area where the card says so, kept by copies, absent otherwise", () => {
  const tinted: LibVariant = { ...variant(), diffuseGain: [1.2, 1, 0.5], tintByArea: { chalk: [1.1, 1, 0.9], plain: [-3.8, -0.8, 1.6, 2.8] } };
  const m = new Triplanar(lib, tinted, 0, false, true);
  assert.ok("LIB_GAIN" in m.defines! && "LIB_GAIN" in m.clone().defines!);
  assert.deepEqual(m.u.uGain.value.toArray(), [1.2, 1, 0.5]);
  assert.deepEqual(m.u.uGainChalk.value.toArray(), [1.1, 1, 0.9]);
  assert.deepEqual(m.u.uGainPlain.value.toArray(), [-3.8, 0.8, 1.6, 2.8]); // model y is world -z
  assert.match(compile(m).fragmentShader, /diffuseColor\.rgb \*= mix\(mix\(uGain, uGainChalk, gainChalk\), vec3\(1\.0\), gainPlain\);/);
  // Without areas the one gain holds everywhere (the chalk's is the same, and no place is left out).
  const plain = new Triplanar(lib, { ...variant(), diffuseGain: [1.5, 2, 1.2] }, 0, false, true);
  assert.deepEqual(plain.u.uGainChalk.value.toArray(), [1.5, 2, 1.2]);
  assert.deepEqual(plain.u.uGainPlain.value.toArray().slice(2), [-2, -1]);
  assert.ok(!("LIB_GAIN" in (new Triplanar(lib, variant(), 0, false, true).defines ?? {})));
});

test("the ground floor's tints change its hue and keep its brightness", () => {
  const card = JSON.parse(readFileSync(new URL("../../../assets/materials/runner-floor-boards/material.json", import.meta.url), "utf8"));
  const floor = card.variants.find((v: { id: string }) => v.id === "default");
  const linear = (hex: string, i: number) => (((parseInt(hex.slice(1 + 2 * i, 3 + 2 * i), 16) / 255 + 0.055) / 1.055) ** 2.4);
  const mean = [0, 1, 2].map((i) => linear(floor.achieved_median_srgb_hex, i));
  const luminance = (c: number[]) => 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
  for (const gain of [floor.diffuseGain, floor.tintByArea.chalk]) {
    const kept = luminance(mean.map((c, i) => c * gain[i])) / luminance(mean);
    assert.ok(Math.abs(kept - 1) < 0.005, `brightness x${kept.toFixed(3)}`);
  }
});

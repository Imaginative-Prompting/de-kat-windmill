// node --test src/ui/highlighter.test.ts : the part highlight puts back only what it took, and never over a newer material.
import { test } from "node:test";
import assert from "node:assert/strict";
import { BoxGeometry, Group, Mesh, MeshStandardMaterial } from "three";
import type { Material } from "three";
import { Highlighter } from "./labels.ts";

/** A part (a group) with one mesh in a material that says when it's disposed. */
function part(material: Material | Material[] = new MeshStandardMaterial({ name: "original" })) {
  const g = new Group(), m = new Mesh(new BoxGeometry(), material);
  g.add(m);
  return { g, m };
}
const disposed = (m: Material) => { const d = { yes: false }; m.addEventListener("dispose", () => { d.yes = true; }); return d; };

test("a pulse glows a copy and, once it has faded, puts the original back and disposes only its copy", () => {
  const h = new Highlighter(), { g, m } = part(), original = m.material as Material, o = disposed(original);
  h.pulse([g], 0.3, 1.4);
  const glow = m.material as MeshStandardMaterial;
  assert.notEqual(glow, original);
  assert.ok(glow.emissiveIntensity > 0);
  const gd = disposed(glow);
  h.update(0.7);
  assert.equal(m.material, glow);
  h.update(0.8);
  assert.equal(m.material, original);
  assert.ok(gd.yes, "its glow copy is disposed");
  assert.ok(!o.yes, "the original is never disposed");
  assert.ok(!h.active && !h.pulsing);
});

test("a material swapped in during a pulse (the grey model's toggle) survives the pulse's end, undisposed", () => {
  const h = new Highlighter(), { g, m } = part(), original = m.material as Material;
  h.pulse([g], 0.3, 1.4);
  const glow = m.material as Material, gd = disposed(glow);
  const newer = new MeshStandardMaterial({ name: "grey" }), nd = disposed(newer);
  m.material = newer; // the library's grey(): every dressed mesh in its other material, mid-pulse
  h.update(2);
  assert.equal(m.material, newer, "the newer material stays");
  assert.notEqual(m.material, original);
  assert.ok(!nd.yes, "the newer material is not disposed");
  assert.ok(gd.yes, "its own glow copy is still disposed");
});

test("a held highlight (a part's card) cleared after a swap leaves the swap", () => {
  const h = new Highlighter(), { g, m } = part();
  h.set([g], 0.45);
  const newer = new MeshStandardMaterial({ name: "grey" });
  m.material = newer;
  h.clear();
  assert.equal(m.material, newer);
});

test("a multi-material mesh gets its whole array back, and a swapped array is left alone", () => {
  const a = new MeshStandardMaterial({ name: "a" }), b = new MeshStandardMaterial({ name: "b" });
  const h = new Highlighter(), { g, m } = part([a, b]), original = m.material;
  h.pulse([g]);
  assert.ok(Array.isArray(m.material) && m.material[0] !== a && m.material[1] !== b);
  h.update(2);
  assert.equal(m.material, original);
  h.pulse([g]);
  const swapped = [new MeshStandardMaterial(), new MeshStandardMaterial()];
  m.material = swapped;
  h.update(2);
  assert.equal(m.material, swapped);
});

test("a second highlight while one is lit puts the first's original back first (set clears)", () => {
  const h = new Highlighter(), { g, m } = part(), original = m.material;
  h.pulse([g]);
  h.set([g], 0.45);
  assert.notEqual(m.material, original);
  h.clear();
  assert.equal(m.material, original);
});

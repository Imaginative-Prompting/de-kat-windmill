// node --test src/model/probe.test.ts : glass (review, 1 Dec: the Red Room's panes, the frames look through them). The
// eye sees through a pane; a camera's room, clearance and path keep it solid.
import { test } from "node:test";
import assert from "node:assert/strict";
import { BoxGeometry, Group, Mesh, MeshPhysicalMaterial, MeshStandardMaterial, Vector3 } from "three";
import { indexMill } from "./mill.ts";
import { makeProbe } from "./probe.ts";

/** A part with one 2 x 2 m upright panel 4 cm thick at z = 0, in the given material. */
function scene(material: MeshStandardMaterial) {
  const root = new Group(), part = new Group();
  part.name = "part:window";
  const pane = new Mesh(new BoxGeometry(2, 2, 0.04), material);
  pane.position.set(0, 1.5, 0);
  part.add(pane);
  root.add(part);
  root.updateMatrixWorld(true);
  return { mill: indexMill(root, "glb"), pane };
}
const eye = new Vector3(0, 1.5, 1), behind = new Vector3(0, 1.5, -1), dir = new Vector3(0, 0, -1);

test("glass: a library glass material, glTF transmission, or blended alpha under 0.7; not an opaque panel or a lamp", () => {
  assert.equal(scene(new MeshPhysicalMaterial({ transmission: 1 })).mill.glass.length, 1);
  assert.equal(scene(new MeshStandardMaterial({ transparent: true, opacity: 0.3 })).mill.glass.length, 1);
  assert.equal(scene(new MeshStandardMaterial({ transparent: true, opacity: 0.9 })).mill.glass.length, 0);
  assert.equal(scene(new MeshStandardMaterial()).mill.glass.length, 0);
  // The library decides (contract): a grey GLB material wearing window-glass is glass; the lamps' frosted glass isn't.
  const wearing = (material: string, variant: string) => { const m = new MeshStandardMaterial(); m.userData.library = { material, variant }; return m; };
  assert.equal(scene(wearing("window-glass", "clear")).mill.glass.length, 1);
  assert.equal(scene(wearing("runner-lamp", "glass")).mill.glass.length, 0);
  assert.equal(scene(wearing("weathered-oak", "chalk-dusted")).mill.glass.length, 0);
});

test("sight passes a pane; room, clearance and a camera's path don't", () => {
  const { mill, pane } = scene(new MeshPhysicalMaterial({ transmission: 1 }));
  assert.ok(mill.solids.includes(pane), "glass is solid for the camera");
  const probe = makeProbe(mill);
  assert.ok(probe.sees(eye, behind), "the eye sees through it");
  assert.equal(probe.hit(eye, dir, 5, true), Infinity, "a sight ray passes it");
  assert.equal(probe.hitObject(eye, dir, 5, true), null);
  assert.ok(Math.abs(probe.hit(eye, dir, 5) - 0.98) < 1e-6, "a solid ray stops at its face");
  assert.equal(probe.hitObject(eye, dir, 5)?.object, pane);
  assert.ok(probe.blocked(eye, behind), "a camera can't fly through it");
  assert.ok(!probe.room(new Vector3(0, 1.5, 0.2), 0.3), "nor stand within 0.3 m of it");
  assert.ok(Math.abs(probe.clearance(new Vector3(0, 1.5, 0.5)) - 0.48) < 1e-6);
});

test("an opaque wall in its place still blocks sight", () => {
  const probe = makeProbe(scene(new MeshStandardMaterial()).mill);
  assert.ok(!probe.sees(eye, behind));
  assert.ok(Math.abs(probe.hit(eye, dir, 5, true) - 0.98) < 1e-6);
});

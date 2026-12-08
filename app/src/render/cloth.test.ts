// node --test src/render/cloth.test.ts : each sail shows exactly the cloth node its setting names; a missing node is
// reported; a model without cloth nodes is left alone.
import { test } from "node:test";
import assert from "node:assert/strict";
import { Group, Mesh, BoxGeometry } from "three";
import type { Object3D } from "three";
import { CLOTH_SETTINGS, SailCloth, clothNodeName, inCloth } from "./cloth.ts";
import type { Cloth } from "../sim/sails.ts";

// A sail as GLTFLoader leaves it: node names sanitised, the glTF's own name in userData.name.
function sail(n: number, settings: readonly Cloth[] = CLOTH_SETTINGS): { part: Group; nodes: Map<Cloth, Group>; lattice: Mesh } {
  const part = new Group(); part.userData.name = `part:sail-${n}`; part.name = `partsail-${n}`;
  const lattice = new Mesh(new BoxGeometry()); part.add(lattice);
  const nodes = new Map<Cloth, Group>();
  for (const c of settings) {
    const g = new Group(); g.userData.name = clothNodeName(c); g.name = clothNodeName(c).replace(":", "");
    g.add(new Mesh(new BoxGeometry())); part.add(g); nodes.set(c, g);
  }
  return { part, nodes, lattice };
}
const parts = (sails: Group[]) => new Map<string, Object3D>(sails.map((s, i) => [`sail-${i + 1}`, s]));

test("the sim's seven settings name the nodes: spaces hyphenated", () => {
  assert.deepEqual(CLOTH_SETTINGS.map(clothNodeName), ["cloth:vol", "cloth:duikertje", "cloth:lange-halve", "cloth:halve", "cloth:hoge-lijn", "cloth:stormeindje", "cloth:bare"]);
});

test("each sail shows exactly its set cloth; the lattice always; only changed sails are touched", () => {
  const s = [1, 2, 3, 4].map((n) => sail(n));
  const cloth = new SailCloth(parts(s.map((x) => x.part)));
  assert.deepEqual(cloth.missing(), []);
  cloth.apply(["vol", "halve", "bare", "hoge lijn"]);
  const visible = (i: number) => [...s[i].nodes].filter(([, g]) => g.visible).map(([c]) => c);
  assert.deepEqual([0, 1, 2, 3].map(visible), [["vol"], ["halve"], ["bare"], ["hoge lijn"]]);
  assert.ok(s.every((x) => x.lattice.visible));
  // Something else toggling a node is left alone until that sail's setting changes.
  s[0].nodes.get("halve")!.visible = true;
  cloth.apply(["vol", "halve", "bare", "stormeindje"]);
  assert.equal(s[0].nodes.get("halve")!.visible, true);
  assert.deepEqual(visible(3), ["stormeindje"]);
  assert.deepEqual(cloth.showing(), ["vol", "halve", "bare", "stormeindje"]);
});

test("a missing node is named; a model without cloth nodes has nothing missing and nothing to switch", () => {
  const s = [sail(1), sail(2, CLOTH_SETTINGS.filter((c) => c !== "duikertje")), sail(3), sail(4)];
  assert.deepEqual(new SailCloth(parts(s.map((x) => x.part))).missing(), ["sail-2 cloth:duikertje"]);
  const bare = [1, 2, 3, 4].map((n) => sail(n, []));
  const none = new SailCloth(parts(bare.map((x) => x.part)));
  assert.equal(none.present, false);
  assert.deepEqual(none.missing(), []);
  none.apply(["vol", "vol", "vol", "vol"]);
  assert.ok(bare.every((x) => x.lattice.visible));
});

test("inCloth: a mesh under a cloth node, not the sail's other meshes", () => {
  const s = sail(1);
  assert.equal(inCloth(s.nodes.get("vol")!.children[0]), true);
  assert.equal(inCloth(s.lattice), false);
});

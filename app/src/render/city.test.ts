import { test } from "node:test";
import assert from "node:assert/strict";
import { Layers, Texture, Vector3 } from "three";
import type { InstancedBufferGeometry, Mesh } from "three";
import { existsSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { cityMeshes, fitUv, groundGeometry, houseTemplate, outlineGeometry } from "./city.ts";
import { decodeCity } from "./city-data.ts";
import { bridgesAndLandmarks, joinBridges } from "./city-shapes.ts";
import type { CityHead } from "./city-data.ts";
import { REFLECT_LAYER } from "./mirror.ts";

test("fitUv recovers the mapping a flat sheet was made with", () => {
  const uv = (x: number, z: number): [number, number] => [x / 3.5 + 2, -z / 3.5 - 1];
  const corners = [[-224, -224], [21.3, -224], [21.3, 224], [-224, 224], [0, 5]];
  const fit = fitUv(corners.length, (i) => [corners[i][0], corners[i][1], ...uv(corners[i][0], corners[i][1])]);
  for (const [x, z] of [[0, 0], [5000, -9000], [-31, 17]]) {
    const [u, v] = fit(x, z), [wu, wv] = uv(x, z);
    assert.ok(Math.abs(u - wu) < 1e-6 && Math.abs(v - wv) < 1e-6, `${x},${z}`);
  }
  assert.throws(() => fitUv(3, (i) => [i, 2 * i, 0, 0]), /don't span a plane/);
});

/** Every triangle of an indexed or plain geometry, as three points. */
function triangles(pos: ArrayLike<number>, index: ArrayLike<number> | null): Vector3[][] {
  const at = (i: number) => new Vector3(pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2]);
  const n = index ? index.length : pos.length / 3;
  const out: Vector3[][] = [];
  for (let i = 0; i < n; i += 3) out.push([0, 1, 2].map((k) => at(index ? index[i + k] : i + k)));
  return out;
}
const normalOf = ([a, b, c]: Vector3[]) => b.clone().sub(a).cross(c.clone().sub(a)).normalize();

test("the ground disc faces up everywhere and reaches past 30 km", () => {
  const g = groundGeometry(-0.53);
  const pos = g.attributes.position.array;
  for (const t of triangles(pos, g.index!.array)) assert.ok(normalOf(t).y > 0.999);
  let far = 0;
  for (let i = 0; i < pos.length; i += 3) far = Math.max(far, Math.hypot(pos[i], pos[i + 2]));
  assert.ok(far > 30000);
});

test("the house template's faces all point outwards", () => {
  const { t, index } = houseTemplate();
  // A 4 m by 2 m house, eaves at 3 m, ridge at 4.5 m: the same corners the vertex shader places.
  const pos: number[] = [];
  for (let i = 0; i < t.length; i += 4) pos.push(t[i] * 2, t[i + 2] === 0 ? 0 : t[i + 2] === 1 ? 3 : 4.5, t[i + 1] * 1);
  const centre = new Vector3(0, 2, 0);
  for (const tri of triangles(pos, index)) {
    const middle = tri[0].clone().add(tri[1]).add(tri[2]).divideScalar(3);
    assert.ok(normalOf(tri).dot(middle.sub(centre)) > 0, "a face turned inwards would vanish");
  }
});

test("an extruded outline's walls face out and its roof up", () => {
  const g = outlineGeometry([{ style: 6, height: 7, pts: [[0, 0], [10, 0], [10, 4], [4, 4], [4, 9], [0, 9]] }], 0);
  const pos = g.attributes.position.array, nor = g.attributes.normal.array;
  let roof = 0;
  triangles(pos, null).forEach((tri, k) => {
    const n = new Vector3(nor[k * 9], nor[k * 9 + 1], nor[k * 9 + 2]);
    assert.ok(normalOf(tri).dot(n) > 0.99, `triangle ${k} winds against its normal`);
    if (n.y > 0.5) { roof++; return; }
    // A step outwards from the wall's middle leaves the outline.
    const m = tri[0].clone().add(tri[1]).add(tri[2]).divideScalar(3).addScaledVector(n, 0.05);
    const e = m.x, north = -m.z;
    const inside = (e > 0 && e < 10 && north > 0 && north < 4) || (e > 0 && e < 4 && north > 0 && north < 9);
    assert.ok(!inside, `wall ${k} faces into the building at ${e.toFixed(1)}, ${north.toFixed(1)}`);
  });
  assert.equal(roof, 4);
});

const file = (name: string) => fileURLToPath(new URL(`../../public/city/${name}`, import.meta.url));

test("the committed city is five draws, its water copies are never the eye's, and a phone's triangles keep their budget", { skip: !existsSync(file("city.bin")) }, () => {
  const head = JSON.parse(readFileSync(file("city.json"), "utf8")) as CityHead;
  const b = readFileSync(file("city.bin"));
  const data = decodeCity(head, b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer);
  const tris = (m: Mesh) => {
    const g = m.geometry as InstancedBufferGeometry;
    const each = (g.index ? g.index.count : g.attributes.position.count) / 3;
    return g.isInstancedBufferGeometry ? each * g.instanceCount : each;
  };
  const eye = new Layers(), water = new Layers();
  water.set(REFLECT_LAYER);
  for (const phone of [true, false]) {
    const meshes = cityMeshes(head, data, { phone, waterY: -0.53, atlas: new Texture() }).children as Mesh[];
    const seen = meshes.filter((m) => m.layers.test(eye));
    assert.deepEqual(seen.map((m) => m.name), ["city-ground", "city-houses", "city-trees", "city-mills", "city-structures"]);
    const mirrored = meshes.filter((m) => m.layers.test(water));
    assert.ok(mirrored.every((m) => m.name !== "city-houses" && m.name !== "city-ground"), "the mirror takes a near copy of the houses");
    for (const m of meshes) assert.ok(m.layers.test(eye) || /^city-mirror-/.test(m.name), `${m.name} is drawn by neither`);
    if (!phone) continue;
    const sum = (list: Mesh[]) => list.reduce((n, m) => n + tris(m), 0);
    // The phone's view of the mill has about 0.50 M of its own over its passes; the city may add as much again.
    assert.ok(sum(seen) + sum(mirrored) < 500_000, `the city: ${sum(seen)} seen + ${sum(mirrored)} mirrored`);
  }
});

test("a bridge cut into several ways is one span, its deck level from side to side", () => {
  // Running south-west-ish, in three pieces, the middle one listed backwards; and a footpath beside it of another width.
  const at = (d: number): [number, number] => [-200 - d * 0.97, -390 + d * 0.24];
  const way = (a: number, b: number, w = 9) => ({ name: null, w, len: Math.abs(b - a), pts: [at(a), at(b)] });
  const joined = joinBridges([way(0, 60), way(130, 60), way(130, 175), way(0, 175, 3.2)]);
  assert.deepEqual(joined.map((b) => [b.w, Math.round(b.len), b.pts.length]), [[9, 175, 4], [3.2, 175, 2]]);

  const g = bridgesAndLandmarks([way(0, 60), way(130, 60), way(130, 175)], [], 0);
  const nor = g.attributes.normal.array, pos = g.attributes.position.array;
  const east = at(175)[0] - at(0)[0], north = at(175)[1] - at(0)[1], run = Math.hypot(east, north);
  const side = new Vector3(north / run, 0, east / run); // across the deck, in world x and z
  let highest = 0;
  triangles(pos, null).forEach((tri, k) => {
    // The deck's own top faces: they look up and are as wide as the deck (a hand rail's or a pier's are small).
    const area = tri[1].clone().sub(tri[0]).cross(tri[2].clone().sub(tri[0])).length() / 2;
    if (nor[k * 9 + 1] < 0.7 || area < 15) return;
    assert.ok(Math.abs(nor[k * 9] * side.x + nor[k * 9 + 2] * side.z) < 0.02, "a deck rolled to one side");
    highest = Math.max(highest, tri[0].y);
  });
  // Up once: the middle, where two of the ways meet, is still high.
  let middle = 0;
  for (let i = 0; i < pos.length; i += 3) {
    const along = ((pos[i] - at(0)[0]) * east + (-pos[i + 2] - at(0)[1]) * north) / run;
    if (Math.abs(along - 60) < 4) middle = Math.max(middle, pos[i + 1]);
  }
  assert.ok(highest > 3.5 && middle > 3.5, `highest ${highest}, at the join ${middle}`);
});

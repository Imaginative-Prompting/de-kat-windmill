import { test } from "node:test";
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { chunkRects, decodeCity, hash01, NEAR_R, ROOF_FLAT } from "./city-data.ts";
import type { CityHead, Rects } from "./city-data.ts";

const file = (name: string) => fileURLToPath(new URL(`../../public/city/${name}`, import.meta.url));
const head = () => JSON.parse(readFileSync(file("city.json"), "utf8")) as CityHead;
const bytes = () => { const b = readFileSync(file("city.bin")); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer; };

test("a two-building file decodes to the numbers it was written from", () => {
  // Columns: east, north (int16, 0.25 m), then angle, half length, half width, eave, rise, style (uint8).
  const buf = new ArrayBuffer(20 + 16 + 5); // two rectangles, one three-point outline, one tree
  const v = new DataView(buf);
  v.setInt16(0, 400, true); v.setInt16(2, -800, true);
  v.setInt16(4, -40, true); v.setInt16(6, 4000, true);
  [64, 128, 20, 40, 12, 16, 15, 30, 10, 0, 1, 0x40 | 4].forEach((x, i) => v.setUint8(8 + i, x));
  // The pairs above are per column: angle[2], hl[2], hw[2], eave[2], rise[2], style[2].
  v.setUint16(20, 3, true); v.setUint8(22, 6 | ROOF_FLAT); v.setUint8(23, 35);
  [[0, 0], [40, 0], [0, 40]].forEach(([x, y], i) => { v.setInt16(24 + i * 4, x, true); v.setInt16(26 + i * 4, y, true); });
  v.setInt16(36, 8, true); v.setInt16(38, -8, true); v.setUint8(40, 50);
  const h = {
    version: 1,
    bin: { url: "", bytes: buf.byteLength, sections: { rects: { offset: 0, count: 2 }, polys: { offset: 20, count: 1 }, trees: { offset: 36, count: 1 } } },
  } as unknown as CityHead;
  const { rects, polys, trees } = decodeCity(h, buf);
  assert.deepEqual([...rects.e], [100, -200]);
  assert.deepEqual([...rects.n], [-10, 1000]);
  assert.ok(Math.abs(rects.angle[0] - Math.PI / 4) < 1e-6 && Math.abs(rects.angle[1] - Math.PI / 2) < 1e-6);
  assert.deepEqual([...rects.hl], [5, 10]);
  assert.deepEqual([...rects.hw], [3, 4]);
  assert.equal(rects.eave.length, 2);
  assert.deepEqual([...rects.style], [1, 0x44]);
  assert.deepEqual(polys, [{ style: 6 | ROOF_FLAT, height: 7, pts: [[0, 0], [10, 0], [0, 10]] }]);
  assert.deepEqual([[...trees.e], [...trees.n]], [[2], [-2]]);
  assert.ok(Math.abs(trees.h[0] - 10) < 1e-6);
});

test("a file of the wrong length or version is refused", () => {
  const h = { version: 1, bin: { bytes: 8, sections: {} } } as unknown as CityHead;
  assert.throws(() => decodeCity(h, new ArrayBuffer(4)), /the header says 8/);
  assert.throws(() => decodeCity({ ...h, version: 2 }, new ArrayBuffer(8)), /version 2/);
});

test("near buildings are all drawn; a phone drops only the far ring's small, low ones", () => {
  const list = [[100, 100, 2, 2, 3], [-NEAR_R - 50, 0, 3, 3, 3], [0, NEAR_R + 50, 9, 5, 3], [NEAR_R + 50, -10, 3, 3, 12]];
  const col = (i: number) => Float32Array.from(list.map((r) => r[i]));
  const rects = { count: 4, e: col(0), n: col(1), hl: col(2), hw: col(3), eave: col(4), rise: new Float32Array(4), angle: new Float32Array(4), style: new Uint8Array(4) } as Rects;
  const all = (c: ReturnType<typeof chunkRects>) => [[...c.inner, ...c.near].sort(), [...c.far].sort()];
  assert.deepEqual(all(chunkRects(rects, false)), [[0], [1, 2, 3]]);
  assert.deepEqual(all(chunkRects(rects, true)), [[0], [2, 3]]);
});

test("hash01 is the same every time and stays in 0..1", () => {
  const a = Array.from({ length: 2000 }, (_, i) => hash01(i, 5));
  assert.deepEqual(a.slice(0, 5), Array.from({ length: 5 }, (_, i) => hash01(i, 5)));
  assert.ok(a.every((x) => x >= 0 && x < 1));
  assert.ok(Math.abs(a.reduce((s, x) => s + x, 0) / a.length - 0.5) < 0.03);
});

test("the committed city: it decodes, keeps clear of the model's own ground, and holds what the credit names", { skip: !existsSync(file("city.bin")) }, () => {
  const h = head();
  const { rects, polys, trees } = decodeCity(h, bytes());
  assert.ok(rects.count > 30000 && polys.length > 300 && trees.count > 8000, `${rects.count} ${polys.length} ${trees.count}`);
  for (let i = 0; i < rects.count; i++) assert.ok(Math.hypot(rects.e[i], rects.n[i]) > 20, "a building on the mill's own site");
  for (let i = 0; i < trees.count; i++) assert.ok(Math.hypot(trees.e[i], trees.n[i]) > 70, "a tree on the mill's own site");
  assert.ok(!h.mills.some((m) => m.name === "De Kat"), "De Kat itself is the model");
  for (const name of ["De Zoeker", "Het Jonge Schaap", "De Gekroonde Poelenburg"]) assert.ok(h.mills.some((m) => m.name === name), name);
  assert.ok(h.credit.some((c) => c.includes("OpenStreetMap contributors")));
  assert.ok(h.credit.some((c) => c.includes("3DBAG by tudelft3d and 3DGI")));
});

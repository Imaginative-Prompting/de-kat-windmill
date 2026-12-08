// node --test src/render/baked.test.ts : the probe atlas has each probe's 27 SH floats where library.ts's shader unpacks them
// (three's layout per grid: sub-volume t holds floats 4t..4t+3 at slice t*(nz+2)+1+iz, padded along z; grids stacked along
// z from their z0, at the atlas's corner in x and y, their edge texels repeated past their own size).
import { test } from "node:test";
import assert from "node:assert/strict";
import { BoxGeometry, DataUtils, Mesh } from "three";
import { applySwaps, nightMismatch, packNight, packProbes, readNight } from "./baked.ts";
import { LoadError } from "../model/fetch.ts";
import { HIDDEN_LAYER } from "./batch.ts";

test("probe atlas: every grid's probes where the shader reads them, padding and edges included", () => {
  // Probe i's coefficient k, channel c = g * 1000 + i * 30 + k * 3 + c (distinct, exactly representable as half floats).
  const grid = (g: number, res: [number, number, number]) => ({
    resolution: res, bounds_min: [0, 0, 0] as [number, number, number], bounds_max: [1, 1, 1] as [number, number, number],
    probes: Array.from({ length: res[0] * res[1] * res[2] }, (_, i) => Array.from({ length: 9 }, (_, k) => [0, 1, 2].map((c) => g * 1000 + i * 30 + k * 3 + c) as [number, number, number])),
  });
  const a = grid(0, [2, 1, 3]), b = grid(1, [3, 2, 2]);
  const packed = packProbes([{ name: "a", probes: a }, { name: "b", probes: b, owns: true }]);
  const [W, H, D] = packed.size;
  assert.deepEqual(packed.size, [3, 2, 7 * 5 + 7 * 4]);
  assert.equal(packed.texture.image.width, W);
  assert.equal(packed.texture.image.depth, D);
  assert.deepEqual(packed.grids.map((g) => [g.name, g.z0, g.owns]), [["a", 0, false], ["b", 35, true]]);
  const data = packed.texture.image.data as Uint16Array;
  const texel = (x: number, y: number, z: number) => Array.from(data.subarray((x + W * (y + H * z)) * 4, (x + W * (y + H * z)) * 4 + 4), (h) => DataUtils.fromHalfFloat(h));
  for (const [g, p] of [[packed.grids[0], a], [packed.grids[1], b]] as const) {
    const [nx, ny, nz] = p.resolution, padded = nz + 2;
    for (let iz = 0; iz < nz; iz++) for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      // Past the grid's own x and y: its edge probe.
      const flat = p.probes[Math.min(x, nx - 1) + nx * (Math.min(y, ny - 1) + ny * iz)].flat();
      for (let t = 0; t < 7; t++) {
        const want = [0, 1, 2, 3].map((c) => flat[4 * t + c] ?? 0), z = g.z0 + t * padded;
        assert.deepEqual(texel(x, y, z + 1 + iz), want, `${g.name}: probe ${x},${y},${iz} sub-volume ${t}`);
        if (iz === 0) assert.deepEqual(texel(x, y, z), want, "front padding copies the first slice");
        if (iz === nz - 1) assert.deepEqual(texel(x, y, z + nz + 1), want, "back padding copies the last slice");
      }
    }
  }
});

test("lighting an area and leaving it puts every mesh back where it was, however many times", () => {
  const mesh = (layer: number) => { const m = new Mesh(new BoxGeometry()); m.layers.set(layer); return m; };
  // A batch swapped for a remainder; a batch whose leftover members couldn't merge (loose); an unbatched relit mesh.
  const batchA = mesh(0), remainder = mesh(0), restA = [mesh(HIDDEN_LAYER), mesh(HIDDEN_LAYER)];
  remainder.visible = false;
  const batchB = mesh(0), loose = [mesh(HIDDEN_LAYER), mesh(HIDDEN_LAYER), mesh(HIDDEN_LAYER)];
  const single = mesh(0);
  const area = { swaps: [{ batch: batchA, remainder, rest: restA }, { batch: batchB, remainder: null, rest: [] }], singles: [single], loose };
  const drawn = (m: Mesh) => m.visible && m.layers.isEnabled(0);
  for (let round = 0; round < 3; round++) {
    applySwaps(area, true);
    assert.ok(!drawn(batchA) && drawn(remainder) && !drawn(batchB), "lit: the batches off, the remainder on");
    assert.ok(loose.every(drawn), "lit: the loose members draw themselves");
    assert.ok(!drawn(single), "lit: the relit single is off (its lit copy draws)");
    assert.ok(restA.every((m) => m.userData.drawnBy === remainder && !drawn(m)));
    applySwaps(area, false);
    assert.ok(drawn(batchA) && !drawn(remainder) && drawn(batchB), "unlit: the batches back");
    assert.ok(loose.every((m) => !drawn(m) && m.layers.isEnabled(HIDDEN_LAYER)), "unlit: the loose members hidden again (their batch draws them)");
    assert.ok(drawn(single), "unlit: the single draws again");
    assert.ok(restA.every((m) => m.userData.drawnBy === undefined && !drawn(m)));
  }
});

const sh = (v: number, res: [number, number, number]) => ({
  resolution: res, bounds_min: [0, 0, 0] as [number, number, number], bounds_max: [1, 1, 1] as [number, number, number],
  probes: Array.from({ length: res[0] * res[1] * res[2] }, () => Array.from({ length: 9 }, () => [v, v, v] as [number, number, number])),
});

test("night probes: each grid's night block sits `up` texels above its day block, in one texture", () => {
  const day = [{ name: "main", probes: sh(1, [2, 2, 2]) }, { name: "room", id: "room", probes: sh(2, [3, 2, 1]), owns: true }];
  const night = [{ name: "main", probes: sh(5, [2, 2, 2]) }, { name: "room", id: "room", probes: sh(6, [3, 2, 1]), owns: true }];
  const p = packNight(day, night)!;
  assert.equal(p.grids.length, 2, "the shader still sees the day's grids");
  assert.equal(p.up, 7 * 4 + 7 * 3);
  assert.deepEqual(p.grids.map((g) => g.z0), packProbes(day).grids.map((g) => g.z0));
  const [W, H] = p.size, data = p.texture.image.data as Uint16Array;
  const first = (z: number) => DataUtils.fromHalfFloat(data[W * H * z * 4]);
  assert.deepEqual(p.grids.map((g) => [first(g.z0 + 1), first(g.z0 + p.up! + 1)]), [[1, 5], [2, 6]]);
  assert.equal(packNight(day, [night[0]]), null);
  assert.equal(packNight(day, [night[0], { ...night[1], probes: sh(6, [2, 2, 1]) }]), null);
});

const dayBake = { area: "whole-mill", source_glb_sha256: "glb", uv_atlas: { layout_sha256: "atlas" } } as Parameters<typeof nightMismatch>[0];
const nightBake = { ...dayBake, lamps_only: true };

test("a night bake lights the day's copies only from the same export and the same atlas", () => {
  assert.equal(nightMismatch(dayBake, nightBake), null);
  assert.match(nightMismatch(dayBake, dayBake)!, /lamps-only/);
  assert.match(nightMismatch(dayBake, { ...nightBake, area: "drive-floor" })!, /drive-floor/);
  assert.match(nightMismatch(dayBake, { ...nightBake, source_glb_sha256: "other" })!, /export/);
  assert.match(nightMismatch(dayBake, { ...nightBake, uv_atlas: { layout_sha256: "other" } })!, /differently/);
  assert.match(nightMismatch({ ...dayBake, uv_atlas: {} }, nightBake)!, /day bake/);
});

test("no night folder is no error; a bake that doesn't fit says why; a dropped link is asked again", async () => {
  const said: string[] = [], warn = (w: string) => said.push(w);
  const failing = (status: number | null, why: string) => async (url: string): Promise<never> => { throw new LoadError(url, 1, 1, status, why); };
  assert.equal(await readNight(dayBake, failing(404, "HTTP 404"), warn), null);
  assert.equal(await readNight(dayBake, failing(null, "not valid JSON (Unexpected token <)"), warn), null);
  assert.deepEqual(said, []);
  await assert.rejects(readNight(dayBake, failing(null, "network error: Load failed"), warn), /network/);
  await assert.rejects(readNight(dayBake, failing(503, "HTTP 503"), warn), /503/);
  const urls: string[] = [];
  assert.equal(await readNight(dayBake, async (u) => { urls.push(u); return nightBake; }, warn), nightBake);
  assert.deepEqual(urls, ["bake/whole-mill-lamps/manifest.json"]);
  assert.equal(await readNight(dayBake, async () => ({ ...nightBake, source_glb_sha256: "old" }), warn), null);
  assert.equal(said.length, 1);
});

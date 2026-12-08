import assert from "node:assert/strict";
import test from "node:test";
import { workerClient } from "./test-worker.ts";
import { sessionBed } from "../sim/grind/worked-bed.ts";
import { pairGeometry } from "../sim/grind/index.ts";
import { bedMaps } from "../sim/grind/visual.ts";
import { chalkPair } from "../sim/drive.ts";
/** The open chalk pair and the Red Room's, from the dimension sheet (pairs.room): the tests follow the layout. */
const C = chalkPair, R = chalkPair === "n" ? "s" : "n";

test("a scene worker publishes the actual seeded surfaces and each productive cut once", async t => {
  const client = workerClient({ scene: true, seed: 19 });
  t.after(() => client.close());
  const first = await client.ready;
  assert.ok(first.scene?.maps);
  const chalk = sessionBed(C, "chalk", C === "n" ? 19 : 20);
  const ochre = sessionBed(R, "red-ochre", R === "n" ? 19 : 20);
  assert.deepEqual(first.scene.maps[C], bedMaps(chalk, pairGeometry[C]));
  assert.deepEqual(first.scene.maps[R], bedMaps(ochre, pairGeometry[R]));
  chalk.feed(2, 2e-6);
  await client.send({ type: "feed", target: C, kg: 2, sizeM: 2e-6 });
  const fed = client.poses.latest!.scene!;
  assert.deepEqual(fed.maps![C], bedMaps(chalk, pairGeometry[C]));
  assert.deepEqual(fed.maps![R], first.scene.maps[R]);
  await client.send({ type: "feed", target: "tub", kg: 8 });
  let dust = false;
  const cuts = new Set<string>();
  for (let i = 0; i < 32; i++) {
    await client.send({ type: "step", ticks: 240 });
    const frame = client.poses.latest!, scene = frame.scene!;
    assert.deepEqual(scene.dust[C].map(d => d.runner), [1, 2]);
    assert.ok(scene.dust[R].every(d => !d.kgPerSecond));
    dust ||= scene.dust[C].some(d => d.kgPerSecond > 0 && d.colour !== null);
    for (const burst of scene.bursts) {
      assert.ok(frame.events.some(e => e.type === "chisel-strike" && e.id === burst.chiselId && e.timeS === burst.timeS));
      assert.ok(burst.chips.length > 0 && burst.chips.length <= 8);
      const key = burst.chiselId + "/" + burst.strike;
      assert.ok(!cuts.has(key)); cuts.add(key);
    }
  }
  assert.ok(dust); assert.ok(cuts.size > 0);
  await client.send({ type: "clear", pair: C, meshM: .03 });
  const end = client.poses.latest!.scene!;
  assert.ok(end.maps![C].heightM.every(v => !v)); assert.deepEqual(end.bursts, []);
});

test("ordinary worker clients receive no scene payload; the visual tap preserves the simulation", async t => {
  const plain = workerClient(), view = workerClient({ scene: true });
  t.after(() => { plain.close(); view.close(); });
  await Promise.all([plain.ready, view.ready]);
  for (const client of [plain, view]) {
    await client.send({ type: "feed", target: "tub", kg: 3 });
    await client.send({ type: "step", ticks: 2400 });
  }
  const a = plain.poses.latest!, b = view.poses.latest!;
  assert.ok(!("scene" in a)); assert.ok(b.scene);
  assert.deepEqual(a.mill, b.mill); assert.deepEqual(a.events, b.events);
  assert.deepEqual(a.beds, b.beds); assert.deepEqual(a.tub, b.tub);
});

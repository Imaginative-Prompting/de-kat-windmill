import assert from "node:assert/strict";
import test from "node:test";
import { grindCopy, materialContent } from "../../content/materials.ts";
import { MillSimulation } from "../sim.ts";
import { createWind } from "../wind.ts";
import { blendColour, diametersM, massKg } from "./distribution.ts";
import { aimedCell, bedCapacityKg, FeedController, feedPair, shovelKg } from "./feed.ts";
import { pairGeometry, ringCount, sectorCount } from "./geometry.ts";
import { materials } from "./materials.ts";
import type { MaterialId } from "./materials.ts";
import { chalkPair } from "../drive.ts";
/** The open chalk pair and the Red Room's, from the dimension sheet (pairs.room): the tests follow the layout. */
const C = chalkPair, R = chalkPair === "n" ? "s" : "n";

const allIn = { engaged: { n: true, s: true }, chopping: true };
const loose = { engaged: { n: false, s: false }, chopping: false };
const aim = { sector: 0, ring: 5 };
function near(a: number, b: number) {
  assert.ok(Math.abs(a - b) < 1e-8, `${a} versus ${b}`);
}
function checkBalance(c: FeedController) {
  for (const row of Object.values(c.inventory())) near(row.fedKg, row.bedKg + row.tubKg + row.bag.kg);
}

test("each barrel selects its own card and working pair; only dyewood blocks route to the tub", () => {
  const c = new FeedController();
  assert.equal(c.copy, grindCopy);
  for (const id of Object.keys(materialContent) as MaterialId[]) {
    const pair = feedPair(id);
    assert.equal(pair, id === "chalk" ? C : R);
    assert.ok(c.select(id).accepted);
    assert.equal(c.selection.card, materialContent[id]);
    assert.equal(c.selection.station, pair);
    assert.equal(c.selection.shovelKg, shovelKg(id));
    assert.deepEqual(c.select(id, pair === "n" ? "s" : "n"), { accepted: false, reason: "wrong-station" });
    const tub = c.select(id, "tub");
    assert.equal(tub.accepted, id === "logwood" || id === "brazilwood");
  }
  near(shovelKg("chalk"), 1.925);
  const g = pairGeometry.n;
  assert.deepEqual(aimedCell("n", -.01, g.bedRadiusM), { sector: sectorCount - 1, ring: ringCount - 1 });
  assert.deepEqual(aimedCell("n", 2 * Math.PI, g.innerRadiusM), { sector: 0, ring: 0 });
  assert.equal(aimedCell("n", 1, g.innerRadiusM / 2), null);
  assert.equal(aimedCell("s", 0, NaN), null);
});

test("shovel and rake feed the running drive; repeated sieve cuts accumulate the actual masses and colours", () => {
  const c = new FeedController(), bed = c.beds[C];
  const m = new MillSimulation({ wind: createWind({ speed10: 9, fromDeg: 90, turbulence: 0, gusts: [], meanderDeg: 0 }),
    beds: c.beds, initialRpm: 7, brakeRope: 1, engaged: { n: C === "n", s: C === "s" } });
  for (let i = 0; i < 4; i++) assert.ok(c.shovel(allIn, aim).accepted);
  near(massKg(bed.cellDistribution(0, 5)), 2 * shovelKg("chalk"));
  assert.ok(c.sweep(C, 0).accepted);
  const empty = c.collect(C, 75e-6);
  assert.ok(empty.accepted); assert.equal(empty.message, grindCopy.collect.empty);
  m.advance(90);
  assert.ok(m.snapshot().bedWorkJ[C] > 0);
  const first = c.collect(C, 75e-6);
  assert.ok(first.accepted && first.product.kg > 0 && first.retainedKg > 0);
  checkBalance(c);
  m.advance(120);
  const second = c.collect(C, 125e-6);
  assert.ok(second.accepted && second.product.kg > 0);
  const row = c.inventory(75e-6).chalk, bag = row.bag;
  bag.bins.forEach((v, i) => near(v, first.product.bins[i] + second.product.bins[i]));
  assert.deepEqual(bag.colour, blendColour(bag.bins, materials.chalk));
  assert.ok(bag.d50M && bag.d90M && bag.d50M <= bag.d90M && bag.d90M <= 125e-6);
  const through = (d: number) => bag.bins.reduce((s, v, i) => s + (diametersM[i] <= d ? v : 0), 0);
  assert.ok(through(bag.d50M) >= bag.kg * .5 && through(bag.d90M) >= bag.kg * .9);
  near(through(75e-6), bag.passingKg);
  near(row.fedKg, 4 * shovelKg("chalk"));
  bag.bins.fill(999);
  checkBalance(c);
});

test("blocks go through actual strikes to a Red Room bed shovel, a bag and a clean colour change", () => {
  const c = new FeedController(), south = c.beds[R];
  c.select("brazilwood", "tub"); assert.ok(c.shovel(allIn).accepted);
  const fed = c.inventory().brazilwood.fedKg;
  assert.deepEqual(c.transferChips(allIn, aim), { accepted: false, reason: "no-chips-ready" });
  const m = new MillSimulation({ beds: c.beds, engaged: allIn.engaged, chopping: true, brakeRope: 1, initialRpm: 8,
    wind: createWind({ speed10: 10, fromDeg: 90, turbulence: 0, gusts: [], meanderDeg: 0 }) });
  m.advance(60);
  assert.ok(c.tub.observe(m.snapshot().chisel).cutJ > 0);
  const transfer = c.transferChips(allIn, aim);
  assert.ok(transfer.accepted && transfer.kg > 0 && transfer.kg <= shovelKg("brazilwood"));
  near(massKg(south.cellDistribution(0, 5)), transfer.kg / 2);
  near(c.inventory().brazilwood.fedKg, fed); checkBalance(c);
  const woodBag = c.collect(R, .02); assert.ok(woodBag.accepted);
  assert.equal(woodBag.product.kg, transfer.kg);
  c.select("yellow-ochre");
  assert.ok(c.shovel(allIn, aim).accepted);
  assert.equal(c.beds[R], south);
  assert.equal(south.material, materials["yellow-ochre"]);
  m.advance(30);
  assert.ok(c.collect(R, .02).accepted);
  near(c.inventory().brazilwood.bag.kg, transfer.kg);
  near(c.inventory()["yellow-ochre"].bag.kg, shovelKg("yellow-ochre"));
  checkBalance(c);
});

test("refused actions preserve selection, charge, inventory and shaft contact", () => {
  const c = new FeedController();
  const unchanged = (action: () => unknown, reason: string) => {
    const inventory = c.inventory(), selection = c.selection, pos = c.beds[R].runnerPosition(1);
    assert.deepEqual(action(), { accepted: false, reason });
    assert.deepEqual(c.inventory(), inventory); assert.deepEqual(c.selection, selection);
    assert.deepEqual(c.beds[R].runnerPosition(1), pos);
  };
  unchanged(() => c.select("chalk", R), "wrong-station");
  unchanged(() => c.shovel(loose), "pair-not-engaged");
  unchanged(() => c.shovel(allIn, null), "outside-bed");
  unchanged(() => c.collect("n", 0), "invalid-mesh");
  unchanged(() => c.sweep("n", sectorCount), "outside-bed");
  c.select("logwood", "tub");
  unchanged(() => c.shovel(loose), "chopper-not-engaged");
  assert.ok(c.shovel(allIn).accepted);
  c.select("brazilwood", "tub");
  unchanged(() => c.shovel(allIn), "batch-in-use");
  c.select("red-ochre"); assert.ok(c.shovel(allIn, aim).accepted);
  c.select("lapis-lazuli");
  unchanged(() => c.shovel(allIn, aim), "batch-in-use");
  c.select("red-ochre");
  const loads = Math.floor(bedCapacityKg(R, "red-ochre") / shovelKg("red-ochre"));
  for (let i = 1; i < loads; i++) assert.ok(c.shovel(allIn, aim).accepted);
  unchanged(() => c.shovel(allIn, aim), "bed-too-full");
  c.tub.observe([{ id: "chisel-1", strikes: 2 }]);
  unchanged(() => c.transferChips(loose), "pair-not-engaged");
  unchanged(() => c.transferChips(allIn), "batch-in-use");
  checkBalance(c);
});

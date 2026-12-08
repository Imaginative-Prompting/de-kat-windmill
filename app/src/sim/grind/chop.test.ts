import assert from "node:assert/strict";
import test from "node:test";
import { G } from "../kinematics.ts";
import { chisels } from "../drive.ts";
import { MillSimulation } from "../sim.ts";
import { createWind } from "../wind.ts";
import { GrindBed } from "./bed.ts";
import { ChoppingTub, tubDiametersM } from "./chop.ts";
import { massKg } from "./distribution.ts";

const cam = { id: "one", camsPerRev: 2, liftM: .3, phase: 0, liftShare: .25 };
const counts = (strikes: number) => [{ id: "one", strikes }];
const mean = (bins: Float64Array) => bins.reduce((s, kg, i) => s + kg * tubDiametersM[i], 0) / massKg(bins);
const close = (a: number, b: number) => assert.ok(Math.abs(a - b) < 1e-8, `${a} vs ${b}`);

test("landed 400 kg chisels slice blocks into progressively smaller chips", () => {
  const tub = new ChoppingTub("logwood", [cam], counts(31));
  tub.feed(12, .2);
  let previous = mean(tub.snapshot().bins);
  for (const strikes of [32, 36, 45, 60]) {
    const event = tub.observe(counts(strikes)), s = tub.snapshot();
    close(event.impactJ, event.strikes * 400 * G * cam.liftM);
    assert.ok(event.cutJ > 0 && event.cutJ <= event.impactJ);
    assert.ok(mean(s.bins) < previous && s.chipKg > 0);
    previous = mean(s.bins);
    close(s.tubKg, 12);
    assert.equal(tub.observe(counts(strikes)).impactJ, 0);
  }
  assert.throws(() => tub.observe(counts(1)), RangeError);
});

test("a strike's geometry sets its work; grouping snapshots leaves the same size distribution", () => {
  const process = (drop: number, grouped: boolean) => {
    const t = new ChoppingTub("brazilwood", [{ ...cam, liftM: drop }]); t.feed(12);
    if (grouped) t.observe(counts(35));
    else for (let k = 1; k <= 35; k++) t.observe(counts(k));
    return t.snapshot();
  };
  const short = process(.2, true), tall = process(.4, true), split = process(.4, false);
  assert.ok(tall.chipKg > short.chipKg);
  tall.bins.forEach((v, i) => close(v, split.bins[i]));
});

test("native mill strike counters feed the same chip distribution into a working Red Room bed", () => {
  const bed = new GrindBed("brazilwood"), wrong = new GrindBed("logwood");
  const m = new MillSimulation({ wind: createWind({ speed10: 9, fromDeg: 90, turbulence: 0, meanderDeg: 0, gusts: [] }),
    initialRpm: 9, brakeRope: 1, engaged: { n: false, s: true }, beds: { s: bed }, chopping: true });
  const t = new ChoppingTub("brazilwood", chisels, m.snapshot().chisel);
  t.feed(16, .125); m.advance(30);
  const first = t.observe(m.snapshot().chisel);
  assert.ok(first.strikes > 0 && first.cutJ > 0);
  assert.throws(() => t.transferTo(wrong), RangeError);
  const delivery = t.transferTo(bed);
  assert.ok(delivery.chipKg > 0 && delivery.chipKg < 16);
  const bins = bed.distribution();
  delivery.chips.forEach((v, i) => close(v, bins[i]));
  close(t.snapshot().tubKg + bed.snapshot().bedKg, 16);
  assert.equal(t.transferTo(bed).chipKg, 0);
  m.setControls({ chopping: false }); m.advance(90);
  assert.equal(t.observe(m.snapshot().chisel).strikes, 0);
  assert.ok(bed.snapshot().passingKg > 0 && m.snapshot().bedWorkJ.s > 0);
});

test("a radius-profile cam uses its actual release height; rejected samples leave all counters intact", () => {
  const cams = [{ ...cam, id: "a", camRadiusM: .6 }, { ...cam, id: "b" }];
  const tub = new ChoppingTub("logwood", cams);
  tub.feed(1);
  assert.throws(() => tub.observe([{ id: "a", strikes: 1 }, { id: "bad", strikes: 1 }]), RangeError);
  const event = tub.observe([{ id: "a", strikes: 1 }]);
  close(event.impactJ, 400 * G * .6 * Math.sin(2 * Math.PI * cam.liftShare / cam.camsPerRev));
  assert.equal(event.strikes, 1);
});

test("per-landing chip yields reconcile to the tub and include only work done after attachment", () => {
  const cams = [cam, { ...cam, id: "two", liftM: .5 }];
  const start = [...counts(31), { id: "two", strikes: 4 }];
  const end = [...counts(33), { id: "two", strikes: 5 }];
  const tub = new ChoppingTub("logwood", cams, start), bulk = new ChoppingTub("logwood", cams, start);
  for (const t of [tub, bulk]) { t.feed(4, .05); t.feed(1, .003); }
  const before = tub.snapshot(), detailed = tub.observe(end, true), ordinary = bulk.observe(end);
  assert.deepEqual(detailed.cuts.map(c => [c.chiselId, c.strike]), [["one", 32], ["one", 33], ["two", 5]]);
  const after = tub.snapshot(), bulkBins = bulk.snapshot().bins;
  after.bins.forEach((kg, i) => close(kg, bulkBins[i]));
  after.chips.forEach((kg, i) => close(kg - before.chips[i], detailed.cuts.reduce((sum, c) => sum + c.chipsKg[i], 0)));
  close(detailed.cutJ, ordinary.cutJ);
  close(detailed.cutJ, detailed.cuts.reduce((sum, c) => sum + c.cutJ, 0));
  close(detailed.impactJ, detailed.cuts.reduce((sum, c) => sum + c.impactJ, 0));
  for (const c of detailed.cuts) {
    assert.equal(c.wood, "logwood");
    close(c.impactJ, 400 * G * (c.chiselId === "one" ? .3 : .5));
    assert.ok(c.cutJ > 0 && massKg(c.chipsKg) > 0);
  }
  assert.deepEqual(tub.observe(end, true).cuts, []);
  detailed.cuts[0].chipsKg.fill(0);
  assert.deepEqual(tub.snapshot(), after);
});

test("a batch of strikes records just its productive landings and consumes the empty ones", () => {
  const tub = new ChoppingTub("brazilwood", [cam]);
  assert.deepEqual(tub.observe(counts(2), true).cuts, []);
  tub.feed(.001, .05);
  const batch = tub.observe(counts(1002), true);
  assert.equal(batch.strikes, 1000);
  assert.deepEqual(batch.cuts.map(c => c.strike), [3]);
  close(massKg(batch.cuts[0].chipsKg), .001);
  assert.ok(batch.cuts[0].cutJ < .35 * batch.cuts[0].impactJ);
  tub.feed(1);
  assert.deepEqual(tub.observe(counts(1002), true).cuts, []);
  assert.equal(tub.observe(counts(1003), true).cuts[0].strike, 1003);
});

test("a limited shovel transfers its share of every chip grade to the aimed bed ring", () => {
  const tub = new ChoppingTub("logwood"), bed = new GrindBed("logwood");
  tub.feed(2, .003); tub.feed(4, .008); tub.feed(5, .125);
  const initial = tub.snapshot();
  const load = tub.transferTo(bed, 1.5, { sector: 7, ring: 2 });
  close(load.chipKg, 1.5);
  load.chips.forEach((kg, i) => {
    close(kg, initial.chips[i] / 4);
    close(bed.cellDistribution(7, 2)[i], kg / 2);
  });
  close(tub.snapshot().chipKg, 4.5);
  close(tub.snapshot().tubKg + bed.snapshot().bedKg, 11);
});

import assert from "node:assert/strict";
import test from "node:test";
import { GrindBed, diametersM, pairGeometry, passingKg, ringCount, sectorCount } from "./index.ts";
import { contactLayout, sectorRad } from "./geometry.ts";
import { G } from "../kinematics.ts";

function near(a: number, b: number, tolerance = 1e-9) {
  assert.ok(Math.abs(a - b) <= tolerance, `${a} vs ${b} (tolerance ${tolerance})`);
}
const geometry = pairGeometry.s;

test("each runner integrates weight and absolute scrub over its width", () => {
  const layout = contactLayout(geometry);
  for (const strips of layout.contacts) {
    near(strips.reduce((sum, s) => sum + s.fullNm, 0), .32 * geometry.runnerMassKg * G * geometry.widthM / 4);
    assert.ok(strips.every(s => s.covered > 0 && s.covered <= 1.00000001));
  }
  near(layout.sweepWeights.reduce((s, w) => s + w, 0), 1);
  assert.throws(() => contactLayout({ ...geometry, bedRadiusM: .5 }), RangeError);
});

test("a heavy bed absorbs more work but grinds slower per kg, in either direction", () => {
  for (const sign of [-1, 1]) {
    const observations = [2, 25].map(kg => {
      const bed = new GrindBed("chalk", 11); bed.feed(kg);
      const x = bed.step(90, sign * .55, geometry);
      near(x.workJ, x.torqueNm * .55 * 90);
      assert.ok(x.stressEvents > 0 && x.torqueNm > 0);
      const state = bed.snapshot();
      near(state.bedKg, kg);
      return { fraction: state.passingKg / kg, load: x.torqueNm };
    });
    assert.ok(observations[0].fraction > observations[1].fraction);
    assert.ok(observations[1].load > observations[0].load);
  }
});

test("seeded shovels, partial contacts and reverse motion replay across timestep partitions", () => {
  const run = (seed: number, subdivisions: number) => {
    const b = new GrindBed("yellow-ochre", seed);
    let joules = 0, events = 0;
    for (const [dt, rate] of [[3.2, .63], [8, -.7], [6, 0], [13, .5]]) {
      b.feed(1.7);
      for (let i = 0; i < subdivisions; i++) {
        const s = b.step(dt / subdivisions, rate, { ...geometry });
        joules += s.workJ; events += s.stressEvents;
      }
    }
    return { bins: b.distribution(), joules, events };
  };
  const a = run(5, 1), b = run(5, 64);
  assert.deepEqual(run(5, 1), a);
  assert.notDeepEqual(run(6, 1), a);
  near(a.joules, b.joules); assert.equal(a.events, b.events);
  a.bins.forEach((m, i) => near(m, b.bins[i]));
});

test("stationary stones do no work; strijkers recover a shovel from the outside curb", () => {
  const bed = new GrindBed("tile-red");
  const outer = () => Array.from({ length: sectorCount }, (_, a) =>
    bed.cellDistribution(a, ringCount - 1).reduce((s, v) => s + v, 0)).reduce((s, v) => s + v, 0);
  assert.equal(bed.step(1, .5, geometry).workJ, 0);
  bed.feed(6);
  near(outer(), 3.9);
  const start = bed.distribution();
  assert.equal(bed.step(360, 0, geometry).stressEvents, 0);
  assert.deepEqual(bed.distribution(), start);
  bed.step(1, 4 * Math.PI, geometry);
  assert.ok(outer() < 1 && bed.snapshot().passingKg > 0);
});

test("clearing a partially ground charge conserves every size and returns only oversize", () => {
  const b = new GrindBed("chalk"); b.feed(8);
  // Exact sector boundary: all work is already committed at the observation.
  b.step(1, 300 * sectorRad, geometry);
  const before = b.distribution(), mesh = 75e-6, bag = b.clear(mesh), after = b.snapshot(mesh);
  near(bag.productKg, passingKg(before, mesh));
  near(after.bedKg, bag.retainedKg);
  assert.ok(bag.productKg > 0 && bag.retainedKg > 0);
  for (const [i, m] of before.entries()) {
    near(m, bag.product[i] + after.bins[i]);
    assert.equal(diametersM[i] <= mesh ? after.bins[i] : bag.product[i], 0);
  }
  assert.equal(b.clear(mesh).productKg, 0);
  b.feed(2); b.step(10, .73, geometry); b.clear(mesh);
  near(b.snapshot().baggedKg + b.snapshot().bedKg, 10);
  near(b.clear(.03).retainedKg, 0);
  assert.equal(b.step(5, -.6, geometry).torqueNm, 0);
});

test("every sieve cutoff becomes finer through loaded, swept passes", () => {
  const b = new GrindBed("malachite"); b.feed(12);
  let before = b.distribution();
  for (let i = 0; i < 20; i++) {
    b.step(4.3, .7, geometry);
    const after = b.distribution();
    for (const mesh of diametersM) assert.ok(passingKg(after, mesh) >= passingKg(before, mesh) - 1e-11);
    before = after;
  }
});

test("drive torque previews leave the bed untouched and reconcile payment on both sides of a boundary", () => {
  const bed = new GrindBed("chalk", 2), control = new GrindBed("chalk", 2);
  for (const b of [bed, control]) {
    b.feed(10);
    b.step(1, 40 * sectorRad, geometry);
  }
  for (const direction of [1, -1, -1, 1]) {
    near(bed.remainingAngleRad(direction), sectorRad);
    const sign = Math.sign(direction), rate = sign * .41;
    const before = bed.snapshot();
    const pay = bed.resistingTorqueNm(rate, geometry);
    assert.ok(pay > 0);
    assert.equal(bed.resistingTorqueNm(rate, geometry), pay);
    bed.resistingTorqueNm(-rate, geometry);
    assert.deepEqual(bed.snapshot(), before);
    for (const fraction of [.4, .6]) {
      const dt = fraction * sectorRad / Math.abs(rate);
      near(bed.step(dt, rate, geometry).workJ, fraction * sectorRad * pay);
      control.step(dt, rate, geometry);
      if (fraction === .4) {
        near(bed.remainingAngleRad(direction), .6 * sectorRad);
        near(bed.remainingAngleRad(-direction), .4 * sectorRad);
      }
    }
  }
  assert.deepEqual(bed.snapshot(), control.snapshot());
  // Feed placement must also replay after querying the drive.
  bed.feed(1); control.feed(1);
  near(bed.step(6, .6, geometry).workJ, control.step(6, .6, geometry).workJ);
});

test("frequent feeding within a pass preserves its paid work until the runner leaves", () => {
  const run = (trickle: boolean) => {
    const b = new GrindBed("chalk", 3); b.feed(14);
    b.step(1, 60 * sectorRad, geometry);
    for (let i = 0; i < 120; i++) {
      if (trickle) b.feed(1e-18);
      b.step(.1, .63, geometry);
    }
    return b.distribution();
  };
  const whole = run(false), interrupted = run(true);
  whole.forEach((v, i) => near(v, interrupted[i], 1e-11));
});

test("an aimed shovel straddles the angular seam and the hand rake preserves its size distribution", () => {
  const b = new GrindBed("chalk"), aim = { sector: 0, ring: 9 };
  b.feed(4, .02, aim);
  const coarse = diametersM.length - 1;
  near(b.cellDistribution(0, 9)[coarse], 2);
  near(b.cellDistribution(23, 9)[coarse], 1);
  near(b.cellDistribution(1, 9)[coarse], 1);
  assert.throws(() => b.feed(1, .02, { sector: 24, ring: 0 }), RangeError);
  const before = b.snapshot(), position = b.runnerPosition(1);
  near(b.handSweep(0, geometry, -1), .9);
  near(b.cellDistribution(0, 9)[coarse], 1.1);
  const weights = contactLayout(geometry).sweepWeights;
  weights.forEach((w, ring) => near(b.cellDistribution(23, ring)[coarse], (ring === 9 ? 1 : 0) + .9 * w));
  near(b.snapshot().bedKg, before.bedKg);
  assert.deepEqual(position, b.runnerPosition(1));
  assert.throws(() => b.handSweep(24, geometry), RangeError);
});

test("a hand rake elsewhere on the bed leaves the runner's current exposure intact", () => {
  const rake = new GrindBed("chalk"), control = new GrindBed("chalk");
  for (const bed of [rake, control]) {
    bed.feed(2, .018, { sector: 0, ring: 3 });
    bed.feed(1, .018, { sector: 6, ring: 8 });
    assert.ok(bed.step(1, sectorRad / 2, geometry).workJ > 0);
  }
  assert.equal(rake.handSweep(9, geometry), 0);
  assert.ok(rake.handSweep(6, geometry) > 0);
  assert.deepEqual(rake.cellDistribution(0, 3), control.cellDistribution(0, 3));
  const a = rake.step(1, sectorRad / 2, geometry), b = control.step(1, sectorRad / 2, geometry);
  near(a.workJ, b.workJ);
  assert.equal(a.stressEvents, b.stressEvents);
  assert.deepEqual(rake.cellDistribution(0, 3), control.cellDistribution(0, 3));
});

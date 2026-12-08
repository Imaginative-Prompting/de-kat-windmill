import assert from "node:assert/strict";
import test from "node:test";
import { WorkerMill } from "./session.ts";
import { loadWeather } from "../sim/weather.ts";
import { chalkPair } from "../sim/drive.ts";
import { headingToYaw } from "../sim/kinematics.ts";
/** The open chalk pair and the Red Room's, from the dimension sheet (pairs.room): the tests follow the layout. */
const C = chalkPair, R = chalkPair === "n" ? "s" : "n";

const weather = await loadWeather({ mode: "manual", manual: { speed10: 9, fromDeg: 90, gusts: [], turbulence: 0, meanderDeg: 0 } });
const timing = { simulatedS: 0, computeMs: 0, droppedWallS: 0 };

test("the worker owns both charged beds, counts real strikes once, and can shovel the tub onto its wood bed", () => {
  const s = new WorkerMill({ mode: "miller", materials: R === "s" ? { s: "logwood" } : { n: "logwood" },
    mill: { initialRpm: 7, brakeRope: 1, chopping: true, engaged: { n: true, s: true } } }, weather);
  const opening = s.beds[C].bedKg;
  assert.ok(Math.abs(opening - 12) < 1e-6);
  assert.equal(s.beds[R].bedKg, 0); // A custom logwood batch has no ochre inventory.
  s.control({ type: "feed", target: C, kg: 8 });
  s.control({ type: "feed", target: "tub", kg: .1 });
  s.advance(240 * 30);
  const f = s.frame(1, true, timing);
  assert.ok(f.events.some(e => e.type === "sail-pass"));
  assert.equal(f.events.reduce((n, e) => n + (e.type === "chisel-strike" ? e.count : 0), 0),
    f.mill.chisel.reduce((n, c) => n + c.strikes, 0));
  assert.ok(f.tub.cutJ > 0 && f.tub.chipKg > 0);
  assert.ok(f.mill.bedWorkJ[C] > 0);
  assert.equal(f.shaftAngles.windshaft, f.mill.angles.windshaft);
  const chips = s.control({ type: "transfer-chips", pair: R }).transfer!.chipKg;
  const product = s.control({ type: "clear", pair: C, meshM: .03 }).product!.productKg;
  const end = s.frame(2, true, timing);
  assert.ok(Math.abs(product - opening - 8) < 1e-8 && Math.abs(chips - end.beds[R].bedKg) < 1e-9);
  assert.equal(end.events.length, 0);
});

test("Tour and Miller share one shaft clock and preserve the charge through mode changes", () => {
  const s = new WorkerMill({}, weather);
  assert.equal(s.control({ type: "lift-rope" }).accepted, false);
  s.control({ type: "feed", target: C, kg: 3 });
  s.advance(240);
  const a = s.frame(1, false, timing);
  s.control({ type: "mode", mode: "miller" });
  assert.deepEqual(s.frame(2, false, timing).mill, a.mill);
  assert.ok(s.control({ type: "lift-rope" }).accepted);
  s.advance(240);
  s.control({ type: "mode", mode: "tour" });
  const b = s.frame(3, false, timing);
  assert.equal(b.mode, "tour"); assert.ok(b.tour);
  assert.equal(b.mill.timeS, 2);
  assert.ok(Math.abs(b.beds[C].bedKg - 15) < 1e-6);
});

test("fresh morning Tour lifts chalk at both of the chalk pair's contacts and leaves the Red Room out of work", async () => {
  const morning = await loadWeather({ mode: "replay-2026-11-30", replayOffsetS: 47 * 60 + 35 });
  const s = new WorkerMill({ scene: true }, morning);
  s.advance(240);
  const frame = s.frame(1, false, timing);
  assert.deepEqual(frame.machinery.engaged, { n: C === "n", s: C === "s" });
  assert.ok(frame.scene!.dust[C].every(d => d.kgPerSecond > 0 && d.colour !== null));
  assert.ok(frame.scene!.dust[R].every(d => d.kgPerSecond === 0 && d.colour === null));
  for (const bed of Object.values(frame.beds)) {
    assert.ok(Math.abs(bed.bedKg - 12) < 1e-6 && bed.passingKg > 0);
    assert.ok(Math.abs(bed.fedKg - bed.bedKg) < 1e-8 && bed.baggedKg === 0);
  }
  const light = await loadWeather({ mode: "manual", manual: { speed10: 2, fromDeg: 191 } });
  s.setWeather(light);
  const loose = s.frame(2, false, timing);
  assert.deepEqual(loose.machinery.engaged, { n: false, s: false });
  assert.ok(loose.scene!.dust[C].every(d => d.kgPerSecond === 0));
  const cold = new WorkerMill({ mode: "miller" }, morning);
  const start = cold.frame(1, false, timing);
  assert.equal(start.mill.rpm, 0);
  assert.equal(start.mill.brake.lift, 0);
  assert.deepEqual(start.machinery.engaged, { n: false, s: false });
  assert.deepEqual(start.beds[R], frame.beds[R]);
});

test("the brake and clutch cut new dust immediately on a still-moving worked bed", () => {
  const s = new WorkerMill({ scene: true, mode: "miller",
    mill: { initialRpm: 6, brakeRope: 1, engaged: { n: true, s: true } } }, weather);
  for (const lift of [0, .5, 1]) {
    s.control({ type: "controls", controls: { brakeRope: lift } });
    const f = s.frame(1, false, timing);
    for (const p of ["n", "s"] as const) {
      assert.ok(f.mill.shafts[`spindle-${p}`].omega > 0);
      assert.ok(f.scene!.dust[p].every(d => lift === 1 ? d.kgPerSecond > 0 && d.colour !== null :
        d.kgPerSecond === 0 && d.colour === null));
    }
  }
  s.control({ type: "controls", controls: { engaged: { n: false, s: false } } });
  const out = s.frame(2, false, timing);
  assert.ok(Object.values(out.scene!.dust).flat().every(d => d.kgPerSecond === 0 && d.colour === null));
});

test("the visitor's shovel lands on the stones in gear, is refused in the miller's terms, and sieves into its bag", () => {
  const s = new WorkerMill({ mode: "miller", mill: { initialRpm: 6, brakeRope: 1, engaged: { n: C === "n", s: C === "s" } } }, weather);
  const before = s.beds[C].bedKg;
  const r = s.control({ type: "shovel", material: "chalk", station: C });
  assert.ok(r.accepted && r.kg! > 1 && Math.abs(s.beds[C].bedKg - before - r.kg!) < 1e-9);
  assert.equal(s.frame(1, true, timing).bags.chalk!.fedKg, r.kg);
  assert.equal(s.control({ type: "shovel", material: "chalk", station: R }).reason, "wrong-station");
  assert.equal(s.control({ type: "shovel", material: "red-ochre", station: R }).reason, "pair-not-engaged");
  assert.equal(s.control({ type: "shovel", material: "logwood", station: "tub" }).reason, "chopper-not-engaged");
  assert.equal(s.control({ type: "move-chips" }).reason, "no-chips-ready");
  s.advance(240 * 60);
  const passing = s.frame(2, true, timing).beds[C].passingKg;
  const swept = s.control({ type: "sweep", pair: C });
  assert.ok(swept.accepted && swept.kg! >= 0);
  const c = s.control({ type: "collect", pair: C }).collected!;
  assert.equal(c.material, "chalk");
  assert.ok(c.product.kg > 0 && Math.abs(c.product.kg - passing) / passing < .05, `${c.product.kg} vs ${passing}`);
  assert.ok(c.product.d50M! < 75e-6 && c.product.colour);
  const bag = s.frame(3, true, timing).bags.chalk!;
  assert.ok(Math.abs(bag.kg - c.bag.kg) < 1e-12 && bag.fedKg === r.kg);
});

test("in Tour the visitor feeds what the virtual miller has in gear, and nothing else", () => {
  const s = new WorkerMill({ mode: "tour" }, weather);
  s.advance(240 * 20);
  const f = s.frame(1, true, timing);
  for (const [pair, material] of [[C, "chalk"], [R, "red-ochre"]] as const) {
    const r = s.control({ type: "shovel", material, station: pair });
    if (f.machinery.engaged[pair]) assert.ok(r.accepted, `${pair} in gear`);
    else assert.equal(r.reason, "pair-not-engaged");
  }
  assert.equal(f.machinery.engaged[R], false); // the Tour leaves the Red Room out of work
});

test("an aimed shovelful lands where the visitor looks", () => {
  const s = new WorkerMill({ mode: "miller", mill: { initialRpm: 0, brakeRope: 0, engaged: { n: C === "n", s: C === "s" } } }, weather);
  const angleRad = 5.3 * (2 * Math.PI / 24), radiusM = 1.1; // sector 5, an outer ring
  const before = s.beds[C].cellDistribution(5, 8).reduce((a, b) => a + b, 0) + s.beds[C].cellDistribution(5, 9).reduce((a, b) => a + b, 0);
  const r = s.control({ type: "shovel", material: "chalk", station: C, aim: { angleRad, radiusM } });
  assert.ok(r.accepted);
  const after = s.beds[C].cellDistribution(5, 8).reduce((a, b) => a + b, 0) + s.beds[C].cellDistribution(5, 9).reduce((a, b) => a + b, 0);
  assert.ok(after - before > r.kg! * 0.45, `${after - before} of ${r.kg} in the aimed sector`);
});

// The wind of an ordinary working day at the mill, a little off the heading the opening view shows (191°).
const breeze = await loadWeather({ mode: "manual", manual: { speed10: 5, fromDeg: 215, gusts: [], turbulence: 0, meanderDeg: 0 } });
const shownNow = () => ({ type: "takeover" as const, angle: 2.4, rpm: 6, headingDeg: 191, atMs: Date.now() });

test("the opening view's mill goes on as the live one: same sails, same speed, still turning twenty seconds later", () => {
  const s = new WorkerMill({}, breeze);
  s.advance(240 * 3);
  const rest = s.frame(1, false, timing);
  assert.ok(rest.mill.rpm < 3, `the live mill starts from rest (${rest.mill.rpm.toFixed(2)} rpm)`);
  s.control(shownNow());
  const taken = s.frame(2, false, timing);
  assert.ok(Math.abs(taken.mill.angles.windshaft - 2.4) < 0.05, "the sails stand where the opening showed them");
  assert.ok(Math.abs(taken.mill.rpm - 6) < 1e-9);
  assert.ok(Math.abs(taken.mill.angles.cap - headingToYaw(191)) < 1e-9, "and the cap where it was shown");
  assert.equal(taken.events.filter((e) => e.type === "sail-pass" && e.timeS > rest.mill.timeS).length, 0, "no sail passed in the jump");
  let slowest = Infinity, previous = taken.mill.rpm, sharpest = 0;
  for (let second = 0; second < 20; second++) {
    s.advance(240);
    const { rpm } = s.frame(3 + second, false, timing).mill;
    slowest = Math.min(slowest, rpm);
    sharpest = Math.max(sharpest, Math.abs(rpm - previous));
    previous = rpm;
  }
  assert.ok(slowest > 3, `it keeps working (slowest ${slowest.toFixed(2)} rpm)`);
  assert.ok(sharpest < 1, `its speed changes gently (${sharpest.toFixed(2)} rpm in a second)`);
});

test("a message that took a quarter second finds the sails a quarter second on", () => {
  const s = new WorkerMill({}, breeze);
  s.control({ ...shownNow(), atMs: Date.now() - 250 });
  const angle = s.frame(1, false, timing).mill.angles.windshaft;
  assert.ok(Math.abs(angle - (2.4 + 6 * Math.PI / 30 * 0.25)) < 0.05, String(angle));
});

test("with the wind far off the shown heading the cap stands in the wind, and the sails still run on", () => {
  const s = new WorkerMill({}, weather); // from 90°, 101° off what the opening shows
  const before = s.frame(1, false, timing).mill.angles.cap;
  s.control(shownNow());
  const taken = s.frame(2, false, timing);
  assert.ok(Math.abs(taken.mill.angles.cap - before) < 1e-9);
  assert.ok(Math.abs(taken.mill.rpm - 6) < 1e-9);
  s.advance(240);
  assert.ok(s.frame(3, false, timing).mill.rpm > 3);
});

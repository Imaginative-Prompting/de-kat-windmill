import assert from "node:assert/strict";
import test from "node:test";
import { MillSimulation, tickHz } from "./sim.ts";
import model from "../../../blender/dimensions.json" with { type: "json" };
import fit from "./data/chalk-fit.json" with { type: "json" };
import { chalkPair } from "./drive.ts";
import { isDeepStrictEqual } from "node:util";
import { createWind } from "./wind.ts";

const steady = (speed10: number) => createWind({ speed10, fromDeg: 90, turbulence: 0, gusts: [], meanderDeg: 0 });
test("fixed ticks replay identically across frame cadences and an arbitrary fractional remainder", () => {
  function run(frames: number[]) {
    const m = new MillSimulation({ wind: createWind({ speed10: 7, fromDeg: 90, seed: 42 }), brakeRope: 1 });
    for (const frame of frames) m.advance(frame);
    return m.snapshot();
  }
  const a = run([10]), b = run(Array(600).fill(1/60)), c = run([0.001, 2.005, 0, 7.994]);
  assert.deepEqual(a, b); assert.deepEqual(a, c);
  assert.ok(a.rpm > 0 && a.hubWind.speed > 0);
  assert.equal(a.sailPassesPerMinute, 4 * a.rpm);
});

test("a full-cloth mill starts loose at Bft 4 and drives both pairs and chisels at Bft 5", () => {
  const m = new MillSimulation({ wind: steady(6), brakeRope: 1 });
  m.advance(25);
  assert.ok(m.snapshot().rpm > 5);
  m.setControls({ wind: steady(9), engaged: { n: true, s: true }, chopping: true, grindingNm: { n: 2500, s: 2500 } });
  m.advance(60);
  const s = m.snapshot();
  assert.ok(s.rpm > 5);
  for (const [id, shaft] of Object.entries(s.shafts)) {
    assert.ok(shaft.powerW > 0, id);
    assert.equal(shaft.powerW, shaft.omega * shaft.torqueNm);
  }
  assert.ok(s.chisel.every(c => c.strikes > 0));
  const w = s.work;
  const residual = w.windJ + w.windingJ - w.brakeJ - w.bearingsJ - w.rollingJ - w.choppingJ - w.meshJ - w.grindingJ -
    w.clutchJ - (s.kineticJ - s.initialKineticJ);
  assert.ok(Math.abs(residual) < 1e-5, String(residual));
});

test("brake-on stop from 6 rpm in working wind stays stopped and makes heat", () => {
  const m = new MillSimulation({ wind: steady(7), initialRpm: 6, brakeRope: 0 });
  let seconds = 0;
  while (m.snapshot().rpm > 0 && seconds < 40) { m.advance(1/tickHz); seconds += 1/tickHz; }
  assert.ok(seconds > 1 && seconds < 30, String(seconds));
  const atRest = m.snapshot();
  m.advance(5);
  assert.equal(m.snapshot().angles.windshaft, atRest.angles.windshaft);
  assert.ok(atRest.brakeHeatJ > 10000);
});

test("cap headings wrap, back wind drives reverse, the wind source can change live", () => {
  const m = new MillSimulation({ wind: steady(7), headingDeg: 270, brakeRope: 1 });
  m.advance(5);
  const back = m.snapshot();
  assert.ok(back.windFromBehind && back.rpm < 0 && back.thrustN < 0);
  m.setControls({ headingDeg: -89, brakeRope: 0, wind: steady(3) });
  m.advance(4);
  assert.ok(Math.abs(m.snapshot().angles.cap - back.angles.cap + Math.PI/180) < 1e-10);
  assert.equal(m.snapshot().rpm, 0);
  const old = m.snapshot(); old.shafts.windshaft.powerW = Infinity;
  assert.ok(Number.isFinite(m.snapshot().shafts.windshaft.powerW));
  assert.throws(() => m.advance(Infinity), RangeError);
});

test("model cam extras set individual lift and phase and the rope raises the lever", () => {
  const m = new MillSimulation({ wind: steady(7), brakeRope: 1, chopping: true, camSpecs: [
    { id: "chisel-1", phase: -Math.PI/4, liftM: .32, liftShare: .5, camsPerRev: 2 },
  ] });
  const a = m.snapshot();
  assert.equal(a.chisel.length, 1);
  assert.equal(a.chisel[0].id, "chisel-1");
  assert.ok(Math.abs(a.chisel[0].height - .16) < 1e-10);
  assert.ok(a.angles["brake-lever"] > .04);
  m.setControls({ brakeRope: 0, chopping: false }); m.advance(1/tickHz);
  assert.equal(m.snapshot().chisel[0].height, .32);
  assert.equal(m.snapshot().angles["brake-lever"], 0);
});

test("loose static breakaway is above its running friction without consuming energy at rest", () => {
  const m = new MillSimulation({ wind: steady(3), brakeRope: 1 });
  m.advance(30);
  assert.equal(m.snapshot().rpm, 0); assert.equal(m.snapshot().work.bearingsJ, 0);
  m.setControls({ wind: steady(3.1) }); m.advance(20);
  assert.ok(m.snapshot().rpm > .2);
  m.setControls({ wind: steady(3) }); m.advance(20);
  assert.ok(m.snapshot().rpm > .2);
});

// Release 13: the fit carries the session's worked charge (tools/fit-chalk.ts); on an empty bed the drag was counted twice.
test("the open pair with the session's worked charge runs at the filmed speed in the filmed moment's wind", async () => {
  const changed = (Object.keys(fit.dimensions) as (keyof typeof fit.dimensions)[])
    .filter(key => !isDeepStrictEqual(model.dims[key]?.value, fit.dimensions[key]));
  assert.deepEqual(changed, [], "geometry changed, re-fit empty chalk bed: " + changed.join(", "));
  const { morningWeather, filmedOffsetS, filmedHeadingDeg } = await import("./weather.ts");
  const { sessionBed } = await import("./grind/worked-bed.ts");
  const ref = morningWeather().referenceAt(filmedOffsetS);
  const beds = { n: sessionBed("n", chalkPair === "n" ? "chalk" : "red-ochre", 1), s: sessionBed("s", chalkPair === "s" ? "chalk" : "red-ochre", 2) };
  const m = new MillSimulation({ wind: createWind({ speed10: ref.speed10, fromDeg: ref.fromDeg, turbulence: 0, meanderDeg: 0, gusts: [], shadow: true }),
    headingDeg: filmedHeadingDeg, brakeRope: 1, initialRpm: 8, beds, engaged: { n: chalkPair === "n", s: chalkPair === "s" } });
  m.advance(600);
  for (let i = 0; i <= 20; i++) {
    const s = m.snapshot();
    assert.ok(s.rpm >= 5 && s.rpm <= 6.5, String(s.rpm));
    assert.ok(s.work.grindingJ > 0 && s.work.rollingJ > 0);
    m.advance(.25);
  }
  for (const speed of [6, 9, 12]) {
    const all = speed >= 9;
    const working = new MillSimulation({ wind: steady(speed), brakeRope: 1 });
    working.advance(20);
    working.setControls({ engaged: { n: all || chalkPair === "n", s: all || chalkPair === "s" }, chopping: all, grindingNm: { n: 1000, s: 1000 } });
    working.advance(120);
    const s = working.snapshot();
    assert.ok(s.rpm > 5 && s.work.grindingJ > 0);
    if (all) assert.ok(s.chisel.every(c => c.strikes > 0));
  }
});

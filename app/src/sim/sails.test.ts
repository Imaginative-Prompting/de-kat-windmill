import assert from "node:assert/strict";
import test from "node:test";
import { airDensity, clothFraction, createSails, fullCloth, induction, platePolar, radiusM, sweptAreaM2 } from "./sails.ts";
import type { Cloth, SailCloth } from "./sails.ts";

const wind = (speed: number) => ({ sample: () => ({ east: -speed, north: 0, speed, fromDeg: 90 }) });
const pose = { angle: 0.2, omega: 1.5, capYaw: 0 };
const sails = createSails();

test("azimuth-averaged Cp peak and power in a uniform horizontal 7 m/s inflow", () => {
  let best = { cp: 0, lambda: 0, power: 0 };
  for (let k = 0; k <= 50; k++) {
    const lambda = k / 10, omega = lambda * 7 / radiusM;
    let power = 0;
    for (let i = 0; i < 8; i++) power += sails.evaluate(wind(7), 0, { ...pose, angle: i * Math.PI/16, omega }, fullCloth).torqueNm * omega / 8;
    const cp = power / (0.5 * airDensity * sweptAreaM2 * 7 ** 3);
    if (cp > best.cp) best = { cp, lambda, power };
  }
  assert.ok(best.cp >= 0.15 && best.cp <= 0.2 && best.lambda >= 2 && best.lambda <= 2.5, JSON.stringify(best));
  assert.ok(best.power > 14000 && best.power < 16000);
  const coarse = sails.evaluate(wind(7), 0, pose, fullCloth);
  const fine = createSails(60).evaluate(wind(7), 0, pose, fullCloth);
  assert.ok(Math.abs(coarse.torqueNm / fine.torqueNm - 1) < 0.02);
});

test("the polar is continuous at stall and Buhl joins the momentum curve at a=0.4", () => {
  const stall = Math.PI / 10;
  for (const a of [-Math.PI/2, -stall, stall, Math.PI/2]) {
    const l = platePolar(a - 1e-7), r = platePolar(a + 1e-7);
    assert.ok(Math.abs(l.cl - r.cl) < .00001 && Math.abs(l.cd - r.cd) < .00001);
  }
  for (const f of [0.1, 0.4, 1]) {
    assert.ok(Math.abs(induction(0.96*f, f) - 0.4) < 1e-8);
    assert.ok(Math.abs(induction(0.96*f + 1e-8, f) - 0.4) < 1e-6);
    assert.ok(induction(1.15*f, f) > 0.4);
  }
});

test("torque falls with reefing, including one reefed sail, and reverses under back wind", () => {
  const working = { ...pose, omega: 0.6 };
  let previous = Infinity;
  for (const cloth of Object.keys(clothFraction) as Cloth[]) {
    const all: SailCloth = [cloth, cloth, cloth, cloth];
    const { torqueNm } = sails.evaluate(wind(7), 0, working, all);
    assert.ok(torqueNm < previous); previous = torqueNm;
  }
  const head = sails.evaluate(wind(7), 0, working, fullCloth);
  const oneBare = sails.evaluate(wind(7), 0, working, ["vol", "bare", "vol", "vol"]);
  assert.equal(oneBare.sailTorqueNm[2], head.sailTorqueNm[2]); assert.ok(oneBare.sailTorqueNm[1] < head.sailTorqueNm[1]);
  const yaw = sails.evaluate(wind(7), 0, { ...working, capYaw: Math.PI/6 }, fullCloth);
  assert.ok(yaw.torqueNm > 0 && yaw.torqueNm < head.torqueNm);
  const back = sails.evaluate(wind(7), 0, { ...working, capYaw: Math.PI }, fullCloth);
  assert.ok(back.torqueNm < 0 && back.thrustN < 0);
  assert.equal(sails.evaluate(wind(0), 0, { ...pose, omega: 0 }, fullCloth).torqueNm, 0);
});

test("wake responds to a gust over time and converges to its new equilibrium", () => {
  const before = sails.evaluate(wind(5), 0, pose, fullCloth);
  const steady = sails.evaluate(wind(9), 0, pose, fullCloth);
  let step = sails.evaluate(wind(9), 0, pose, fullCloth, before.wake, 1/30);
  assert.ok(Math.abs(step.torqueNm - steady.torqueNm) > 50);
  for (let i = 0; i < 600; i++) step = sails.evaluate(wind(9), i/30, pose, fullCloth, step.wake, 1/30);
  assert.ok(Math.abs(step.torqueNm / steady.torqueNm - 1) < 0.002);
});

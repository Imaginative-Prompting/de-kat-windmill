import assert from "node:assert/strict";
import test from "node:test";
import { Object3D, Quaternion, Vector3 } from "three";
import { follower } from "../src/opening/follow.mjs";

const Y = new Vector3(0, 1, 0), RATE = 6 * Math.PI / 30, DT = 1 / 60; // 6 rpm, 60 frames a second
const shaftAt = (angle) => { const o = new Object3D(); o.quaternion.setFromAxisAngle(Y, angle); return o; };
const angleOf = (o) => 2 * Math.atan2(o.quaternion.w < 0 ? -o.quaternion.y : o.quaternion.y, Math.abs(o.quaternion.w));
const unwrap = (a) => Math.atan2(Math.sin(a), Math.cos(a));

/** Run the follower while the app's shaft goes where `app(t)` says; return what each drawn frame turned (rad). */
function run(shownAt, app, seconds, dtAt = () => DT) {
  const part = shaftAt(shownAt), src = shaftAt(app(0));
  const step = follower([{ id: "windshaft", part, src }], RATE);
  const turned = [], apart = [];
  let t = 0, was = angleOf(part);
  while (t < seconds) {
    const dt = dtAt(t);
    t += dt;
    src.quaternion.setFromAxisAngle(Y, app(t));
    step(dt);
    turned.push(unwrap(angleOf(part) - was));
    was = angleOf(part);
    apart.push(unwrap(app(t) - angleOf(part)));
  }
  return { turned, apart };
}

test("a difference at the start comes out without the sails turning back, and they end where the app's are", () => {
  for (const off of [0.35, -0.35]) {
    const { turned, apart } = run(1 + off, (t) => 1 + RATE * t, 4);
    assert.ok(Math.min(...turned) >= 0, `never backwards (${Math.min(...turned)})`);
    assert.ok(Math.max(...turned) < 1.5 * RATE * DT, `never hurried by more than half (${Math.max(...turned) / (RATE * DT)})`);
    assert.ok(Math.abs(apart.at(-1)) < 1e-6);
  }
});

test("the app's mill jumping after a frozen picture is made up for, not shown", () => {
  // 0.8 s without a frame at t = 1 s, and the app's pose only arrives two frames after the picture moves again.
  let drawn = 0;
  const app = (t) => RATE * (t >= 1 && t < 1.83 ? 1 : t);
  const { turned, apart } = run(0, app, 6, (t) => (t >= 1 && drawn++ === 0 ? 0.8 : DT));
  assert.ok(Math.max(...turned) < 2.5 * RATE * 0.1, `no frame shows the jump (${(Math.max(...turned) * 180) / Math.PI}°)`);
  assert.ok(Math.min(...turned) >= 0);
  assert.ok(Math.abs(apart.at(-1)) < 1e-6, "and they have caught up");
});

test("a cap standing far from where it was shown swings there gently, through a freeze too, and says when it has", () => {
  const cap = shaftAt(0), capSrc = shaftAt(1.94), shaft = shaftAt(0), shaftSrc = shaftAt(0); // 111 degrees round
  const step = follower([{ id: "cap", part: cap, src: capSrc }, { id: "windshaft", part: shaft, src: shaftSrc }], RATE);
  let t = 0, was = 0, fastest = 0, done = false;
  while (!done && t < 10) {
    const dt = Math.abs(t - 1) < DT / 2 ? 0.8 : DT;
    t += dt;
    shaftSrc.quaternion.setFromAxisAngle(Y, RATE * t);
    done = step(dt);
    const turned = unwrap(angleOf(cap) - was);
    assert.ok(turned >= -1e-9, "one way only");
    fastest = Math.max(fastest, turned / DT);
    was = angleOf(cap);
  }
  assert.ok(done && t > 5 && t < 7.5, `it takes some seconds (${t.toFixed(1)} s)`);
  assert.ok(fastest < 1.05, `never faster than 60 degrees a second, even on the frame after a freeze (${fastest.toFixed(2)} rad/s)`);
  assert.ok(Math.abs(unwrap(angleOf(cap) - 1.94)) < 1e-6);
});

test("a late message that would step the sails back holds them instead", () => {
  const app = (t) => RATE * t - (t > 1 && t < 1.05 ? 0.05 : 0);
  const { turned, apart } = run(0, app, 4);
  assert.ok(Math.min(...turned) >= -1e-9, `never backwards (${Math.min(...turned)})`);
  assert.ok(Math.abs(apart.at(-1)) < 1e-6);
});

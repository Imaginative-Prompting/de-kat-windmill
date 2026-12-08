import { test } from "node:test";
import assert from "node:assert/strict";
import { resumeMillAudioOnGesture } from "./index.ts";

test("resumes synchronously inside the first touch, can recover on a later gesture, and detaches", () => {
  const target = new EventTarget();
  let calls = 0;
  const context = { state: "suspended", resume() { calls++; this.state = "running"; return Promise.resolve(); } };
  const detach = resumeMillAudioOnGesture(context as unknown as AudioContext, target);
  assert.equal(calls, 0);
  target.dispatchEvent(new Event("touchend")); assert.equal(calls, 1);
  target.dispatchEvent(new Event("click")); assert.equal(calls, 1);
  context.state = "interrupted";
  target.dispatchEvent(new Event("keydown")); assert.equal(calls, 2);
  detach(); context.state = "suspended";
  target.dispatchEvent(new Event("click")); assert.equal(calls, 2);
});

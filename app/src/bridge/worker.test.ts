import assert from "node:assert/strict";
import test from "node:test";
import { Worker } from "node:worker_threads";
import type { Command, CommandResult, Frame, Reply, Request } from "./protocol.ts";
import { chalkPair } from "../sim/drive.ts";
/** The open chalk pair and the Red Room's, from the dimension sheet (pairs.room): the tests follow the layout. */
const C = chalkPair;

function worker() {
  const w = new Worker(new URL("./node-worker.ts", import.meta.url));
  const pending = new Map<number, { resolve: (value: CommandResult) => void; reject: (error: Error) => void }>();
  const frames: Frame[] = [];
  let serial = 0;
  w.on("message", (r: Reply) => {
    if (r.type === "frame") { frames.push(r.frame); return; }
    const call = pending.get(r.id)!; pending.delete(r.id);
    if (r.type === "error") call.reject(Error(r.message)); else call.resolve(r.result);
  });
  w.on("error", err => { for (const call of pending.values()) call.reject(err); });
  function request(command: Command) {
    const id = ++serial;
    return new Promise<CommandResult>((resolve, reject) => {
      pending.set(id, { resolve, reject });
      w.postMessage({ id, command } satisfies Request);
    });
  }
  return { w, request, frames, last: () => frames.at(-1)! };
}

test("real worker applies ordered controls, changes weather/mode, preserves cargo and reports signed passes", async t => {
  const { w, request, frames, last } = worker(); t.after(() => w.terminate());
  await request({ type: "init", options: { paused: true, mode: "miller", mill: { headingDeg: 270, brakeRope: 1 },
    weather: { mode: "manual", manual: { speed10: 8, fromDeg: 90, turbulence: 0, gusts: [], meanderDeg: 0 } } } });
  const opening = last().beds[C].bedKg;
  assert.ok(Math.abs(opening - 12) < 1e-6 && last().beds[C].passingKg > 0);
  await Promise.all([request({ type: "feed", target: C, kg: 4 }), request({ type: "feed", target: C, kg: 3 })]);
  await request({ type: "step", ticks: 240 * 20 });
  const end = last();
  assert.equal(end.mill.timeS, 20); assert.ok(Math.abs(end.beds[C].bedKg - opening - 7) < 1e-8);
  assert.ok(end.events.length && end.events.every(e => e.type === "sail-pass" && e.direction === -1));
  assert.deepEqual(end.events.slice(0, 4).map(e => e.type === "sail-pass" && e.sail), [4, 1, 2, 3]);
  assert.ok(end.timing.computeMs > 0 && end.timing.simulatedS === 20);
  await request({ type: "weather", weather: { mode: "replay-2026-11-30" } });
  assert.equal(last().weather.reference.speed10, 3.5);
  await request({ type: "mode", mode: "tour" });
  assert.ok(last().tour);
  assert.equal((await request({ type: "wind-cap", direction: 1, effort: 1 })).accepted, false);
  await request({ type: "mode", mode: "miller" });
  assert.equal(last().mill.timeS, 20);
  const bag = (await request({ type: "clear", pair: C, meshM: .03 })).product!;
  assert.ok(Math.abs(bag.productKg - opening - 7) < 1e-8);
  assert.equal(last().beds[C].baggedKg, bag.productKg);
  await assert.rejects(request({ type: "step", ticks: -1 }), /whole ticks/);
  assert.ok(frames.every((f, i) => f.sequence === i + 1));
});

test("real worker publishes its own display clock, pause freezes time and resume discards the pause", async t => {
  const { w, frames, request, last } = worker(); t.after(() => w.terminate());
  await request({ type: "init", options: { displayHz: 30, weather: { mode: "manual" } } });
  while (frames.length < 4) await new Promise(resolve => w.once("message", resolve));
  await request({ type: "pause" });
  const stopped = last().mill.timeS, seq = last().sequence;
  await new Promise(resolve => setTimeout(resolve, 150));
  assert.equal(last().sequence, seq);
  await request({ type: "resume" });
  assert.equal(last().mill.timeS, stopped);
  assert.ok(!last().paused);
  await assert.rejects(request({ type: "step", ticks: 1 }), /paused clock/);
  await new Promise(resolve => w.once("message", resolve));
  await request({ type: "pause" });
  assert.ok(last().mill.timeS > stopped);
});

test("time runs faster only when asked, and the frames say how fast", async t => {
  const { w, frames, request, last } = worker(); t.after(() => w.terminate());
  await request({ type: "init", options: { displayHz: 30, weather: { mode: "manual" } } });
  while (frames.length < 3) await new Promise(resolve => w.once("message", resolve));
  assert.equal(last().speed, 1);
  await assert.rejects(request({ type: "speed", factor: 7 as never }), /speed must be one of 1, 10, 30/);
  const rate = async () => {
    const a = last(), wall = performance.now();
    await new Promise(resolve => setTimeout(resolve, 600));
    return (last().mill.timeS - a.mill.timeS) / ((performance.now() - wall) / 1000);
  };
  const one = await rate();
  await request({ type: "speed", factor: 10 });
  assert.equal(last().speed, 10);
  const ten = await rate();
  assert.ok(one > .6 && one < 1.4, `x1 ran ${one}`);
  assert.ok(ten > 6 && ten < 14, `x10 ran ${ten}`);
});

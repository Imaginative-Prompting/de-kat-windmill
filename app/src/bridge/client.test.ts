import assert from "node:assert/strict";
import test from "node:test";
import { Worker } from "node:worker_threads";
import { MillClient } from "./client.ts";
import type { Command, Frame, Reply, Request } from "./protocol.ts";
import { chalkPair } from "../sim/drive.ts";
/** The open chalk pair and the Red Room's, from the dimension sheet (pairs.room): the tests follow the layout. */
const C = chalkPair, R = chalkPair === "n" ? "s" : "n";

class ThreadPort extends EventTarget {
  private readonly worker = new Worker(new URL("./node-worker.ts", import.meta.url));
  terminated = false;
  constructor() {
    super();
    this.worker.on("message", (data: Reply) => this.dispatchEvent(new MessageEvent("message", { data })));
    this.worker.on("error", error => this.dispatchEvent(Object.assign(new Event("error"), { message: error.message })));
  }
  postMessage(request: Request) { this.worker.postMessage(request); }
  terminate() { this.terminated = true; void this.worker.terminate(); }
}

test("main-thread client queues commands through startup and delivers worker events once", async t => {
  const client = new MillClient({ mode: "miller", paused: true, mill: { initialRpm: 8, brakeRope: 1 },
    weather: { mode: "manual" } }, new ThreadPort());
  t.after(() => client.close());
  const frames: Frame[] = [];
  const unsubscribe = client.onFrame(frame => frames.push(frame));
  const feed = client.send({ type: "feed", target: C, kg: 2 });
  const step = client.send({ type: "step", ticks: 240 * 10 });
  assert.equal((await client.ready).sequence, 1);
  assert.ok((await feed).accepted && (await step).accepted);
  assert.deepEqual(frames.map(f => f.sequence), [1, 2, 3]);
  const opening = frames[0].beds[C].bedKg;
  assert.ok(Math.abs(opening - 12) < 1e-6 && frames[0].beds[C].passingKg > 0);
  assert.ok(Math.abs(client.poses.latest!.beds[C].bedKg - opening - 2) < 1e-8);
  assert.ok(frames[2].events.some(e => e.type === "sail-pass"));
  assert.equal(client.poses.sample()!.timeS, 10);
  unsubscribe();
  const invalid: Command = { type: "clear", pair: R, meshM: -1 };
  const [failed, bag] = await Promise.allSettled([client.send(invalid), client.send({ type: "clear", pair: C, meshM: .03 })]);
  assert.equal(failed.status, "rejected");
  assert.ok(bag.status === "fulfilled" && Math.abs(bag.value.product!.productKg - opening - 2) < 1e-8);
  assert.equal(frames.length, 3);
});

test("teardown and worker errors reject outstanding calls and terminate exactly once", async () => {
  for (const fault of [true, false]) {
    const port = new ThreadPort();
    const client = new MillClient({ paused: true, weather: { mode: "manual" } }, port);
    let reported = false;
    client.onerror = () => { reported = true; };
    const pending = client.send({ type: "pause" });
    if (fault) port.dispatchEvent(new Event("messageerror")); else client.close();
    await assert.rejects(client.ready);
    await assert.rejects(pending);
    await assert.rejects(client.send({ type: "resume" }));
    client.close();
    assert.ok(port.terminated); assert.equal(reported, fault);
  }
});

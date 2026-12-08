// node --test tools/pack-lock.test.ts : one pack at a time (../tools/pack/lock.mjs, 1 Dec). Each taker runs in
// its own process, as packs from different sessions do.
import { test } from "node:test";
import assert from "node:assert/strict";
import { spawn, spawnSync } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { pathToFileURL } from "node:url";

const lockUrl = pathToFileURL(join(import.meta.dirname, "../../tools/pack/lock.mjs")).href;
const dir = mkdtempSync(join(tmpdir(), "pack-lock-test-"));
const file = join(dir, "pack.lock");
const env = (extra: Record<string, string> = {}) => {
  const e: Record<string, string> = { ...(process.env as Record<string, string>), WINDMILL_PACK_LOCK_FILE: file, ...extra };
  delete e.WINDMILL_PACK_LOCK;
  return { ...e, ...extra };
};
/** A taker: takes the lock, prints how long it waited and what the lock held, keeps it holdMs, releases. */
const taker = (holdMs: number, maxWaitS = 20) => `
  const { takePackLock } = await import(${JSON.stringify(lockUrl)});
  const t0 = Date.now();
  try {
    const release = takePackLock("test " + process.pid, { maxWaitS: ${maxWaitS}, pollMs: 50, log: () => {} });
    const held = JSON.parse((await import("node:fs")).readFileSync(${JSON.stringify(file)}, "utf8"));
    console.log(JSON.stringify({ waitedMs: Date.now() - t0, held }));
    await new Promise((r) => setTimeout(r, ${holdMs}));
    release();
  } catch (e) { console.log(JSON.stringify({ error: e.message })); }
`;
const run = (holdMs: number, extra: Record<string, string> = {}, maxWaitS = 20) =>
  spawnSync(process.execPath, ["--input-type=module", "-e", taker(holdMs, maxWaitS)], { env: env(extra), encoding: "utf8" });
const start = (holdMs: number) => spawn(process.execPath, ["--input-type=module", "-e", taker(holdMs)], { env: env(), stdio: ["ignore", "pipe", "inherit"] });
const firstLine = (p: ReturnType<typeof start>) => new Promise<string>((ok) => { let out = ""; p.stdout!.on("data", (d) => { out += d; if (out.includes("\n")) ok(out.split("\n")[0]); }); });
const exited = (p: ReturnType<typeof start>) => new Promise((ok) => p.on("exit", ok));

test.after(() => rmSync(dir, { recursive: true, force: true }));

test("a free lock is taken at once, with the taker's pid, and gone once released", () => {
  const r = JSON.parse(run(0).stdout.trim());
  assert.ok(r.waitedMs < 1000, `${r.waitedMs} ms`);
  assert.equal(typeof r.held.pid, "number");
  assert.ok(!existsSync(file));
});

test("a second pack waits until the first releases", async () => {
  const first = start(1500);
  const a = JSON.parse(await firstLine(first));
  const b = JSON.parse(run(0).stdout.trim());
  await exited(first);
  assert.ok(a.waitedMs < 1000);
  assert.ok(b.waitedMs >= 1000, `the second waited ${b.waitedMs} ms behind a 1.5 s hold`);
  assert.notEqual(a.held.token, b.held.token);
  assert.ok(!existsSync(file));
});

test("a dead holder's lock is cleared", () => {
  const dead = spawnSync(process.execPath, ["-e", "console.log(process.pid)"], { encoding: "utf8" });
  writeFileSync(file, JSON.stringify({ token: "old", pid: Number(dead.stdout.trim()), who: "a pack that died", since: "earlier" }) + "\n");
  const r = JSON.parse(run(0).stdout.trim());
  assert.ok(!r.error, r.error);
  assert.notEqual(r.held.token, "old");
});

test("waiting gives up after maxWaitS, naming the holder", async () => {
  const first = start(3000);
  await firstLine(first);
  const r = JSON.parse(run(0, {}, 1).stdout.trim());
  await exited(first);
  assert.match(r.error ?? "", /still held after \d+ s by pid \d+ \(test \d+/);
});

test("a child of the holder (assets.mjs runs pack.mjs) goes ahead, and its pid keeps the lock live", () => {
  writeFileSync(file, JSON.stringify({ token: "parent", pid: process.pid, who: "assets", since: "now" }) + "\n");
  const r = JSON.parse(run(0, { WINDMILL_PACK_LOCK: "parent" }).stdout.trim());
  assert.ok(r.waitedMs < 1000);
  assert.equal(r.held.token, "parent");
  assert.equal(r.held.pids.length, 1);
  assert.ok(existsSync(file), "the child leaves its parent's lock in place");
  assert.equal(JSON.parse(readFileSync(file, "utf8")).token, "parent");
  rmSync(file);
});

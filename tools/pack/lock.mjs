// One pack at a time, across every session and worktree (the review, 1 Dec 15:1x): the pack is CPU work (gltfpack's
// candidates and the clash gate), and two at once pushed the machine into swap; it used to hold the channel's GPU queue
// for its whole run instead (one held it 18 min while the release waited behind it). The lock is a file in the MAIN
// checkout's local/ (found through git's common dir, so worktrees share it): { token, pid, who, since }. A holder that
// has died (its pid gone) leaves a stale lock, which the next taker clears. Waiting prints who holds it, and gives up
// after maxWaitS. A child of the holder (assets.mjs runs pack.mjs) inherits the hold through WINDMILL_PACK_LOCK and adds
// its pid to the lock's pids.
import { execFileSync } from "node:child_process";
import { randomUUID } from "node:crypto";
import { mkdirSync, readFileSync, renameSync, rmSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));

/** The lock file: <main checkout>/local/pack.lock (WINDMILL_PACK_LOCK_FILE overrides, for tests). */
export function lockFile() {
  if (process.env.WINDMILL_PACK_LOCK_FILE) return resolve(process.env.WINDMILL_PACK_LOCK_FILE);
  let main = resolve(here, "../..");
  try {
    const common = execFileSync("git", ["rev-parse", "--path-format=absolute", "--git-common-dir"], { cwd: here, encoding: "utf8", stdio: ["ignore", "pipe", "ignore"] }).trim();
    if (common) main = dirname(common);
  } catch { /* not a git checkout: this one's local/ */ }
  return join(main, "local", "pack.lock");
}

const read = (file) => { try { return JSON.parse(readFileSync(file, "utf8")); } catch { return null; } };
const alive = (pid) => { try { process.kill(pid, 0); return true; } catch (e) { return e.code === "EPERM"; } };
/** A lock is live while its holder or any process it handed the hold to runs. */
const live = (held) => [held.pid, ...(held.pids ?? [])].some(alive);
const sleep = (ms) => Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, ms);

/**
 * Take the pack lock (waiting while another session's pack holds it) and return a release function. Synchronous, so a
 * synchronous build step can hold it across its own child processes. Throws after maxWaitS.
 */
export function takePackLock(who, { maxWaitS = 3600, pollMs = 5000, log = (m) => console.log(m) } = {}) {
  const file = lockFile();
  const inherited = process.env.WINDMILL_PACK_LOCK;
  const mine = inherited ? read(file) : null;
  if (mine && mine.token === inherited) {
    // Our parent holds it: add this process, so the lock stays live while we run even if the parent dies first.
    const tmp = `${file}.${process.pid}.tmp`;
    writeFileSync(tmp, JSON.stringify({ ...mine, pids: [...(mine.pids ?? []), process.pid] }) + "\n");
    renameSync(tmp, file);
    return () => {};
  }
  mkdirSync(dirname(file), { recursive: true });
  const token = randomUUID(), t0 = Date.now();
  let told = 0;
  for (;;) {
    try {
      writeFileSync(file, JSON.stringify({ token, pid: process.pid, who, since: new Date().toISOString() }) + "\n", { flag: "wx" });
      break;
    } catch (e) {
      if (e.code !== "EEXIST") throw e;
    }
    const held = read(file);
    if (held && !live(held)) {
      // Its holder is gone: clear it, unless someone else already has (read again just before).
      if (read(file)?.token === held.token) { rmSync(file, { force: true }); log(`pack lock: cleared a stale lock (pid ${held.pid}, ${held.who}, since ${held.since})`); }
      continue;
    }
    const waited = (Date.now() - t0) / 1000;
    if (waited > maxWaitS) throw new Error(`pack lock: still held after ${Math.round(waited)} s by pid ${held?.pid} (${held?.who}, since ${held?.since}); ${file}`);
    if (!told || Date.now() - told > 60000) {
      log(`pack lock: waiting for another pack (pid ${held?.pid ?? "?"}, ${held?.who ?? "?"}, since ${held?.since ?? "?"}): one pack at a time`);
      told = Date.now();
    }
    sleep(held ? pollMs : 200); // an unreadable lock is being written right now
  }
  process.env.WINDMILL_PACK_LOCK = token;
  let released = false;
  const release = () => {
    if (released) return;
    released = true;
    if (read(file)?.token === token) rmSync(file, { force: true });
    if (process.env.WINDMILL_PACK_LOCK === token) delete process.env.WINDMILL_PACK_LOCK;
    process.off("exit", release);
  };
  process.on("exit", release);
  for (const sig of ["SIGINT", "SIGTERM", "SIGHUP"]) process.once(sig, () => { release(); process.exit(128 + ({ SIGINT: 2, SIGTERM: 15, SIGHUP: 1 })[sig]); });
  return release;
}

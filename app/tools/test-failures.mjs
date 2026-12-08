// A node:test reporter that writes nothing to the console and appends every failure to a log, so a failure that won't
// come back still names itself (30 Nov: one failing test in five full runs, not seen again in 49 runs and 144 contended
// runs of the timing tests; its name was lost with the run's output). `npm test` runs it beside the usual spec reporter.
// The log is ../local/test-failures.log (gitignored), or $TEST_FAILURE_LOG. One JSON line per failure: when, which file
// and test, the error's first lines, and the run's process id (failures from one run share it).
import { appendFileSync, mkdirSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const log = process.env.TEST_FAILURE_LOG ?? resolve(dirname(fileURLToPath(import.meta.url)), "../../local/test-failures.log");

export default async function* failures(source) {
  // A file that fails as it loads (an assert at import) is reported as "test failed"; what went wrong is on its stderr.
  const stderr = new Map();
  for await (const event of source) {
    if (event.type === "test:stderr") {
      const k = event.data.file ?? "";
      stderr.set(k, ((stderr.get(k) ?? "") + event.data.message).slice(-4000));
      continue;
    }
    if (event.type !== "test:fail") continue;
    const d = event.data;
    if (d.details?.type === "suite") continue; // its failing tests are logged themselves
    const err = d.details?.error;
    const cause = err?.cause ?? err;
    let message = String(cause?.stack ?? cause?.message ?? cause ?? "").split("\n").slice(0, 6).join("\n");
    const out = [...stderr].find(([k]) => k && d.file && (k === d.file || k.endsWith(d.file) || d.file.endsWith(k)))?.[1];
    if (out && (d.name === d.file || message === "test failed")) message += "\n" + out.trim().split("\n").slice(-20).join("\n");
    try {
      mkdirSync(dirname(log), { recursive: true });
      appendFileSync(log, JSON.stringify({ at: new Date().toISOString(), run: process.pid, file: d.file, test: d.name, ms: d.details?.duration_ms, error: message }) + "\n");
    } catch {
      // A log that can't be written never fails the run.
    }
  }
}

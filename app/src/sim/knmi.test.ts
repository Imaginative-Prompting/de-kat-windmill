import assert from "node:assert/strict";
import test from "node:test";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { refreshKnmi } from "../../tools/simlab.ts";
import { measuredMorning } from "./knmi.ts";

const header = "# STN,YYYYMMDD,HH,   DD,   FH,   FX\n";
const fixture = header + [10,11,12].flatMap(h => [240,225,249].map(id =>
  [id,20261130,h,(id === 240 && h === 11) ? 990 : id === 225 ? 200 : 180,40,78].join(","))).join("\n");
test("all nine KNMI station hours preserve source values, units, time zones and variable bearings", () => {
  const measured = measuredMorning(fixture)!;
  assert.equal(measured.provisional, false); assert.equal(measured.records.length, 3);
  assert.equal(measured.records[0].time, "2026-11-30T11:00:00+01:00");
  assert.equal(measured.records[1].fromDeg, 200); assert.equal(measured.records[1].directionStation, 225);
  assert.deepEqual(measured.records[1].measurements[0], { station: 240, dd: 990, speed10: 4, gust10: 7.8 });
  assert.equal(measuredMorning(header), null);
  assert.equal(measuredMorning(fixture.replace("249,20261130,12,180,40,78","249,20261130,12,180,,78")), null);
  assert.throws(() => measuredMorning("unavailable"));
});

test("a refresh preserves the existing file until publication, replaces once, and is idempotent", async t => {
  const dir = await mkdtemp(join(tmpdir(), "de-kat-weather-test-"));
  t.after(() => rm(dir, { recursive: true, force: true }));
  const dest = join(dir, "weather.json");
  await writeFile(dest, "provisional\n");
  await refreshKnmi(async () => new Response(header), dest);
  assert.equal(await readFile(dest, "utf8"), "provisional\n");
  await assert.rejects(refreshKnmi(async () => new Response("", { status: 404 }), dest));
  assert.equal(await readFile(dest, "utf8"), "provisional\n");
  await refreshKnmi(async () => new Response(fixture), dest);
  assert.equal(JSON.parse(await readFile(dest, "utf8")).sourceUrl.includes("2026113012"), true);
  assert.match(await refreshKnmi(async () => new Response(fixture), dest), /current/);
});

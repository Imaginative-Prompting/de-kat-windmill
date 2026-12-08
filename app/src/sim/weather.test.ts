import test from "node:test";
import assert from "node:assert/strict";
import { filmedOffsetS, forecastUrl, loadWeather, morningWeather } from "./weather.ts";
import replayData from "./data/morning-2026-11-30.json" with { type: "json" };
import { logProfile } from "./wind.ts";

const values = (time: unknown, speed: unknown, dir: unknown, gust: unknown) =>
  ({ time, wind_speed_10m: speed, wind_direction_10m: dir, wind_gusts_10m: gust });
const units = values("unixtime", "m/s", "°", "m/s");
const now = 1796036400;
const payload = () => ({ hourly_units: units, current_units: units, current: values(now, 3, 350, 6),
  hourly: values([now-3600, now, now+3600], [4, 4, 5], [330, 340, 10], [5, 6, 8]) });

test("default live source requests current and hourly in SI units and crosses north on the short arc", async () => {
  let calls = 0;
  const w = await loadWeather({ fetch: async (url, init) => {
    calls++; assert.equal(String(url), forecastUrl);
    const query = new URL(String(url)).searchParams;
    assert.equal(query.get("latitude"), "52.475"); assert.equal(query.get("longitude"), "4.818");
    assert.equal(query.get("current"), query.get("hourly")); assert.equal(query.get("wind_speed_unit"), "ms");
    assert.ok(init?.signal); return Response.json(payload());
  } });
  assert.equal(calls, 1); assert.equal(w.mode, "live"); assert.equal(w.originUnix, now);
  assert.deepEqual(w.referenceAt(0), { speed10: 3, fromDeg: 350, gust10: 6 });
  assert.deepEqual(w.referenceAt(1800), { speed10: 4, fromDeg: 0, gust10: 8 });
  assert.equal(w.referenceAt(7200).fromDeg, 10);
});

test("network, service and malformed observations fall back quietly to the actual sliders", async () => {
  const bad = payload(); bad.current.wind_speed_10m = null;
  for (const fetcher of [async () => { throw Error("offline"); }, async () => new Response("", { status: 503 }),
    async () => Response.json(bad), async () => Response.json({ ...payload(), hourly_units: values("unixtime","km/h","°","km/h") }),
    async () => Response.json({ ...payload(), hourly: values([],[],[],[]) })]) {
    const w = await loadWeather({ fetch: fetcher, manual: { speed10: 2.5, fromDeg: 240, turbulence: 0, gusts: [], shadow: false, meanderDeg: 0 } });
    assert.equal(w.mode, "manual"); assert.equal(w.wind.sample(1,0,0,10).speed, 2.5); assert.equal(w.referenceAt(10).fromDeg, 240);
  }
});

test("manual and replay are offline; replay seeks use the same clock and gust realization", async () => {
  let calls = 0;
  const noFetch = async () => { calls++; throw Error("unneeded"); };
  assert.equal((await loadWeather({ mode: "manual", fetch: noFetch })).mode, "manual");
  const w = await loadWeather({ mode: "replay-2026-11-30", fetch: noFetch });
  const clip = morningWeather(filmedOffsetS);
  assert.equal(calls, 0); assert.equal(filmedOffsetS, 4814);
  assert.deepEqual(w.wind.sample(filmedOffsetS + 2.5, 2, 3, 10), clip.wind.sample(2.5, 2, 3, 10));
  // Source-independent assertions also apply after the KNMI refresh.
  const a = w.referenceAt(3600), b = w.referenceAt(7200);
  const reference = replayData.speedKind === "preceding-hour-mean" ? b.speed10 : a.speed10 + (b.speed10 - a.speed10) * 1214/3600;
  assert.ok(Math.abs(clip.referenceAt(0).speed10 - reference) < 1e-9);
  assert.ok(a.gust10 >= a.speed10 && b.gust10 >= b.speed10);
  let peak = 0;
  for (let t = 0; t < 3600; t++) peak = Math.max(peak, w.wind.sample(t, 0, 0, 20).speed / logProfile(20));
  assert.ok(peak > .98*a.gust10 && peak <= a.gust10 + .001);
});

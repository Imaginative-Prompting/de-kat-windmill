import test from "node:test";
import assert from "node:assert/strict";
import { sampleTable, skyTable, sunThrough } from "./atmosphere.ts";
import { cloudNoise, NOISE_SIZE } from "./cloud-noise.ts";
import { computeLook, lightning, liveWeather, mixWeather, WEATHER } from "./look.ts";
import { clockText, drifted, initialSky, parseClock, presetMinutes } from "./sky-control.ts";
import { fromDutch, sunAt } from "./sun.ts";

const rad = Math.PI / 180;
const at = (time: string, date = "2026-11-30") => fromDutch(date, parseClock(time)!);
const lum = (c: number[]) => 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];

test("the clear sky is blue overhead by day and warm towards a low sun", () => {
  const noon = skyTable(40), zenith = sampleTable(noon, 90 * rad, 0);
  assert.ok(zenith[2] > zenith[1] && zenith[1] > zenith[0], `${zenith}`);
  const low = skyTable(3), towards = sampleTable(low, 3 * rad, 0), away = sampleTable(low, 3 * rad, Math.PI);
  assert.ok(towards[0] > towards[2] * 2, `towards ${towards}`);
  assert.ok(lum(towards) > lum(away), "brighter towards the sun");
  assert.ok(lum(sampleTable(skyTable(-12), 60 * rad, 0)) < lum(sampleTable(noon, 60 * rad, 0)) / 500, "night is dark");
});

test("sunlight reddens as the sun sinks and is gone below the horizon", () => {
  const high = sunThrough(45), low = sunThrough(2);
  assert.ok(high[2] / high[0] > 0.6 && low[2] / low[0] < 0.2, `${high} ${low}`);
  assert.deepEqual(sunThrough(-2), [0, 0, 0]);
});

test("a clear noon lights by the sun, a deck takes it away, and the night has no sun and lit windows", () => {
  const clear = computeLook(at("12:20"), WEATHER.clear), cloudy = computeLook(at("12:20"), WEATHER.cloudy), rain = computeLook(at("12:20"), WEATHER.rain);
  assert.ok(lum(clear.keyColor) > 1.5 && lum(rain.keyColor) < 0.15, `${clear.keyColor} ${rain.keyColor}`);
  assert.ok(lum(cloudy.bakeTint) > lum(clear.bakeTint), "under cloud the sky gives the walls more than a clear sky does");
  const night = computeLook(at("21:00"), WEATHER.clear);
  assert.equal(night.night, 1);
  assert.ok(night.stars > 0.9 && lum(night.horizon) < lum(clear.horizon) / 8);
  assert.ok(night.roomTint[0] > night.roomTint[2] * 1.5 && lum(night.roomTint) > lum(night.bakeTint) * 4, "rooms keep their warm lamps");
  const storm = computeLook(at("14:00"), WEATHER.storm), day = computeLook(at("14:00"), WEATHER.cloudy);
  assert.ok(lum(storm.deckTop) < lum(day.deckTop) * 0.7, "a storm sky is darker than a cloudy one");
});

test("every look is finite at every hour in every weather", () => {
  for (const weather of Object.values(WEATHER)) {
    for (let m = 0; m < 1440; m += 90) {
      const l = computeLook(fromDutch("2026-11-30", m), weather);
      for (const v of [...l.keyColor, ...l.horizon, ...l.bakeTint, ...l.roomTint, ...l.deckTop, ...l.cloudLit, ...l.discColor]) assert.ok(Number.isFinite(v) && v >= 0, `${m}`);
      assert.ok(l.table.every((v) => Number.isFinite(v) && v >= 0), `table ${m}`);
    }
  }
});

test("live weather codes map to the sky they name", () => {
  const now = (code: number, cloudCover = 50, visibility = 30000, precipitation = 0) => liveWeather({ code, cloudCover, visibility, precipitation });
  assert.equal(now(95).thunder, 1);
  assert.ok(now(61, 100, 9000, 2).rain > 0.5);
  assert.equal(now(45).fog, 1);
  assert.ok(now(0, 5).cover < 0.2 && now(3, 100).cover === 1 && now(3, 100).rain === 0);
});

test("the cloud field is spread evenly, so cover means cover, and is the same every time", () => {
  const a = cloudNoise();
  for (const channel of [0, 1]) {
    let over = 0;
    for (let i = 0; i < NOISE_SIZE * NOISE_SIZE; i++) if (a[i * 4 + channel] > 0.3 * 255) over++;
    assert.ok(Math.abs(over / (NOISE_SIZE * NOISE_SIZE) - 0.7) < 0.01, `${over}`);
  }
  assert.deepEqual(cloudNoise().slice(0, 64), a.slice(0, 64));
});

test("lightning is rare, brief and repeatable", () => {
  let lit = 0;
  const steps = 60 * 130;
  for (let i = 0; i < steps; i++) if (lightning(i / 60) > 0.05) lit++;
  assert.ok(lit > 0 && lit / steps < 0.06, `${lit / steps}`);
  assert.equal(lightning(100.25), lightning(100.25));
});

test("a storm rolls in evenly: the ends are the two weathers, the sun goes and the rain comes on the way", () => {
  assert.deepEqual(mixWeather(WEATHER.cloudy, WEATHER.storm, 0), WEATHER.cloudy);
  assert.deepEqual(mixWeather(WEATHER.cloudy, WEATHER.storm, 1), WEATHER.storm);
  const key = [0, 0.25, 0.5, 0.75, 1].map((t) => lum(computeLook(at("14:00"), mixWeather(WEATHER.clear, WEATHER.storm, t)).keyColor));
  for (let i = 1; i < key.length; i++) assert.ok(key[i] <= key[i - 1] + 1e-9, `${key}`);
  assert.ok(mixWeather(WEATHER.clear, WEATHER.storm, 0.5).rain === 0.5);
});

test("clouds are where the clock puts them: the same on a second take, and bent, not jumped, by a turning wind", () => {
  const east = { x: 1, y: 0 }, north = { x: 0, y: 1 };
  const run = (from: { x: number; y: number }, start: number) => {
    let d = from, t = start;
    for (let i = 1; i <= 90; i++) { d = drifted(d, east, t, i / 30); t = i / 30; }
    return d;
  };
  const first = run({ x: 0, y: 0 }, 0), again = run({ x: 5, y: 7 }, 40); // a take after other work
  assert.ok(Math.abs(first.x - again.x) < 1e-9 && Math.abs(first.y - again.y) < 1e-9, `${first.x} ${again.x}`);
  const turned = drifted(first, north, 3, 3.1);
  assert.ok(Math.abs(turned.x - first.x) < 1e-12 && turned.y < first.y);
});

test("the page's sky, time and date; a bare ?time= is not the sun's", () => {
  const q = (s: string) => initialSky(new URLSearchParams(s), {});
  assert.deepEqual(q("sky=storm&time=15:30&date=2026-12-10"), { sky: "storm", date: "2026-12-10", minutes: 930 });
  assert.deepEqual(q("weather=filmed&time=11:47"), { sky: "filmed", date: "2026-11-30", minutes: 740 });
  assert.deepEqual(q("sky=hdri"), { sky: "filmed", date: "2026-11-30", minutes: 740 });
  assert.deepEqual(q("sky=cloudy&toward=storm&mix=0.4"), { sky: "cloudy", date: "2026-11-30", minutes: 740, toward: "storm", mix: 0.4 });
  assert.deepEqual(q("toward=storm&mix=1"), { sky: "filmed", date: "2026-11-30", minutes: 740 });
  assert.deepEqual(initialSky(new URLSearchParams(""), { sky: "rain", minutes: "600" }), { sky: "rain", date: "2026-11-30", minutes: 600 });
  assert.equal(parseClock("24:00"), null);
  assert.equal(clockText(parseClock("07:05")!), "07:05");
});

test("the named times on the filmed day: sunrise, noon, golden hour, night", () => {
  const t = presetMinutes("2026-11-30");
  assert.ok(t.sunrise > 8 * 60 && t.sunrise < 9.2 * 60, clockText(t.sunrise));
  assert.ok(Math.abs(t.noon - (12 * 60 + 30)) <= 20, clockText(t.noon));
  assert.ok(t.golden > 14 * 60 && t.golden < 16 * 60, clockText(t.golden));
  assert.ok(sunAt(fromDutch("2026-11-30", t.golden)).elevation >= 5);
});

test("the lamps' bake is for the dark alone: never by day, even under a storm", () => {
  for (const weather of Object.values(WEATHER)) assert.equal(computeLook(at("14:00"), weather).lamps, 0);
  const dusk = computeLook(at("16:45"), WEATHER.clear).lamps;
  assert.ok(dusk > 0.05 && dusk < 0.95, `dusk ${dusk}`);
  assert.equal(computeLook(at("21:00"), WEATHER.cloudy).lamps, 1);
});

test("with the lamps baked, a room's day light fades to what the night sky sends in", () => {
  const day = computeLook(at("12:20"), WEATHER.cloudy), night = computeLook(at("21:00"), WEATHER.clear);
  assert.deepEqual(day.roomSky, day.roomTint);
  assert.deepEqual(night.roomSky, night.bakeTint);
  assert.ok(night.roomSky[0] < night.roomTint[0] / 4, "no warm day bake under the lamps");
});

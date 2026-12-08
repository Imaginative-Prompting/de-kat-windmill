import { test } from "node:test";
import assert from "node:assert/strict";
import { clockText, FILMED_DATE, FILMED_MINUTES, initialSky, parseClock, presetMinutes } from "./sky-control.ts";
import { fromDutch, sunAt } from "./sun.ts";

const from = (query: string, stored: { sky?: string | null; minutes?: string | null } = {}) => initialSky(new URLSearchParams(query), stored);

test("a clock reads and prints as it is written; anything else is no time", () => {
  assert.equal(parseClock("07:45"), 465);
  assert.equal(parseClock("0:00"), 0);
  assert.equal(clockText(465), "07:45");
  for (const bad of ["24:00", "12:60", "noon", "", null, undefined]) assert.equal(parseClock(bad), null, String(bad));
});

test("with nothing asked or stored the page opens on the filmed morning", () => {
  assert.deepEqual(from(""), { sky: "filmed", date: FILMED_DATE, minutes: FILMED_MINUTES });
});

test("?sky= takes ?time= and ?date=; without it ?time= is the wind's and the sky keeps what was chosen", () => {
  assert.deepEqual(from("sky=storm&time=14:00&date=2026-06-21"), { sky: "storm", date: "2026-06-21", minutes: 840 });
  assert.deepEqual(from("time=02:00&date=2026-06-21"), { sky: "filmed", date: FILMED_DATE, minutes: FILMED_MINUTES });
  assert.deepEqual(from("time=02:00", { sky: "fog", minutes: "600" }), { sky: "fog", date: FILMED_DATE, minutes: 600 });
});

test("the address outranks what was stored, and nonsense in either is passed over", () => {
  assert.equal(from("sky=clear", { sky: "rain" }).sky, "clear");
  assert.equal(from("sky=hail", { sky: "rain" }).sky, "rain");
  assert.equal(from("", { sky: "hail", minutes: "soon" }).sky, "filmed");
  assert.equal(from("", { minutes: "soon" }).minutes, FILMED_MINUTES);
  assert.equal(from("", { minutes: "5000" }).minutes, 1439);
});

test("the named times are where the sun is: just up, highest, low in the afternoon, and nine at night", () => {
  for (const date of [FILMED_DATE, "2026-06-21"]) {
    const p = presetMinutes(date);
    const up = (m: number) => sunAt(fromDutch(date, m)).elevation;
    assert.ok(p.sunrise < p.noon && p.noon < p.golden && p.night === 1260, JSON.stringify(p));
    assert.ok(up(p.sunrise) >= 1.5 && up(p.sunrise - 5) < 1.5, `sunrise ${up(p.sunrise)}`);
    assert.ok(up(p.noon) >= up(p.noon - 30) && up(p.noon) >= up(p.noon + 30));
    assert.ok(up(p.golden) >= 5 && up(p.golden + 5) < 5, `golden ${up(p.golden)}`);
  }
});

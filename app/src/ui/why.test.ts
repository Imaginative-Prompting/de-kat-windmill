// node --test src/ui/why.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { whyStill, windPhrase, filmedLabel } from "./why.ts";
import startWind from "../sim/data/start-wind.json" with { type: "json" };

type F = Parameters<typeof whyStill>[0];
const frame = (speed10: number, mode: F["weather"]["mode"], action: string | null, brakeRope = 1): F => ({
  weather: { mode, source: "test", provisional: false, originUnix: null, reference: { speed10, fromDeg: 225, gust10: speed10 } },
  tour: action === null ? null : { action, headingDeg: 225, targetCloth: "vol", brakeRope, engaged: { n: false, s: false }, chopping: false } as F["tour"],
  mill: { rpm: 0 } as F["mill"],
});
const N = startWind.startsAboveMs;

test("N is measured: the sails start from rest at a few m/s, and the line says it to 0.1 m/s", () => {
  assert.ok(N > 1 && N < 8, `N ${N}`);
  const w = whyStill(frame(1.0, "live", "loose"), "live", "en", N)!;
  assert.equal(w.text, `1.0 m/s at Zaandam now; the sails need about ${N.toFixed(1)} m/s to start.`);
  assert.equal(w.reason, "wind");
  assert.equal(w.offerFilmed, true);
});

test("too little wind, in Dutch, with a decimal comma", () => {
  const w = whyStill(frame(1.0, "live", "loose"), "live", "nl", 3.06)!;
  assert.equal(w.text, "Nu 1,0 m/s bij Zaandam; de wieken hebben ongeveer 3,1 m/s nodig om te gaan draaien.");
});

test("the wind's source is named: the visitor's own, the filmed morning, a failed live fetch", () => {
  assert.match(whyStill(frame(1.2, "manual", "loose"), "set", "en", 3.06)!.text, /^1\.2 m\/s, the wind you set; the sails need about 3\.1 m\/s/);
  assert.match(whyStill(frame(1.2, "manual", "loose"), "live", "en", 3.06)!.text, /live wind couldn't be fetched/);
  const filmed = whyStill(frame(2.0, "replay-2026-11-30", "loose"), "filmed", "en", 3.06)!;
  assert.match(filmed.text, /on the morning it was filmed/);
  assert.equal(filmed.offerFilmed, false, "already on the filmed morning: no button");
  assert.match(windPhrase(frame(2, "replay-2026-11-30", null), "filmed", "nl"), /ochtend van de opnames/);
});

test("braked: for what, from the miller's action, never the wind's line", () => {
  for (const [action, en, nl] of [
    ["storm", /storm is coming/, /er komt storm/],
    ["winding", /winds the cap into the wind/, /de kap op de wind kruit/],
    ["reefing", /sets their cloth/, /de zeilen voorlegt/],
  ] as const) {
    const w = whyStill(frame(9, "live", action, 0), "live", "en", 3.06)!;
    assert.equal(w.reason, "brake", action);
    assert.match(w.text, en);
    assert.equal(w.offerFilmed, false);
    assert.match(whyStill(frame(9, "live", action, 0), "live", "nl", 3.06)!.text, nl);
  }
  const calm = whyStill(frame(0.3, "live", "sheltered", 0), "live", "en", 3.06)!;
  assert.equal(calm.reason, "brake");
  assert.match(calm.text, /^0\.3 m\/s at Zaandam now: too little to work, so the miller keeps the sails on the brake\. They need about 3\.1 m\/s\.$/);
  assert.equal(calm.offerFilmed, true);
});

test("enough wind but still: starting, or the stones holding the sails", () => {
  assert.equal(whyStill(frame(3.5, "live", "starting"), "live", "en", 3.06)!.reason, "starting");
  assert.match(whyStill(frame(3.8, "live", "chalk"), "live", "en", 3.06)!.text, /stones in gear hold the sails back/);
  assert.match(whyStill(frame(3.8, "live", "chalk"), "live", "nl", 3.06)!.text, /stenen in het werk/);
});

test("the one tap's label in both languages", () => {
  assert.equal(filmedLabel("en"), "Use the wind from the morning it was filmed");
  assert.match(filmedLabel("nl"), /ochtend van de opnames/);
});

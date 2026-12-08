import assert from "node:assert/strict";
import test from "node:test";
import { workerHost } from "../bridge/host.ts";
import { WorkerMill } from "../bridge/session.ts";
import type { CommandResult, Reply } from "../bridge/protocol.ts";
import { bedCapacityKg, FeedController } from "../sim/grind/feed.ts";
import type { FeedRefusal } from "../sim/grind/feed.ts";
import { clothSteps } from "../sim/miller/rules.ts";
import { clothFraction } from "../sim/sails.ts";
import { loadWeather } from "../sim/weather.ts";
import { millerCloth, millerControls, millerIntro, millerMessages, millerPairs, millerRefusal, millerWarnings } from "./miller.ts";
import type { MillerMessageKey } from "./miller.ts";
import { openSide, redSide } from "./pairs.ts";

test("the stage lists all six working rigs and the furled setting in both languages", () => {
  assert.deepEqual(Object.keys(millerCloth), [...clothSteps, "bare"]);
  assert.deepEqual(Object.keys(millerCloth).sort(), Object.keys(clothFraction).sort());
  for (const entry of [...Object.values(millerControls), ...Object.values(millerCloth)]) {
    for (const lang of ["en", "nl"] as const) {
      assert.ok(entry[lang].title.trim());
      assert.ok(entry[lang].text.trim());
    }
  }
});

test("each introduction has three sentences and quotes the miller in the reader’s language", () => {
  for (const lang of ["en", "nl"] as const) {
    const intro = millerIntro[lang];
    const sentences = new Intl.Segmenter(lang, { granularity: "sentence" }).segment(intro.text);
    assert.equal([...sentences].length, 3);
    assert.match(intro.text, /“[^”]+”/);
    assert.equal(new URL(intro.source).pathname.split("/")[1], lang);
  }
});

function checkMessage(key: MillerMessageKey) {
  const message = millerMessages[key];
  assert.ok(message.en.trim() && message.nl.trim(), key);
  assert.notEqual(message.en, message.nl, key);
}
const wind = (speed10: number, fromDeg = 90) => loadWeather({ mode: "manual",
  manual: { speed10, fromDeg, gusts: [], turbulence: 0, meanderDeg: 0 } });

test("every feed refusal from a visitor action has advice in English and Dutch", () => {
  const c = new FeedController();
  const off = { engaged: { n: false, s: false }, chopping: false };
  const on = { engaged: { n: true, s: true }, chopping: true };
  const refusals = {
    "wrong-station": c.select("chalk", redSide),
    "pair-not-engaged": c.shovel(off),
    "outside-bed": c.shovel(on, null),
    "invalid-mesh": c.collect("n", 0),
    "no-chips-ready": c.transferChips(on),
  };
  c.beds[openSide].feed(bedCapacityKg(openSide, "chalk"));
  c.select("logwood", "tub");
  const chopper = c.shovel(off);
  assert.ok(c.shovel(on).accepted);
  c.select("brazilwood", "tub");
  const otherWood = c.shovel(on);
  c.select("chalk");
  const all = { ...refusals, "bed-too-full": c.shovel(on), "chopper-not-engaged": chopper,
    "batch-in-use": otherWood } satisfies Record<FeedRefusal, Pick<CommandResult, "accepted" | "reason">>;
  for (const [key, result] of Object.entries(all)) {
    assert.ok(!result.accepted);
    assert.equal(result.reason, key);
    checkMessage(result.reason);
  }
});

test("sail, brake, pawl and winding refusals resolve from real worker commands", async () => {
  const worker = new WorkerMill({ mode: "miller" }, await wind(7));
  function refusal(command: Parameters<WorkerMill["control"]>[0], expected: MillerMessageKey) {
    const result = worker.control(command);
    assert.equal(result.accepted, false, command.type);
    assert.equal(millerRefusal(command, result, worker.mill.snapshot()), expected);
    checkMessage(expected);
  }
  refusal({ type: "cloth", sail: 1, setting: "halve" }, "inaccessible-sail");
  refusal({ type: "hook-rope" }, "lift-rope-first");
  refusal({ type: "unhook-rope" }, "lever-already-unhooked");
  refusal({ type: "rehook" }, "cap-secured");
  worker.control({ type: "wind-cap", direction: 1, effort: 1 });
  refusal({ type: "rehook" }, "keep-hauling");
  worker.control({ type: "secure-cap" });
  worker.control({ type: "lift-rope" });
  worker.control({ type: "hook-rope" });
  refusal({ type: "unhook-rope" }, "lift-rope-first");
  refusal({ type: "next-sail" }, "brake-released");
  worker.mill.advance(1);
  refusal({ type: "next-sail" }, "moving");
  refusal({ type: "pawl", engaged: true }, "pawl-moving");
  refusal({ type: "controls", controls: { pawl: true } }, "pawl-moving");
  worker.setMode("tour");
  refusal({ type: "lift-rope" }, "tour-controls-the-mill");
});

test("stage refusals, rear wind and storm warnings remain readable after a command returns", async () => {
  const calm = new WorkerMill({ mode: "miller" }, await wind(0));
  assert.ok(calm.control({ type: "next-sail" }).accepted);
  const busy = calm.control({ type: "next-sail" });
  assert.equal(millerRefusal({ type: "next-sail" }, busy, calm.mill.snapshot()), "already-indexing");
  calm.mill.advance(5);
  assert.ok(millerWarnings({ mill: calm.mill.snapshot(), tour: null }).includes("no-forward-travel"));

  const gust = new WorkerMill({ mode: "miller" }, await wind(14));
  const rejected = gust.control({ type: "next-sail" });
  assert.equal(rejected.reason, "too-strong");
  assert.equal(millerRefusal({ type: "next-sail" }, rejected, gust.mill.snapshot()), "too-strong");

  const rear = new WorkerMill({ mode: "miller", mill: { headingDeg: 90 } }, await wind(7, 270));
  assert.ok(millerWarnings({ mill: rear.mill.snapshot(), tour: null }).includes("wind-from-behind"));
  const storm = new WorkerMill({ mode: "tour" }, await wind(19));
  const stormFrame = storm.frame(0, true, { computeMs: 0, simulatedS: 0, droppedWallS: 0 });
  assert.ok(millerWarnings(stormFrame).includes("storm"));

  const winding = new WorkerMill({ mode: "miller" }, await wind(0));
  winding.control({ type: "wind-cap", direction: 1, effort: 1 });
  for (let i = 0; i < 90 && winding.mill.snapshot().winding.phase === "hauling"; i++) winding.mill.advance(1);
  assert.ok(millerWarnings({ mill: winding.mill.snapshot(), tour: null }).includes("rehook"));
  for (const key of Object.keys(millerMessages) as MillerMessageKey[]) checkMessage(key);
});

test("the worker's superseded weather refusal has localized advice", async () => {
  const replies: Reply[] = [];
  const host = workerHost(reply => replies.push(reply));
  try {
    await host.receive({ id: 0, command: { type: "init", options: { paused: true, weather: { mode: "manual" } } } });
    const command = { type: "weather", weather: { mode: "manual" } } as const;
    await Promise.all([host.receive({ id: 1, command }), host.receive({ id: 2, command })]);
    const first = replies.find(r => r.type === "ack" && r.id === 1);
    assert.ok(first?.type === "ack");
    assert.equal(first.result.reason, "superseded-weather");
    checkMessage(first.result.reason);
  } finally { host.dispose(); }
});

test("the miller sheet names each pair by where it really is (the 1 Dec swap: the open chalk pair is south)", () => {
  assert.equal(openSide, "s");
  assert.equal(millerPairs[openSide].en, "Open chalk stones");
  assert.equal(millerPairs[redSide].en, "Red Room pigment stones");
  assert.equal(millerPairs.s.nl, "Open koppel krijtstenen");
  assert.equal(millerPairs.n.nl, "Pigmentstenen in de Rode Kamer");
});

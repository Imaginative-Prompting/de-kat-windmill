import assert from "node:assert/strict";
import test from "node:test";
import { FULL_LOADER_KEYS, openingHTML, takesOpening } from "./opening-html.mjs";

// A visit to `search` as the shipped page's own inline script sees it: which track it asks the opening packet for.
function visit(search, coarse = true) {
  const html = openingHTML("<html><head></head></html>", "model", { water: { url: "water.bin" }, dyke: { url: "dyke.bin" } });
  const data = html.match(/id="opening-routes">([\s\S]*?)<\/script>/)[1];
  const code = html.match(/<script data-mill-openings>([\s\S]*?)<\/script>/)[1];
  const window = {}, asked = [];
  new Function("window", "document", "location", "matchMedia", "fetch", code)(
    window, { getElementById: () => ({ textContent: data }) }, { search },
    () => ({ matches: coarse }), (url) => { asked.push(url); return new Promise(() => {}); });
  return window.__millPacket ? { track: window.__millPacket.track, asked } : null;
}

test("a share's or an advert's tags keep the fast opening", () => {
  for (const search of ["?fbclid=IwAR0abc", "?utm_source=youtube&utm_medium=social&utm_campaign=windmill", "?si=1a2b&track=dyke", "?not-invented-yet=1"]) {
    assert.ok(visit(search), search);
  }
});

test("a visitor's sky, time and wind keep the fast opening, on the track they asked for", () => {
  for (const search of [
    "", "?sky=night", "?sky=live", "?sky=rain&date=2026-06-21&time=21:30", "?sky=cloudy&toward=storm&mix=0.5",
    "?weather=filmed&sky=filmed&time=12:20&windtime=12:20&sound=off", "?weather=set&speed=7&from=225&steady", "?rpm=12&sim=off",
  ]) assert.equal(visit(search)?.track, "water", search);
  assert.deepEqual(visit("?track=dyke&sky=night"), { track: "dyke", asked: ["dyke.bin"] });
});

test("the checks' and developers' switches still take the full loader", () => {
  for (const key of FULL_LOADER_KEYS) {
    assert.equal(visit(`?${key}=off`), null, key);
    assert.equal(visit(`?track=dyke&sky=night&${key}`), null, key);
  }
  assert.equal(visit("?sky=hdri"), null);
  assert.equal(visit("", false), null, "a mouse takes the full loader");
});

test("the page's copy of the rule is the tested one", () => {
  for (const search of ["", "?tex=2k", "?fbclid=1", "?sky=hdri", "?water=flat&utm_source=x"]) {
    assert.equal(!!visit(search), takesOpening(search), search);
  }
});

import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { test } from "node:test";
import { colourDiametersM, materials, powderColour } from "../sim/grind/materials.ts";
import type { MaterialId } from "../sim/grind/materials.ts";
import { materialContent } from "./materials.ts";

const root = new URL("../../../", import.meta.url);
const cards = Object.values(materialContent);
const read = (file: string) => readFileSync(new URL(file, root), "utf8");
const plain = (text: string) => text.replaceAll("**", "").replace(/\s+/g, " ").trim();

test("each selectable grind material has a complete bilingual card and its documented context", () => {
  assert.deepEqual(Object.keys(materialContent).sort(), Object.keys(materials).sort());
  for (const card of cards) {
    assert.equal(materialContent[card.id], card);
    assert.equal(card.en, materials[card.id].label);
    assert.equal(card.context, materials[card.id].origin);
    for (const field of ["nl", "what", "provenance", "millUse", "handling", "colourChange"] as const) {
      assert.ok(card[field].trim(), `${card.id}: missing ${field}`);
    }
  }
  assert.deepEqual(cards.filter(c => c.context === "display").map(c => c.id).sort(), ["lapis-lazuli", "malachite"]);
});

// These dry colours were reviewed alongside the written descriptions. Recheck the wording if a curve changes.
const reviewedColours = {
  chalk: "cac1a8 e7e1cf f5f3ea",
  "yellow-ochre": "885821 c18933 d9ab54",
  "red-ochre": "6e3023 a3442c be6245",
  "raw-umber": "403327 634e37 816b50",
  "burnt-sienna": "693021 a14b2d c06c48",
  "tile-red": "763828 a8573e c98264",
  logwood: "45282a 6b4141 8e625b",
  brazilwood: "6f3423 9c4a2e b86d4a",
  cochineal: "443133 6e3644 934c58",
  "lapis-lazuli": "263478 364da6 999eba",
  malachite: "1e593f 318863 97c0a2",
} satisfies Record<MaterialId, string>;

test("the colours described on each card match the dry grind curve at all three grain sizes", () => {
  for (const { id, colour } of cards) {
    assert.equal(colour.confidence, "estimated", id);
    assert.deepEqual(colour.samples.map(s => s.diameterM), colourDiametersM, id);
    assert.deepEqual(colour.samples.map(s => s.rgb), colourDiametersM.map(d => powderColour(materials[id].colour, d)), id);
    const hex = colour.samples.map(s => Buffer.from(s.rgb).toString("hex"));
    assert.deepEqual(hex, reviewedColours[id].split(" "), `${id}: review the colour description against these swatches`);
  }
});

test("every card quotes the mill research in section 5 and links its operator source", () => {
  const section = read("docs/research.md").match(/^## 5\. What it grinds, and how\n([\s\S]*?)^## 6\./m);
  assert.ok(section);
  const text = plain(section[1]);
  for (const { id, sources } of cards) {
    assert.equal(sources.research.file, "docs/research.md");
    assert.ok(sources.research.quote && text.includes(sources.research.quote), id);
    assert.ok(sources.operator.quote && sources.operator.url, id);
    const page = new URL(sources.operator.url);
    assert.equal(page.hostname, "www.verfmolendekat.com");
    const match = page.pathname.match(/^\/en\/the-paintmill\/(dyes|the-mill|the-miller)\/$/);
    assert.ok(match, id);
    assert.equal(sources.operator.file, `local/sources/verfmolendekat/the-paintmill_${match[1]}.txt`);
  }
});

const hasOperatorCache = existsSync(new URL("local/sources/verfmolendekat/", root));
test("the operator quotations match the cached pages verbatim", {
  skip: hasOperatorCache ? false : "local operator snapshots are outside git",
}, () => {
  for (const { id, sources } of cards) {
    const { file, quote } = sources.operator;
    assert.ok(plain(read(file)).includes(quote), `${id}: ${file}`);
  }
});

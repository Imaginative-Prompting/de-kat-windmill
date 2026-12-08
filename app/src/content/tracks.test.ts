import assert from "node:assert/strict";
import { test } from "node:test";
import { standinMill } from "../model/mill.ts";
import { buildTracks } from "../tour/tracks.ts";
import { parts } from "./parts.ts";
import { trackCaptions } from "./tracks.ts";

const tracks = buildTracks(standinMill());

test("every camera track has a bilingual caption and highlights named mill parts", () => {
  assert.deepEqual(Object.keys(trackCaptions).sort(), tracks.map(t => t.id).sort());
  for (const { id, section } of tracks) {
    const caption = trackCaptions[id];
    assert.equal(caption.section, section, id);
    for (const lang of ["en", "nl"] as const) {
      const { title, text } = caption[lang];
      assert.ok(title.trim() && text.trim(), `${id}: ${lang}`);
      const sentences = [...new Intl.Segmenter(lang, { granularity: "sentence" }).segment(text)];
      assert.ok(sentences.length >= 1 && sentences.length <= 2, `${id}: ${lang} caption length`);
    }
    assert.ok(caption.partIds.length > 0, id);
    assert.equal(new Set(caption.partIds).size, caption.partIds.length, id);
    for (const partId of caption.partIds) assert.ok(Object.hasOwn(parts, partId), `${id}: unknown part ${partId}`);
  }
});

test("both languages explain visitor access on the special and air tracks", () => {
  for (const { id, section } of tracks) {
    if (section !== "special" && section !== "air") continue;
    assert.match(trackCaptions[id].en.text, /visitors cannot/i, id);
    assert.match(trackCaptions[id].nl.text, /bezoekers[^.!?]*\bniet\b/i, id);
  }
});

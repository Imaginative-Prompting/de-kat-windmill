// node --test src/ui/selection.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import {
  isBackdropPart,
  partPitchNudgeRad,
  resolvePartTap,
  resolveSheetSnap,
  sheetHeights,
  sheetViewOffsetPx,
} from "./selection.ts";

test("resolvePartTap: selects any part when closed; dismisses on same part, empty space, or backdrop when open", () => {
  // Closed -> selects mechanism or backdrop normally.
  assert.deepEqual(resolvePartTap(null, null), { action: "none" });
  assert.deepEqual(resolvePartTap(null, "runner-s-1"), { action: "select", id: "runner-s-1" });
  assert.deepEqual(resolvePartTap(null, "base"), { action: "select", id: "base" });
  assert.deepEqual(resolvePartTap(null, "floor-0"), { action: "select", id: "floor-0" });

  // Open -> tap same part toggles off.
  assert.deepEqual(resolvePartTap("runner-s-1", "runner-s-1"), { action: "dismiss" });
  // Open -> tap empty space (null) dismisses.
  assert.deepEqual(resolvePartTap("runner-s-1", null), { action: "dismiss" });
  // Open -> tap wall/floor/water/skyline backdrop dismisses instead of jumping to "Timber base".
  for (const bg of ["base", "floor-0", "floor-1", "shed", "water", "ground", "skyline-backdrop"]) {
    assert.equal(isBackdropPart(bg), true);
    assert.deepEqual(resolvePartTap("runner-s-1", bg), { action: "dismiss" });
  }
  // Open -> tap a distinct focal mechanism switches directly to it.
  assert.deepEqual(resolvePartTap("lantern", "stone-wheel-n"), { action: "select", id: "stone-wheel-n" });
  assert.deepEqual(resolvePartTap("runner-s-1", "bed-s"), { action: "select", id: "bed-s" });
});

test("sheetHeights & sheetViewOffsetPx: caps default mobile sheet at ~34%, expanded at ~58%, desktop offset 0", () => {
  const h = sheetHeights(844); // iPhone portrait
  assert.ok(h.peekPx >= 260 && h.peekPx <= 300, `peekPx=${h.peekPx}`);
  assert.ok(h.expandedPx >= 470 && h.expandedPx <= 510, `expandedPx=${h.expandedPx}`);
  const off = sheetViewOffsetPx(h.peekPx, 844, true);
  assert.ok(Math.abs(off - h.peekPx * 0.5) < 1, `offset=${off}`);
  // Expanded offset is gently capped at 26% viewport height.
  const offExp = sheetViewOffsetPx(h.expandedPx, 844, true);
  assert.ok(offExp <= 844 * 0.26 + 1e-6 && offExp > off);
  // Desktop side drawer never shifts vertical camera offset.
  assert.equal(sheetViewOffsetPx(h.peekPx, 900, false), 0);
});

test("resolveSheetSnap: drag up expands, drag/flick down dismisses, mid settles cleanly", () => {
  const h = sheetHeights(844); // peek ~287, expanded ~490
  assert.equal(resolveSheetSnap(h.peekPx - 80, 0, h), "closed");
  assert.equal(resolveSheetSnap(h.peekPx - 10, 0.7, h), "closed");
  assert.equal(resolveSheetSnap(h.peekPx + 20, -0.7, h), "expanded");
  assert.equal(resolveSheetSnap(h.expandedPx - 40, 0, h), "expanded");
  assert.equal(resolveSheetSnap(h.peekPx + 30, 0, h), "peek");
});

test("partPitchNudgeRad: zero when part already clears sheet; gentle downward pitch when part is buried low", () => {
  const h = sheetHeights(844);
  const off = sheetViewOffsetPx(h.peekPx, 844, true);
  // Part at y=380 moves up to ~236 after offset -> comfortably inside [104, 529] -> no pitch nudge needed.
  assert.equal(partPitchNudgeRad(380, 844, h.peekPx, off, 70), 0);
  // Part near bottom at y=720 moves only to ~576 (behind the 287px sheet top at y=557) -> negative pitch nudge raises it!
  const nudge = partPitchNudgeRad(720, 844, h.peekPx, off, 70);
  assert.ok(nudge < -0.1 && nudge >= -0.42, `nudge=${nudge}`);
});

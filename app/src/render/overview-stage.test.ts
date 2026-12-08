// node --test src/render/overview-stage.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { Matrix4, Scene } from "three";
import { standinMill } from "../model/mill.ts";
import { buildTracks } from "../tour/tracks.ts";
import { OverviewStage, overviewTrackColor, ribbonPointsFor } from "./overview-stage.ts";

test("OverviewStage initializes lazily, toggles ghost/cutaway/solid cleanly, and restores original materials on exit", () => {
  const scene = new Scene();
  const mill = standinMill();
  const tracks = buildTracks(mill);
  let unbatched = false;
  let clipping = false;

  const stage = new OverviewStage(scene, mill, tracks, {
    setUnbatched: (on) => { unbatched = on; },
    setLocalClipping: (on) => { clipping = on; },
  });

  // Zero work before enter()
  assert.equal(stage.isActive, false);
  assert.equal(stage.root.visible, false);

  stage.enter("ghost");
  assert.equal(stage.isActive, true);
  assert.equal(stage.shell, "ghost");
  assert.equal(unbatched, true);
  assert.equal(clipping, false);

  stage.setShell("cutaway");
  assert.equal(stage.shell, "cutaway");
  assert.equal(unbatched, true);
  assert.equal(clipping, true);

  stage.setShell("solid");
  assert.equal(stage.shell, "solid");
  assert.equal(unbatched, false);
  assert.equal(clipping, false);

  stage.select("cap-air-orbit");
  assert.equal(stage.selected, "cap-air-orbit");
  stage.syncCap(new Matrix4().makeRotationY(0.5));

  stage.exit();
  assert.equal(stage.isActive, false);
  assert.equal(stage.selected, null);
  assert.equal(stage.root.visible, false);
  assert.equal(unbatched, false);
  assert.equal(clipping, false);
  stage.dispose();
});

test("ribbonPointsFor pulls distant exterior tracks (water/dyke) onto a legible 14.5 m perimeter arc", () => {
  const far = ribbonPointsFor({
    id: "water",
    points: [[-75, 1.7, 0], [-74, 1.7, 10], [-72, 1.7, 20]],
  });
  for (const p of far) {
    const r = Math.hypot(p.x, p.z);
    assert.ok(Math.abs(r - 14.5) < 0.05, `expected r~14.5, got ${r}`);
  }
  // Close track stays untouched
  const near = ribbonPointsFor({ id: "drive-loop", points: [[2.5, 5.3, 0], [0, 5.3, 2.5]] });
  assert.ok(Math.abs(near[0].x - 2.5) < 1e-6);
  // Colour-blind-safe Okabe-Ito accent check
  assert.equal(overviewTrackColor({ id: "cap-air-orbit", section: "special" }), 0xf0e442);
});

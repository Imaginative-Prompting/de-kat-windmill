// node --test src/tour/fence.test.ts : the gate's horizontal footprint distance, found from the model by its node name.
import { test } from "node:test";
import assert from "node:assert/strict";
import { BoxGeometry, Group, Mesh, Vector3 } from "three";
import { GATE_CLEAR_M, fencedTracks, footprintDistance, gateFences, gatePoints } from "./fence.ts";
import type { Track } from "./types.ts";

// the model's gate: a radial panel at azimuth 137.1° from r 4.32 to 8.03 m, 0.06 m thick, z 7.16..8.06 (glTF y).
const AZ = (137.1 * Math.PI) / 180;
function gate(): Group {
  const root = new Group(), stage = new Group(), g = new Group();
  stage.userData.name = "part:stage"; g.userData.name = "stage-gate";
  const panel = new Mesh(new BoxGeometry(3.71, 0.9, 0.06));
  panel.position.set(Math.cos(AZ) * 6.175, 7.61, -Math.sin(AZ) * 6.175);
  panel.rotation.y = AZ;
  g.add(panel); stage.add(g); root.add(stage);
  return root;
}
const at = (r: number, azDeg: number, y = 8.7) => new Vector3(Math.cos((azDeg * Math.PI) / 180) * r, y, -Math.sin((azDeg * Math.PI) / 180) * r);

test("found by its node name; its footprint's distance is horizontal (the eye above its top rail is still at the gate)", () => {
  const pts = gatePoints(gate());
  assert.ok(pts && pts.length >= 8);
  const d = footprintDistance(pts!);
  // Over the panel, at the stage eye (0.6 m above its top rail): inside its footprint, so negative.
  assert.ok(d(at(6, 137.1)) < 0, `${d(at(6, 137.1))}`);
  // Beside it, across the radial line: the perpendicular distance less the half thickness.
  const side = at(6, 137.1).add(new Vector3(Math.sin(AZ), 0, Math.cos(AZ)).multiplyScalar(0.5));
  assert.ok(Math.abs(d(side) - 0.47) < 0.01, `${d(side)}`);
  // Past its outer end along the radial line: the distance from that end.
  assert.ok(Math.abs(d(at(8.53, 137.1)) - 0.5) < 0.02, `${d(at(8.53, 137.1))}`);
});

test("a model without the gate has no fence; with it, every stage path is fenced and nothing else", () => {
  const tracks = [
    { id: "stage-ring", section: "stage", kind: "path" }, { id: "tail", section: "stage", kind: "path" },
    { id: "cap-orbit", section: "special", kind: "loop" }, { id: "water", section: "outside", kind: "path" },
  ] as unknown as Track[];
  assert.deepEqual(gateFences(new Group(), tracks), []);
  const f = gateFences(gate(), tracks);
  assert.deepEqual(f.map((x) => x.track), ["stage-ring", "tail"]);
  assert.ok(f.every((x) => x.clearM === GATE_CLEAR_M));
  assert.deepEqual(fencedTracks(tracks).map((t) => t.id), ["stage-ring", "tail"]);
});

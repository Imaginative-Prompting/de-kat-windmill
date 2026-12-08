// node --test src/tour/outside-track.test.ts : the outside path round a closed room (the Red Room's track since 1 Dec)
// on a made-up room: two walls with a window each, round a corner, one solid wall, the fourth side closed by the base.
import { test } from "node:test";
import assert from "node:assert/strict";
import { Box3, BoxGeometry, Group, Mesh, MeshBasicMaterial, Ray, Vector3 } from "three";
import { Fitter } from "./tracks.ts";

// The subject at the origin, its bed top 0.82 m up; the room's frame: a along +x (facing), b along up × a = -z.
const C = new Vector3(0, 0.8, 0), H = 2.6, T = 0.1;
const boxes: Box3[] = [];
const room = new Group();
/** A wall piece from (x0, z0) to (x1, z1) on the ground, y0..y1 high. */
function piece(x0: number, x1: number, z0: number, z1: number, y0: number, y1: number) {
  const b = new Box3(new Vector3(Math.min(x0, x1), y0, Math.min(z0, z1)), new Vector3(Math.max(x0, x1), y1, Math.max(z0, z1)));
  boxes.push(b);
  const s = b.getSize(new Vector3()), m = new Mesh(new BoxGeometry(s.x, s.y, s.z), new MeshBasicMaterial());
  m.position.copy(b.getCenter(new Vector3()));
  room.add(m);
}
// Wall at x = -1.5 (side -a): a window z -0.4..0.8 (b -0.8..0.4), sill 0.9, head 2.1.
piece(-1.5, -1.5 + T, -1.5, -0.4, 0, H); piece(-1.5, -1.5 + T, 0.8, 1.5, 0, H);
piece(-1.5, -1.5 + T, -0.4, 0.8, 0, 0.9); piece(-1.5, -1.5 + T, -0.4, 0.8, 2.1, H);
// Wall at z = +1.5 (side -b): a window x -1.0..0.0, sill 0.9, head 2.1.
piece(-1.5, -1.0, 1.5 - T, 1.5, 0, H); piece(0, 1.5, 1.5 - T, 1.5, 0, H);
piece(-1.0, 0, 1.5 - T, 1.5, 0, 0.9); piece(-1.0, 0, 1.5 - T, 1.5, 2.1, H);
// Wall at z = -1.5 (side +b): solid.
piece(-1.5, 1.5, -1.5, -1.5 + T, 0, H);
room.updateMatrixWorld(true);

const roomAt = (p: Vector3, need: number) => boxes.every((b) => b.distanceToPoint(p) >= need);
const inside = (p: Vector3) => p.x < 1.4; // the fourth side (+a) closes against the base
const bed: Vector3[] = [];
for (let i = 0; i < 8; i++) for (const r of [0.45, 0.7, 0.95]) bed.push(new Vector3(r * Math.cos((i / 8) * 2 * Math.PI), 0.82, r * Math.sin((i / 8) * 2 * Math.PI)));
const seen = (eye: Vector3) => bed.filter((q) => {
  const d = q.clone().sub(eye), L = d.length(), ray = new Ray(eye, d.normalize()), hit = new Vector3();
  return boxes.every((b) => !ray.intersectBox(b, hit) || hit.distanceTo(eye) > L);
}).length;

const spec = { room, centre: C, facing: new Vector3(1, 0, 0), measureY: 0.7, standOff: [0.35, 0.55, 0.9] as [number, number, number],
  y: [1.6, 1.75, 1.9] as [number, number, number], need: 0.3, inside, sees: seen, minSeen: 4, maxBlind: 1.2, step: 0.25 };

test("the outside path walks both windowed walls round their corner, never the solid one", () => {
  const t = new Fitter(roomAt).outsideTrack(spec);
  const pts = t.points.map((p) => new Vector3(...p));
  assert.equal(t.kind, "path");
  assert.ok(pts.length >= 8, `${pts.length} points`);
  for (const p of pts) {
    assert.ok(roomAt(p, 0.3), `room at ${p.toArray()}`);
    assert.ok(inside(p));
    assert.ok(p.y >= 1.6 - 1e-6 && p.y <= 1.9 + 1e-6);
  }
  // Along the -a wall (its window) and the -b wall (its window, round the corner), at a visitor's stand-off.
  assert.ok(pts.some((p) => p.x < -1.5 - 0.3 && Math.abs(p.z) < 0.5), "passes the -a wall's window");
  assert.ok(pts.some((p) => p.z > 1.5 + 0.3 && p.x > -1.0 && p.x < 0), "passes the -b wall's window");
  assert.ok(!pts.some((p) => p.z < -1.5), "never along the solid wall");
  // Its ends look in; nowhere does it walk more than maxBlind without seeing in.
  assert.ok(seen(pts[0]) >= 4 && seen(pts.at(-1)!) >= 4, `ends see ${seen(pts[0])}, ${seen(pts.at(-1)!)}`);
  let blind = 0;
  for (let i = 1; i < pts.length; i++) {
    blind = seen(pts[i]) >= 4 ? 0 : blind + pts[i].distanceTo(pts[i - 1]);
    assert.ok(blind <= 1.2 + 1e-6, `blind for ${blind.toFixed(2)} m at ${i}`);
  }
});

test("with the blind stretch allowed shorter than the corner, the path keeps one wall", () => {
  const t = new Fitter(roomAt).outsideTrack({ ...spec, maxBlind: 0.05 });
  const pts = t.points.map((p) => new Vector3(...p));
  const onA = pts.some((p) => p.x < -1.8), onB = pts.some((p) => p.z > 1.8 && p.x > -1.5);
  assert.ok(pts.length >= 2 && onA !== onB, `${pts.length} points, -a ${onA}, -b ${onB}`);
});

test("no room's meshes, no path", () => {
  assert.equal(new Fitter(roomAt).outsideTrack({ ...spec, room: new Group() }).points.length, 0);
});

test("away: the side facing a gap nobody walks is never used; the path keeps to the other window", () => {
  // The -a wall (x = -1.5) faces the gap: away = -x.
  const t = new Fitter(roomAt).outsideTrack({ ...spec, away: new Vector3(-1, 0, 0) });
  const pts = t.points.map((p) => new Vector3(...p));
  assert.ok(pts.length >= 2, `${pts.length} points`);
  assert.ok(!pts.some((p) => p.x < -1.5 - 0.2 && p.z < 1.5), "no spot along the -a wall");
  assert.ok(pts.some((p) => p.z > 1.8 && p.x > -1.0 && p.x < 0), "still along the -b wall's window");
});

test("lead: the stance joins the nearer end, and the path starts there", () => {
  const at = new Vector3(-2.2, 1.75, 2.2); // off the corner between the two windowed walls
  const t = new Fitter(roomAt).outsideTrack({ ...spec, away: new Vector3(-1, 0, 0), lead: { at, look: new Vector3(-2.2, 1.5, -1) } });
  assert.ok(t.lead === 0 || t.lead === t.points.length - 1, `lead ${t.lead}`);
  assert.deepEqual(new Vector3(...t.points[t.lead!]).toArray().map((v) => +v.toFixed(3)), at.toArray());
  // A stance without a visitor's room is left out (the path stands as fitted).
  const none = new Fitter(roomAt).outsideTrack({ ...spec, away: new Vector3(-1, 0, 0), lead: { at: new Vector3(-1.45, 1.75, 0), look: at } });
  assert.equal(none.lead, undefined);
});

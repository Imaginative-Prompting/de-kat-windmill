// node --test src/render/stream-plan.test.ts : which materials a track sees and needs sharp, and the streaming order.
import { test } from "node:test";
import assert from "node:assert/strict";
import { BoxGeometry, CylinderGeometry, Frustum, Group, Matrix4, Mesh, PerspectiveCamera, PlaneGeometry, Vector3 } from "three";
import { StreamPlanner, firstViewSlots, streamOrder } from "./stream-plan.ts";

/** A wall (inside material behind outside material, 5 cm apart, like the shed) and a far roof. */
function scene() {
  const root = new Group();
  const outside = new Mesh(new BoxGeometry(4, 3, 0.02)); outside.position.set(0, 1.5, 0);
  const inside = new Mesh(new BoxGeometry(4, 3, 0.02)); inside.position.set(0, 1.5, -0.05);
  const roof = new Mesh(new PlaneGeometry(10, 10)); roof.rotation.x = -Math.PI / 2; roof.position.set(0, 0, -40);
  root.add(outside, inside, roof);
  root.updateMatrixWorld(true);
  const slots = [
    { key: "outside", meshes: [outside], tileM: 2 },
    { key: "inside", meshes: [inside], tileM: 2 },
    { key: "roof", meshes: [roof], tileM: 2 },
  ];
  return { planner: new StreamPlanner(slots, [outside, inside, roof]), slots };
}

test("a material hidden 5 cm behind another is unseen; what's seen needs fpx × tile / distance texels", () => {
  const { planner } = scene();
  const need = planner.scoreNow([{ position: new Vector3(0, 1.5, 5), fpx: 1000 }]);
  assert.equal(need.get("inside"), 0);
  // Its points spread over the wall: the nearest is between its corner (5.58 m) and its middle (4.98 m) off.
  const n = need.get("outside")!;
  assert.ok(n >= 2000 / Math.hypot(2, 1.5, 4.99) - 1 && n <= 2000 / 4.97, String(n));
  // From high above the wall, the roof 40 m off: ~50 px per repeat.
  const above = planner.scoreNow([{ position: new Vector3(0, 6, 5), fpx: 1000 }]);
  assert.ok(above.get("roof")! > 0 && above.get("roof")! < 80, String(above.get("roof")));
});

test("an eye with a frustum shares only what is in its frame (the first view: the opening frame)", () => {
  const { planner } = scene();
  const at = new Vector3(0, 1.5, 5);
  const cam = new PerspectiveCamera(40, 0.5, 0.05, 100);
  cam.position.copy(at);
  const frustum = (look: Vector3) => {
    cam.lookAt(look); cam.updateMatrixWorld(true);
    return new Frustum().setFromProjectionMatrix(new Matrix4().multiplyMatrices(cam.projectionMatrix, cam.matrixWorldInverse));
  };
  const all = ["outside", "inside", "roof"];
  // No frustum: the wall in front is seen whichever way the eye faces.
  assert.ok(planner.sharesNow([{ position: at, fpx: 1000 }], all).get("outside")! > 0.9);
  // Facing it: seen. Facing away: not in the frame, so none of it is.
  assert.ok(planner.sharesNow([{ position: at, fpx: 1000, frustum: frustum(new Vector3(0, 1.5, 0)) }], all).get("outside")! > 0.3);
  assert.equal(planner.sharesNow([{ position: at, fpx: 1000, frustum: frustum(new Vector3(0, 1.5, 10)) }], all).get("outside"), 0);
});

test("the first view waits only for what its preview can't show", () => {
  const plan = new Map([["near", 600], ["far", 70], ["unseen", 0], ["no-preview", 40]]);
  const preview = (k: string) => (k === "no-preview" ? 0 : 128);
  assert.deepEqual(firstViewSlots(plan, preview).sort(), ["near", "no-preview"]);
});

test("order: this track's most demanding first, then the nearest other track's, without repeats", () => {
  const plans = new Map([
    ["here", new Map([["a", 100], ["b", 900], ["z", 0]])],
    ["far", new Map([["c", 500], ["a", 999]])],
    ["near", new Map([["d", 50], ["b", 10]])],
  ]);
  const centres = new Map([["here", new Vector3(0, 0, 0)], ["near", new Vector3(5, 0, 0)], ["far", new Vector3(50, 0, 0)]]);
  assert.deepEqual(streamOrder("here", plans, centres), { order: ["b", "a", "d", "c"], current: 2 });
  // From "far", "near" (45 m) is nearer than "here" (50 m).
  assert.deepEqual(streamOrder("far", plans, centres), { order: ["a", "c", "d", "b"], current: 2 });
  // The likeliest next tracks come before the nearest (release 8): from "here", "far" first though "near" is nearer.
  assert.deepEqual(streamOrder("here", plans, centres, ["far", "here"]), { order: ["b", "a", "c", "d"], current: 2 });
});

test("a long shaft seen only in its middle is seen (its vertices are all at its hidden ends)", () => {
  const root = new Group();
  const shaft = new Mesh(new CylinderGeometry(0.2, 0.2, 20, 8, 1));
  const above = new Mesh(new BoxGeometry(10, 8, 0.1)); above.position.set(0, 6, 2);
  const below = new Mesh(new BoxGeometry(10, 8, 0.1)); below.position.set(0, -6, 2);
  root.add(shaft, above, below);
  root.updateMatrixWorld(true);
  const planner = new StreamPlanner([{ key: "shaft", meshes: [shaft], tileM: 1 }], [shaft, above, below]);
  const need = planner.scoreNow([{ position: new Vector3(0, 0, 6), fpx: 1000 }]).get("shaft")!;
  assert.ok(need > 100, String(need));
});

test("a planner step is at most RAYS_PER_STEP rays (a slice ends between steps), and the plan is the same however it's cut", async () => {
  const { RAYS_PER_STEP } = await import("./stream-plan.ts");
  const { planner } = scene();
  // Nearer and nearer (each eye needs more than the last, so none is skipped): plenty of rays.
  const eyes = Array.from({ length: 60 }, (_, i) => ({ position: new Vector3(0, 1.5, 40 - i * 0.6), fpx: 1000 }));
  let rays = 0, most = 0, now = 0;
  const cast = (planner as unknown as { ray: { intersectObjects: (...a: unknown[]) => unknown[] } }).ray;
  const orig = cast.intersectObjects.bind(cast);
  cast.intersectObjects = (...a: unknown[]) => { rays++; now++; return orig(...a); };
  const g = planner.scores(eyes);
  let r = g.next();
  while (!r.done) { most = Math.max(most, now); now = 0; r = g.next(); }
  most = Math.max(most, now);
  assert.ok(rays > RAYS_PER_STEP * 2, `${rays} rays`);
  assert.ok(most <= RAYS_PER_STEP, `a step cast ${most} rays`);
  cast.intersectObjects = orig;
  assert.deepEqual([...r.value], [...planner.scoreNow(eyes)]);
});

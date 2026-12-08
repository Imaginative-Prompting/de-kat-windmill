// node --test src/tour/free-camera.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { Matrix4, PerspectiveCamera, Quaternion, Vector3 } from "three";
import { FreeCamera } from "./free-camera.ts";
import type { FreeCollider } from "./free-camera.ts";
import { CameraController, makeFreeMode, makeTourMode } from "./camera-controller.ts";
import type { CameraModeHandler } from "./camera-controller.ts";
import { TourCamera } from "./tour-camera.ts";
import type { Track } from "./types.ts";

/** Analytic box-room collider: solid walls at x=±W, z=±W, floor y=0, ceiling y=H, plus optional movable obstacle sphere. */
function makeBoxRoom(halfW: number, height: number, obstacle?: { center: Vector3; radius: number }): FreeCollider {
  const planes = [
    { n: new Vector3(-1, 0, 0), d: halfW },  // +X wall at x = halfW (normal points inward -X)
    { n: new Vector3(1, 0, 0), d: halfW },   // -X wall at x = -halfW
    { n: new Vector3(0, 0, -1), d: halfW },  // +Z wall at z = halfW
    { n: new Vector3(0, 0, 1), d: halfW },   // -Z wall at z = -halfW
    { n: new Vector3(0, 1, 0), d: 0 },       // floor at y = 0
    { n: new Vector3(0, -1, 0), d: height }, // ceiling at y = height
  ];
  return {
    nearestSolid(p, max) {
      let bestDist = max;
      let bestPoint: Vector3 | null = null;
      let bestNormal: Vector3 | null = null;
      for (const pl of planes) {
        const dist = p.dot(pl.n) + pl.d;
        if (dist < bestDist) {
          bestDist = Math.max(0, dist);
          bestPoint = p.clone().addScaledVector(pl.n, -dist);
          bestNormal = pl.n.clone();
        }
      }
      if (obstacle) {
        const diff = p.clone().sub(obstacle.center);
        const len = diff.length();
        const dist = len - obstacle.radius;
        if (dist < bestDist) {
          bestDist = Math.max(0, dist);
          const n = len > 1e-6 ? diff.divideScalar(len) : new Vector3(1, 0, 0);
          bestPoint = obstacle.center.clone().addScaledVector(n, obstacle.radius);
          bestNormal = n;
        }
      }
      return bestPoint && bestNormal ? { distance: bestDist, point: bestPoint, normal: bestNormal } : null;
    },
    hit(p, dir, far) {
      let best = Infinity;
      for (const pl of planes) {
        const denom = dir.dot(pl.n);
        if (denom >= -1e-6) continue;
        const t = -(p.dot(pl.n) + pl.d) / denom;
        if (t >= 0 && t <= far && t < best) best = t;
      }
      if (obstacle) {
        const oc = p.clone().sub(obstacle.center);
        const b = oc.dot(dir);
        const c = oc.lengthSq() - obstacle.radius * obstacle.radius;
        const disc = b * b - c;
        if (disc >= 0) {
          const t = -b - Math.sqrt(disc);
          if (t >= 0 && t <= far && t < best) best = t;
        }
      }
      return best;
    },
    floors(p) {
      return { below: 0, above: p.y < height ? height : null };
    },
  };
}

test("freecam: cannot pass through walls, floor, or ceiling and slides smoothly along walls", () => {
  const room = makeBoxRoom(2.0, 3.0);
  const free = new FreeCamera(room);
  free.placeAt(new Vector3(0, 1.5, 0), new Quaternion(), 65);
  // Fly straight toward -Z wall (forward at yaw=0) at high speed.
  free.speed = 6;
  free.move.set(1, 0, 0);
  for (let i = 0; i < 120; i++) free.update(1 / 60);
  assert.ok(free.position.z >= -2.0 + free.radius - 0.02, `clipped -Z wall: z=${free.position.z}`);
  assert.ok(free.collision.strength > 0.1, "recorded collision feedback");

  // Diagonal input (forward + right) slides smoothly along the -Z wall (+X increases while z stays clear).
  const x0 = free.position.x;
  free.move.set(1, 1, 0);
  for (let i = 0; i < 45; i++) free.update(1 / 60);
  assert.ok(free.position.x > x0 + 0.6, `did not slide along wall: ${x0} → ${free.position.x}`);
  assert.ok(free.position.z >= -2.0 + free.radius - 0.02, `clipped while sliding: z=${free.position.z}`);

  // Vertical nudge upward cannot pierce the ceiling at y=3.0.
  free.move.set(0, 0, 0);
  for (let i = 0; i < 40; i++) free.nudgeVertical(0.25);
  assert.ok(free.position.y <= 3.0 - free.radius + 0.02, `clipped ceiling: y=${free.position.y}`);
});

test("freecam: through the opened mill nothing stops it but the ground; closed again, the walls do", () => {
  const free = new FreeCamera(makeBoxRoom(3, 4));
  free.placeAt(new Vector3(0, 1.6, 0), new Quaternion(), 70);
  free.open = true;
  free.move.set(1, 0, 0); // forward is −z
  for (let i = 0; i < 120; i++) free.update(1 / 60);
  assert.ok(free.position.z < -8, `through the wall and on, at three times the pace: ${free.position.z}`);
  free.move.set(0, 0, -1);
  for (let i = 0; i < 240; i++) free.update(1 / 60);
  assert.ok(free.position.y >= 0.35 - 1e-9, `never under the ground: ${free.position.y}`);
  free.open = false;
  free.placeAt(new Vector3(0, 1.6, 0), new Quaternion(), 70);
  free.move.set(1, 0, 0);
  for (let i = 0; i < 240; i++) free.update(1 / 60);
  assert.ok(free.position.z > -3, `the wall again: ${free.position.z}`);
});

test("freecam: moving obstacle pushes a stationary camera clear instead of clipping through it", () => {
  const obs = { center: new Vector3(1.2, 1.5, 0), radius: 0.5 };
  const room = makeBoxRoom(4.0, 4.0, obs);
  const free = new FreeCamera(room);
  free.placeAt(new Vector3(0, 1.5, 0), new Quaternion(), 65);
  // Roll the obstacle right onto the stationary camera.
  for (let i = 0; i < 60; i++) {
    obs.center.x -= 0.02;
    free.update(1 / 60);
    const gap = free.position.distanceTo(obs.center) - obs.radius;
    assert.ok(gap >= free.radius - 0.02, `moving obstacle clipped camera at step ${i}: gap=${gap}`);
  }
});

test("freecam: entering from a tight gear gap starts without jumping, then expands bubble once in open space", () => {
  const room = makeBoxRoom(2.0, 3.0);
  const free = new FreeCamera(room);
  // Start 0.16 m from the +X wall (tighter than default 0.28 m radius).
  free.placeAt(new Vector3(1.84, 1.5, 0), new Quaternion(), 65);
  free.update(1 / 60);
  assert.ok(Math.abs(free.position.x - 1.84) < 0.02, `jumped on tight entry: x=${free.position.x}`);
  // Move back into center of room, then fly back toward +X wall: full 0.28 m radius is restored!
  free.move.set(0, -1, 0);
  for (let i = 0; i < 60; i++) free.update(1 / 60);
  free.move.set(0, 1, 0);
  for (let i = 0; i < 120; i++) free.update(1 / 60);
  assert.ok(free.position.x <= 2.0 - free.radius + 0.02, `full radius not restored: x=${free.position.x}`);
});

test("CameraController: zero-jump tour↔free handoff, nearest-track return, custom mode registration & viewOffsetY", () => {
  const t1: Track = {
    id: "south", section: "ground-floor", label: "South", kind: "path",
    points: [[0, 1.6, 4], [2, 1.6, 4]], look: { mode: "target", target: [1, 1.4, 2] },
    yawLimit: 80, pitchLimit: 40, fov: [35, 75], driftSpeed: 0.2, start: 0.5,
  };
  const t2: Track = {
    id: "north", section: "ground-floor", label: "North", kind: "path",
    points: [[0, 1.6, -4], [2, 1.6, -4]], look: { mode: "target", target: [1, 1.4, -2] },
    yawLimit: 80, pitchLimit: 40, fov: [35, 75], driftSpeed: 0.2, start: 0.5,
  };
  const tour = new TourCamera([t1, t2], { cap: () => new Matrix4() }, () => false, { idleSeconds: 100 });
  const free = new FreeCamera(makeBoxRoom(10, 10));
  const ctrl = new CameraController(makeTourMode(tour), makeFreeMode(free, tour));

  const seen: string[] = [];
  ctrl.onModeChange((next, prev) => seen.push(`${prev}->${next}`));

  const pTour = ctrl.pose().position.clone();
  ctrl.setMode("free");
  assert.equal(ctrl.mode, "free");
  assert.ok(ctrl.pose().position.distanceTo(pTour) < 1e-6, "zero-jump handoff into freecam");

  // Fly close to the north track and return: should land on "north" (nearest track!).
  free.position.set(1.5, 1.6, -3.6);
  ctrl.setMode("tour", { instant: true });
  assert.equal(ctrl.mode, "tour");
  assert.equal(tour.track.id, "north");

  // Extensibility: register a custom "overview" mode (as the views work will).
  let enteredFrom: Vector3 | null = null;
  const overview: CameraModeHandler = {
    id: "overview",
    enter(from) { enteredFrom = from?.position.clone() ?? null; },
    update() {},
    pose() { return { position: new Vector3(0, 20, 20), quaternion: new Quaternion(), fov: 50 }; },
    apply(cam) { cam.position.set(0, 20, 20); cam.fov = 50; cam.updateProjectionMatrix(); },
  };
  ctrl.register(overview);
  assert.equal(ctrl.has("overview"), true);
  ctrl.setMode("overview");
  assert.equal(ctrl.mode, "overview");
  assert.ok(enteredFrom !== null);
  assert.deepEqual(seen, ["tour->free", "free->tour", "tour->overview"]);

  // Smooth vertical viewport offset (for bottom sheets / sliders).
  const cam = new PerspectiveCamera(60, 390 / 844, 0.05, 100);
  ctrl.setViewOffsetY(144);
  for (let i = 0; i < 60; i++) ctrl.update(1 / 60);
  ctrl.apply(cam, 390, 844);
  assert.ok(cam.view?.enabled && Math.abs(cam.view.offsetY - 144) < 1, `offsetY=${cam.view?.offsetY}`);
  ctrl.setViewOffsetY(0, true);
  ctrl.apply(cam, 390, 844);
  assert.equal(cam.view?.enabled ?? false, false);
});

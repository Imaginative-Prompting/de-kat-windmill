// node --test src/tour/overview-camera.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { PerspectiveCamera, Quaternion, Vector3 } from "three";
import { OverviewCamera, makeOverviewMode } from "./overview-camera.ts";
import { CameraController, makeTourMode } from "./camera-controller.ts";
import { TourCamera } from "./tour-camera.ts";
import { buildTracks } from "./tracks.ts";
import { standinMill } from "../model/mill.ts";

test("OverviewCamera orbits 360° with clamped elevation & radius and smooth inertia", () => {
  const ov = new OverviewCamera({ centre: new Vector3(0, 10, 0), heroRadius: 34 });
  ov.enter(null, true);
  const startAz = ov.azimuth.value;
  ov.look(0.5, 0.2);
  ov.lookRelease(1.0, 0.0);
  for (let i = 0; i < 60; i++) ov.update(1 / 60);
  assert.ok(Math.abs(ov.azimuth.value - startAz) > 0.5, "azimuth should orbit freely with inertia");

  // Push elevation far past zenith and below horizon -> springs back inside [6°, 68°]
  for (let i = 0; i < 20; i++) ov.look(0, 0.5);
  ov.lookRelease(0, 0);
  for (let i = 0; i < 120; i++) ov.update(1 / 60);
  assert.ok(ov.elevation.value <= (68.5 * Math.PI) / 180, `elevation exceeded max: ${ov.elevation.value}`);
  for (let i = 0; i < 25; i++) ov.look(0, -0.5);
  ov.lookRelease(0, 0);
  for (let i = 0; i < 120; i++) ov.update(1 / 60);
  assert.ok(ov.elevation.value >= (5.5 * Math.PI) / 180, `elevation below min: ${ov.elevation.value}`);

  // Radius stays clamped inside [14, 65]
  for (let i = 0; i < 20; i++) ov.zoom(0.5);
  for (let i = 0; i < 120; i++) ov.update(1 / 60);
  assert.ok(ov.radius.value >= 13.8, `radius below min: ${ov.radius.value}`);
  for (let i = 0; i < 20; i++) ov.zoom(2.0);
  for (let i = 0; i < 120; i++) ov.update(1 / 60);
  assert.ok(ov.radius.value <= 65.5, `radius above max: ${ov.radius.value}`);
});

test("OverviewCamera enters smoothly from an exterior pose and cancels cleanly on first drag", () => {
  const ov = new OverviewCamera({ centre: new Vector3(0, 10.6, 0), heroRadius: 36 });
  const from = { position: new Vector3(-20, 4, 20), quaternion: new Quaternion(), fov: 60 };
  ov.enter(from, false);
  assert.equal(ov.transitioning, true);
  ov.update(0.2);
  const midPos = ov.pose().position.clone();
  assert.ok(midPos.distanceTo(from.position) > 1.0, "should move smoothly toward orbit shell");
  // Interrupt mid-flight with a drag -> zero jump!
  ov.look(0.01, 0);
  assert.equal(ov.transitioning, false);
  const afterPos = ov.pose().position.clone();
  assert.ok(afterPos.distanceTo(midPos) < 2.0, `interrupt jumped by ${afterPos.distanceTo(midPos).toFixed(2)} m`);
});

test("OverviewCamera registers on CameraController and hands off cleanly to TourCamera with trackId", () => {
  const mill = standinMill();
  const tracks = buildTracks(mill);
  const tour = new TourCamera(tracks, { cap: () => mill.parts.get("cap")!.matrixWorld }, () => false);
  const ov = new OverviewCamera({ centre: new Vector3(0, 10.6, 0) });
  const ctl = new CameraController(makeTourMode(tour));
  ctl.register(makeOverviewMode(ov));
  assert.equal(ctl.has("overview"), true);

  ctl.setMode("overview");
  assert.equal(ctl.mode, "overview");
  ctl.setViewOffsetY(120, true);
  const cam = new PerspectiveCamera(50, 390 / 844, 0.05, 800);
  ctl.apply(cam, 390, 844);
  assert.equal(cam.view?.enabled, true);
  assert.equal(cam.view?.offsetY, 120);

  // Pick cap-air-orbit from Overview -> smoothly hands off to TourCamera on that exact track!
  ctl.setViewOffsetY(0, true);
  ctl.setMode("tour", { trackId: "cap-air-orbit", instant: true });
  assert.equal(ctl.mode, "tour");
  assert.equal(tour.track.id, "cap-air-orbit");
});

test("OverviewCamera recenter eases smoothly back to hero SW framing", () => {
  const ov = new OverviewCamera({ centre: new Vector3(0, 10.6, 0) });
  ov.enter(null, true);
  ov.look(1.8, 0.3);
  ov.lookRelease(0, 0);
  ov.zoom(0.6);
  ov.recenter();
  for (let i = 0; i < 180; i++) ov.update(1 / 60);
  assert.ok(Math.abs(ov.elevation.value - ov.heroElevation) < 0.02);
  assert.ok(Math.abs(ov.radius.value - ov.heroRadius) < 0.25);
});

test("the fitted hero framing keeps a wide air ring and tall sails inside the phone frame from every azimuth", async () => {
  const { OVERVIEW_SAFE, overviewFov } = await import("./overview-camera.ts");
  // A mill-like set: a 16 m air ring at 16–22 m, a sail disc of 10.9 m about a hub at 18 m that winds round the tower,
  // and a ground-floor loop at 2 m.
  const pts: Vector3[] = [];
  for (let i = 0; i < 64; i++) { const a = (i / 64) * Math.PI * 2; pts.push(new Vector3(16 * Math.sin(a), 19 + 3 * Math.cos(2 * a), 16 * Math.cos(a))); }
  for (let k = 0; k < 16; k++) for (let j = 0; j < 24; j++) {
    const yaw = (k / 16) * Math.PI * 2, th = (j / 24) * Math.PI * 2;
    pts.push(new Vector3(4.2 * Math.sin(yaw) - Math.cos(yaw) * 10.9 * Math.cos(th), 18.25 + 10.9 * Math.sin(th), 4.2 * Math.cos(yaw) + Math.sin(yaw) * 10.9 * Math.cos(th)));
  }
  for (let i = 0; i < 16; i++) { const a = (i / 16) * Math.PI * 2; pts.push(new Vector3(4 * Math.sin(a), 2, 4 * Math.cos(a))); }
  const aspect = 390 / 844;
  const ov = new OverviewCamera({ centre: new Vector3(0, 10.3, 0), aspect: () => aspect });
  const inFrame = (o: OverviewCamera) => {
    const cam = new PerspectiveCamera(50, aspect, 0.2, 800);
    let x = 0, top = -Infinity, bottom = Infinity;
    for (let k = 0; k < 90; k++) {
      o.azimuth.set((k / 90) * Math.PI * 2);
      o.apply(cam, aspect);
      cam.updateMatrixWorld(true);
      for (const p of pts) { const n = p.clone().project(cam); x = Math.max(x, Math.abs(n.x)); top = Math.max(top, n.y); bottom = Math.min(bottom, n.y); }
    }
    return { x, top, bottom };
  };
  // Without fit points: the fixed 42 m radius runs the ring past the frame's sides.
  ov.enter(null, true);
  assert.ok(inFrame(ov).x > 1, "the fixed framing should clip the ring (the bug this fit fixes)");
  ov.setFitPoints(pts);
  ov.enter(null, true);
  const f = inFrame(ov), hero = ov.heroFrame();
  assert.ok(f.x <= 1 - 2 * OVERVIEW_SAFE.side + 2e-3, `ring past the side margin: ${f.x.toFixed(3)}`);
  assert.ok(f.top <= 1 - 2 * OVERVIEW_SAFE.top + 2e-3, `sail tip under the HUD: ${f.top.toFixed(3)}`);
  assert.ok(f.bottom >= -(1 - 2 * OVERVIEW_SAFE.bottom) - 2e-3, `content under the bar: ${f.bottom.toFixed(3)}`);
  // Centred between the HUD and the bar (the width decides the radius in portrait).
  const above = 1 - 2 * OVERVIEW_SAFE.top - f.top, below = f.bottom + 1 - 2 * OVERVIEW_SAFE.bottom;
  assert.ok(Math.abs(above - below) < 0.08, `content not centred: ${above.toFixed(3)} above, ${below.toFixed(3)} below`);
  assert.equal(ov.radius.value, hero.radius);
  assert.ok(ov.radius.max >= hero.radius * 1.3 - 1e-9, "zoom-out reaches past the fitted radius");
  // Same lens as apply(): the fit's fov is the portrait fov.
  assert.equal(overviewFov(ov.fov, aspect), 52);
  // Recenter goes home to the fitted radius.
  ov.zoom(0.5);
  for (let i = 0; i < 60; i++) ov.update(1 / 60);
  ov.recenter();
  for (let i = 0; i < 400; i++) ov.update(1 / 60);
  assert.ok(Math.abs(ov.radius.value - hero.radius) < 0.1, `recenter radius ${ov.radius.value.toFixed(2)} vs ${hero.radius.toFixed(2)}`);
});

// The dome's stops are generated from the sky HDR (tools/sky-stops.mjs; the review, 5 Dec: "so the sky you see and
// the light it casts can't disagree"): they must still match the HDR the app lights with, and the air must fade into
// their horizon (its colour is the horizon's light before the tone mapping, SKY_SOURCE.air).
import { test } from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { SKY_SOURCE, SKY_STOPS } from "./sky-stops.ts";
import { Sky } from "./sky.ts";
import { OpenSky } from "./open-sky.ts";
import { PerspectiveCamera } from "three";
import type { ShaderMaterial } from "three";

const app = resolve(import.meta.dirname, "../..");
const REGEN = "re-run tools/sky-stops.mjs (its header has the command) after the sky HDR changes";

test("the dome's stops ascend from -90 to 90 degrees, the horizon at [1]", () => {
  assert.equal(SKY_STOPS[0][0], -90);
  assert.equal(SKY_STOPS.at(-1)![0], 90);
  for (let i = 1; i < SKY_STOPS.length; i++) assert.ok(SKY_STOPS[i][0] > SKY_STOPS[i - 1][0], `stop ${i} doesn't ascend`);
  for (const [, h] of SKY_STOPS) assert.match(h, /^#[0-9a-f]{6}$/);
  assert.equal(SKY_STOPS[1][1], SKY_SOURCE.horizon);
});

test("the stops came from the sky HDR the app lights with", (t) => {
  const f = join(app, "public/env/hdri", SKY_SOURCE.hdr);
  if (!existsSync(f)) { t.skip(`no ${f} (media, out of git)`); return; }
  assert.equal(createHash("sha256").update(readFileSync(f)).digest("hex"), SKY_SOURCE.sha256, `public/env/hdri/${SKY_SOURCE.hdr} isn't the HDR the stops were made from: ${REGEN}`);
});

test("the preset lights with that HDR, and its air is the dome's horizon", () => {
  const lighting = JSON.parse(readFileSync(join(app, "../assets/env/lighting.json"), "utf8"));
  const t = lighting.presets.find((p: { id: string }) => p.id === SKY_SOURCE.preset)?.threejs;
  assert.ok(t, `assets/env/lighting.json has no preset ${SKY_SOURCE.preset}`);
  assert.equal(t.hdri_url.split("/").pop(), SKY_SOURCE.hdr, `the preset's sky isn't the stops' HDR: ${REGEN}`);
  assert.equal(t.aerial.color, SKY_SOURCE.air, `the air's colour isn't the dome's horizon's light: ${REGEN}`);
  assert.equal(lighting.footage_sky_reference?.derived?.hdr_sha256, SKY_SOURCE.sha256, `footage_sky_reference was derived from another HDR: ${REGEN}`);
});

test("the dome takes the white balance as the mirror holds it only when it draws into the mirror's target", () => {
  const sky = new Sky(), mirror = {}, other = {};
  const draw = (target: object | null) => sky.mesh.onBeforeRender({ getRenderTarget: () => target } as never, null as never, null as never, null as never, null as never, null as never);
  draw(mirror);
  assert.equal(sky.inMirror.value, 0, "no mirror target set: the screen's way");
  sky.mirrorTarget = mirror as never;
  draw(mirror);
  assert.equal(sky.inMirror.value, 1, "into the mirror: the plain multiply");
  draw(null);
  assert.equal(sky.inMirror.value, 0, "the screen");
  draw(other);
  assert.equal(sky.inMirror.value, 0, "another target (a check's float target): the screen's way");
  const fs = (sky.mesh.material as ShaderMaterial).fragmentShader;
  assert.match(fs, /uInMirror > 0\.5 \? c \* uWhiteBalance \* uMirrorLevel : skyToSrgb\(skyToLinear\(c\) \* uWhiteBalance \* level\)/);
  // Without the city (?city=off) the dome is the HDR's own, on screen and in the mirror.
  assert.deepEqual([sky.level.value.toArray(), sky.mirrorLevel.value.toArray()], [[1, 1, 1], [1, 1, 1]]);
  assert.match(fs, /vec3 level = mix\(uLevel, vec3\(1\.0\), clamp\(uGain - 1\.0, 0\.0, 1\.0\)\);/, "a room's windows keep the calibrated sky");
});

test("a dome grown for the city stays inside the far plane when the city never comes", () => {
  // main.ts asks for 75x while city.json is still on its way. If it then fails, nothing raises the far plane: the view's
  // own is 500 m and the overview and exploded cameras set 800 m. A 30 km dome there is clipped away: a black sky.
  for (const dome of [new Sky(), new OpenSky({ value: 1 })]) {
    const cam = new PerspectiveCamera(60, 0.46, 0.05, 500);
    cam.position.set(3, 8, -20);
    dome.grow = 75;
    for (const [far, radius] of [[500, 400], [800, 640], [40000, 30000]]) { // [40000]: with the city, as before
      cam.far = far;
      dome.follow(cam);
      assert.equal(dome.mesh.scale.x * 400, radius, `far ${far}`);
      assert.ok(dome.mesh.position.equals(cam.position));
    }
    dome.grow = 1;
    for (const far of [500, 800, 40000]) { // ?city=off: the dome as built
      cam.far = far;
      dome.follow(cam);
      assert.equal(dome.mesh.scale.x, 1, `far ${far}, not grown`);
    }
  }
});

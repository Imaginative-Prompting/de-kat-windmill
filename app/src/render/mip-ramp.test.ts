import assert from "node:assert/strict";
import { test } from "node:test";
import { Texture } from "three";
import type { WebGLRenderer } from "three";
import { mipRamps } from "./mip-ramp.ts";

function fakeRenderer() {
  const lod: number[] = [], bound: unknown[] = [];
  const gl = { TEXTURE_2D: 1, TEXTURE_BINDING_2D: 2, TEXTURE_MIN_LOD: 3, getParameter: () => "was-bound",
    bindTexture: (_: number, t: unknown) => bound.push(t), texParameterf: (_: number, __: number, v: number) => lod.push(v) };
  const renderer = { getContext: () => gl, properties: { get: () => ({ __webglTexture: "handle" }) } } as unknown as WebGLRenderer;
  return { renderer, lod, bound };
}
const textureOf = (width: number) => { const t = new Texture(); t.image = { width, height: width }; return t; };

test("a sharper map starts at the old one's sharpness and reaches its own over the time given, stalls or not", () => {
  const { renderer, lod, bound } = fakeRenderer();
  const ramps = mipRamps(renderer);
  ramps.add(textureOf(1024), 256, 0.5);
  assert.deepEqual(lod, [2], "two mips down: as sharp as what it replaces");
  ramps.step(3); // a three-second stall counts as one frame
  assert.ok(lod.at(-1)! > 1.8);
  for (let i = 0; i < 30; i++) ramps.step(1 / 60);
  assert.equal(lod.at(-1), 0);
  assert.equal(ramps.busy, false);
  assert.equal(bound.at(-1), "was-bound", "the renderer's binding is put back");
});

test("a map no sharper than the one it replaces needs no ramp", () => {
  const { renderer, lod } = fakeRenderer();
  const ramps = mipRamps(renderer);
  ramps.add(textureOf(512), 512, 0.5);
  assert.deepEqual([lod.length, ramps.busy], [0, false]);
});

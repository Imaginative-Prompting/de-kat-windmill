// node --test src/render/white-balance.test.ts : one balance, multiplied once into each draw just before its tone mapping.
import { test } from "node:test";
import assert from "node:assert/strict";
import { MeshStandardMaterial, PointsMaterial, ShaderLib } from "three";
import { chromaOf, injectWhiteBalance, lumaOf, whiteBalance, withWhiteBalance } from "./white-balance.ts";

const MUL = "gl_FragColor.rgb *= uWhiteBalance;";

test("the balance goes in once, after the shader's own output and just before its tone mapping", () => {
  for (const [name, lib] of Object.entries({ standard: ShaderLib.standard, physical: ShaderLib.physical, points: ShaderLib.points, basic: ShaderLib.basic })) {
    const fs = injectWhiteBalance(lib.fragmentShader);
    assert.equal(fs.split(MUL).length - 1, 1, `${name}: one multiply`);
    assert.ok(fs.indexOf(MUL) < fs.indexOf("#include <tonemapping_fragment>"), `${name}: before the tone mapping`);
    assert.ok(fs.indexOf("#include <opaque_fragment>") < 0 || fs.indexOf("#include <opaque_fragment>") < fs.indexOf(MUL), `${name}: after the output is written`);
    assert.ok(fs.indexOf("uniform vec3 uWhiteBalance;") < fs.indexOf("void main()"), `${name}: declared before main`);
    assert.equal(injectWhiteBalance(fs), fs, `${name}: a second pass changes nothing`);
  }
  assert.throws(() => injectWhiteBalance("void main() { gl_FragColor = vec4(1.0); }"), /tonemapping_fragment/);
  assert.equal(injectWhiteBalance(""), "", "an empty stand-in (the opening recipe collecting uniforms) passes through");
  // A shader that already uses the name (the library's water divides its mirror by it) still gets both.
  const water = ShaderLib.standard.fragmentShader.replace("#include <opaque_fragment>", "outgoingLight /= uWhiteBalance;\n#include <opaque_fragment>");
  const fw = injectWhiteBalance(water);
  assert.ok(fw.indexOf("uniform vec3 uWhiteBalance;") >= 0 && fw.indexOf("uniform vec3 uWhiteBalance;") < fw.indexOf("void main()"), "using it first: still declared");
  assert.equal(fw.split(MUL).length - 1, 1, "using it first: still multiplied once");
});

test("a material takes the one shared uniform (never a copy) and keeps its own compile step", () => {
  let own = 0;
  const m = new MeshStandardMaterial();
  m.onBeforeCompile = () => { own++; };
  withWhiteBalance(m);
  const shader = { uniforms: {} as Record<string, unknown>, fragmentShader: ShaderLib.standard.fragmentShader, vertexShader: "" };
  m.onBeforeCompile(shader as never, null as never);
  assert.equal(own, 1);
  assert.equal(shader.uniforms.uWhiteBalance, whiteBalance, "the same object as every other draw");
  assert.ok(shader.fragmentShader.includes(MUL));
  assert.notEqual(withWhiteBalance(new PointsMaterial()).customProgramCacheKey(), new PointsMaterial().customProgramCacheKey(), "its own program");
});

test("a calibration splits into a unit-luminance colour and a brightness that multiply back to it", () => {
  const rgb: [number, number, number] = [1.05, 1.02, 0.96], c = chromaOf(rgb), y = lumaOf(rgb);
  assert.ok(Math.abs(lumaOf(c) - 1) < 1e-12);
  c.forEach((v, i) => assert.ok(Math.abs(v * y - rgb[i]) < 1e-12));
  assert.deepEqual(chromaOf([1, 1, 1]), [1, 1, 1]);
});

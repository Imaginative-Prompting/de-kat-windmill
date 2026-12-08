// The eye's white balance (release 12; the review, 5 Dec 2026): a phone balanced each shot with ONE gain on
// everything in the frame, the sky included, so the app's balance is one shared colour multiplied into everything drawn,
// in linear light just before tone mapping (where the camera's exposure acts), never into some surfaces and not others:
// a balance that skipped the sky would make the sky against the paint (the frames' gate B, tools/sky-check.mjs) a
// product of the fudge, not of the scene. eye.ts sets it (the room's calibration colour at unit luminance, eased in log
// light); every material takes it through withWhiteBalance or injectWhiteBalance, all bound to the one uniform below.
// Excluded: the interface (labels, the highlight) and debug markers. Draws into a render target (the water's mirror)
// carry it too, so the water divides it out of its reflection before its own (library.ts LIB_WATER).

import { Vector3 } from "three";
import type { Material } from "three";

/** The balance: per channel, unit luminance (Rec. 709 weights) in a room with a calibration colour, else 1. */
export const whiteBalance = { value: new Vector3(1, 1, 1) };

const HOOK = "#include <tonemapping_fragment>";
const DECL = "uniform vec3 uWhiteBalance;";

/** A fragment shader with the balance multiplied in just before its tone mapping (it must have tonemapping_fragment). An
 * empty one passes through: a stand-in that only collects a material's uniforms (tools/opening-recipe.mjs) has no shader. */
export function injectWhiteBalance(fragmentShader: string): string {
  if (fragmentShader.trim() === "") return fragmentShader;
  if (!fragmentShader.includes(HOOK)) throw new Error("white balance: the fragment shader has no tonemapping_fragment to act before");
  // Already balanced: its own declaration is there. (Not the bare name: a shader may use it before this pass, the
  // library's water dividing its mirror by it, and still need the declaration and the multiply.)
  if (fragmentShader.includes(DECL)) return fragmentShader;
  const main = fragmentShader.lastIndexOf("void main()");
  if (main < 0) throw new Error("white balance: the fragment shader has no main()");
  return `${fragmentShader.slice(0, main)}${DECL}\n${fragmentShader.slice(main)}`.replace(HOOK, `gl_FragColor.rgb *= uWhiteBalance;\n${HOOK}`);
}

/** A material (three's own or a ShaderMaterial with tonemapping_fragment) that takes the balance. Chains onBeforeCompile. */
export function withWhiteBalance<M extends Material>(m: M): M {
  const before = m.onBeforeCompile.bind(m), key = m.customProgramCacheKey.bind(m);
  m.onBeforeCompile = (shader, renderer) => {
    before(shader, renderer);
    shader.uniforms.uWhiteBalance = whiteBalance;
    shader.fragmentShader = injectWhiteBalance(shader.fragmentShader);
  };
  m.customProgramCacheKey = () => `${key()}|wb`;
  return m;
}

/** Unit luminance (Rec. 709): the colour of rgb without its brightness. */
export function chromaOf(rgb: readonly [number, number, number]): [number, number, number] {
  const y = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
  return y > 0 ? [rgb[0] / y, rgb[1] / y, rgb[2] / y] : [1, 1, 1];
}

/** Rec. 709 luminance. */
export const lumaOf = (rgb: readonly [number, number, number]): number => 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];

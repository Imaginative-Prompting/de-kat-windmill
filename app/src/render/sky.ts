// The visible sky (release 12; the review, 5 Dec: "KEEP the dome ... DERIVE its stops from the balanced HDR, so
// the sky you see and the light it casts can't disagree"): a gradient over elevation, generated from the sky HDR that
// lights the scene (sky-stops.ts, by tools/sky-stops.mjs, with no gain; sky.test.ts checks it is that HDR's). Drawn
// untoned and unfogged, its stops are screen values; the HDRI stays the image light. One draw: a dome that follows the
// camera. (Until 5 Dec its stops were sampled from IMG_2065, across the Zaan.)
// The eye's white balance (white-balance.ts, the same uniform as every other draw) multiplies it in linear light. Its
// stops are screen values, not tone-mapped ones, so on the screen the balance acts on their linear light where everything
// else takes it just before the tone mapping. Into the water's mirror (mirror.ts) it goes as a plain multiply: the mirror
// holds the dome's screen values as light (main.ts's libraryShore.sky, the skyline's haze there, which takes the balance
// the same way), and the water divides the balance out of the mirror and takes it once with its own (library.ts
// LIB_WATER); applied as on the screen, the dome's reflection took ~W^0.4 (5 Dec, tools/wb-check.mjs: blue 0.911 under
// 0.85, the dome itself 0.851). Measured with the outdoors' balance [1.027, 0.998, 0.939] on grey screen values (5 Dec,
// tools/sky-hdr.mjs's Neutral): at most 0.94 sRGB levels apart up to 226 (Neutral's offset), 1.7 at 235, 2.4 at 245.

import { BackSide, Mesh, ShaderMaterial, SphereGeometry, Vector3 } from "three";
import type { Object3D, PerspectiveCamera, WebGLRenderTarget } from "three";
import { whiteBalance } from "./white-balance.ts";
import { SKY_STOPS } from "./sky-stops.ts";

/** [elevation in degrees, sRGB colour], ascending, [1] the horizon: generated from the sky HDR (sky-stops.ts). */
export { SKY_STOPS };

/** The filmed sky's light against the HDR's, per channel (linear), where the city is in. IMG_2065's sky is a blue-grey,
 * sRGB (187,200,219) high and (177,189,202) low, where the HDR's showed a near white (238,239,240) and (222,223,225):
 * these give (188,202,218) and (175,188,203). The air fades to the same light. Shared with the opening packet's renderer,
 * so the first view's sky is the app's. */
export const FILMED_SKY_LIGHT = new Vector3(0.59, 0.68, 0.8);
/** The mirrored sky is that hue, this much brighter: IMG_2065's open water is (136,144,158), where the HDR's own sky
 * mirrored gave a white-grey (151,152,152). 8 Dec: from the film's camera, 8 m up, 1.26 left the open river 11 under
 * that on phone and 4K alike. */
export const FILMED_MIRROR_LIFT = 1.45;

/** Put a sky dome round the eye, grown `grow` times (main.ts's DOME_WITH_CITY) but never past the camera's far plane.
 * The city asks for both, and when city.json failed to load a 30 km dome stood past an 800 m far plane: a black sky
 * (8 Dec). At 0.8 of the far plane the 400 m dome still sits in the 500 m one it was built for. */
export function fitDome(dome: Object3D, camera: PerspectiveCamera, radius: number, grow: number): void {
  dome.position.copy(camera.position);
  dome.scale.setScalar(Math.min(grow, (0.8 * camera.far) / radius));
}

export class Sky {
  readonly mesh: Mesh;
  /** How far the dome is grown past its built radius, where the far plane has room (fitDome). */
  grow = 1;
  private readonly radius: number;
  /** The room's exposure for the sky seen out of it (main.ts: the same as library.ts's uOutdoorGain). */
  readonly gain = { value: 1 };
  /** The dome's light on screen against the HDR's, per channel in linear light (main.ts: FILMED_SKY_LIGHT with the city).
   * Not seen from a room (uGain > 1), whose windows are calibrated. */
  readonly level = { value: new Vector3(1, 1, 1) };
  /** The same for the dome drawn into the water's mirror, whose brightness is calibrated apart (a plain multiply). */
  readonly mirrorLevel = { value: new Vector3(1, 1, 1) };
  /** 1: drawn white (a check's mask of what is outdoors). */
  readonly mask = { value: 0 };
  /** The water's mirror target (main.ts sets it): drawn into it, the dome takes the white balance as a plain multiply. */
  mirrorTarget: WebGLRenderTarget | null = null;
  /** 1 while it draws into the mirror target (onBeforeRender). */
  readonly inMirror = { value: 0 };

  constructor(radius = 400) {
    this.radius = radius;
    // A raw shader writes its values straight to the screen (no colour-space or tone-mapping chunks), so the photo's
    // sRGB bytes go in as they are.
    const srgb = (hex: string) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16) / 255);
    const stops = SKY_STOPS.map(([deg, hex]) => ({ e: (deg * Math.PI) / 180, c: srgb(hex) }));
    const material = new ShaderMaterial({
      uniforms: {
        uElev: { value: stops.map((s) => s.e) },
        uCol: { value: stops.flatMap((s) => s.c) },
        uGain: this.gain,
        uLevel: this.level,
        uMirrorLevel: this.mirrorLevel,
        uMask: this.mask,
        uWhiteBalance: whiteBalance,
        uInMirror: this.inMirror,
      },
      vertexShader: /* glsl */ `
        varying vec3 vDir;
        void main() {
          vDir = normalize(position);
          gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        }`,
      fragmentShader: /* glsl */ `
        uniform float uElev[${stops.length}];
        uniform float uCol[${stops.length * 3}];
        uniform float uGain; uniform vec3 uLevel; uniform vec3 uMirrorLevel; uniform float uMask; uniform vec3 uWhiteBalance; uniform float uInMirror;
        vec3 skyToLinear(vec3 c) { return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), step(vec3(0.04045), c)); }
        vec3 skyToSrgb(vec3 l) { l = max(l, vec3(0.0)); return mix(l * 12.92, 1.055 * pow(l, vec3(1.0 / 2.4)) - 0.055, step(vec3(0.0031308), l)); }
        varying vec3 vDir;
        void main() {
          float e = asin(clamp(normalize(vDir).y, -1.0, 1.0));
          vec3 c = vec3(uCol[0], uCol[1], uCol[2]);
          for (int i = 1; i < ${stops.length}; i++) {
            float t = clamp((e - uElev[i - 1]) / max(uElev[i] - uElev[i - 1], 1e-4), 0.0, 1.0);
            if (e >= uElev[i - 1]) c = mix(vec3(uCol[(i - 1) * 3], uCol[(i - 1) * 3 + 1], uCol[(i - 1) * 3 + 2]), vec3(uCol[i * 3], uCol[i * 3 + 1], uCol[i * 3 + 2]), t);
          }
          // The white balance: on the screen in the screen values' linear light; into the water's mirror, which holds them
          // as light, a plain multiply (the header).
          vec3 level = mix(uLevel, vec3(1.0), clamp(uGain - 1.0, 0.0, 1.0));
          c = uInMirror > 0.5 ? c * uWhiteBalance * uMirrorLevel : skyToSrgb(skyToLinear(c) * uWhiteBalance * level);
          // Seen from a room (uGain > 1, library.ts's uOutdoorGain): brighter in linear light, easing into a cap below
          // white (0.92 linear, ~245 sRGB) so a near-blown window never clips; exactly the photo's colour at 1.
          if (uGain > 1.0) {
            vec3 lin = pow(c, vec3(2.2));
            vec3 room = max(vec3(0.92) - lin, vec3(1e-4));
            lin += room * (1.0 - exp(-lin * (uGain - 1.0) / room));
            c = pow(lin, vec3(1.0 / 2.2));
          }
          gl_FragColor = vec4(mix(c, vec3(1.0), uMask), 1.0);
        }`,
      side: BackSide,
      depthWrite: false,
      toneMapped: false,
      fog: false,
    });
    this.mesh = new Mesh(new SphereGeometry(radius, 32, 16), material);
    this.mesh.name = "sky";
    this.mesh.renderOrder = -1;
    this.mesh.frustumCulled = false;
    this.mesh.onBeforeRender = (renderer) => {
      const m = this.mirrorTarget !== null && renderer.getRenderTarget() === this.mirrorTarget ? 1 : 0;
      if (this.inMirror.value !== m) { this.inMirror.value = m; material.uniformsNeedUpdate = true; }
    };
  }

  /** Keep the dome round the camera (no parallax, never clipped). */
  follow(camera: PerspectiveCamera): void {
    fitDome(this.mesh, camera, this.radius, this.grow);
  }
}

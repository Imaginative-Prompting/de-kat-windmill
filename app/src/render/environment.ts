// The lighting preset (windmill's WP-15, app/public/env/lighting.json): the overcast 30 Nov sky as background and image
// light, AgX tone mapping, fog, a soft sun with shadows, and a hemisphere fill. Until the sky has loaded, the room
// environment from createView lights the grey mill.

import {
  ACESFilmicToneMapping, AgXToneMapping, Color, DataTexture, EquirectangularReflectionMapping, Fog, HalfFloatType, LinearFilter, LinearSRGBColorSpace,
  NeutralToneMapping, NoToneMapping, PCFShadowMap, PMREMGenerator, RGBAFormat,
} from "three";
import type { Mesh, Object3D, ToneMapping } from "three";
import { HDRLoader } from "three/examples/jsm/loaders/HDRLoader.js";
import type { View } from "./scene.ts";
import { libraryHaze } from "./library-shader.ts";

interface Preset {
  id: string;
  threejs: {
    hdri_url: string; environmentIntensity: number; backgroundIntensity: number; backgroundBlurriness: number;
    environmentRotationY_rad: number; toneMapping: string; toneMappingExposure: number;
    fog: { color: string; near: number; far: number };
    /** Aerial perspective (release 5): the air's density per metre and its colour as displayed (library.ts's haze). */
    aerial?: { density_per_m: number; color: string; start_m?: number };
    sun: { enabled: boolean; color: string; intensity: number; position: [number, number, number]; castShadow: boolean };
    hemisphere: { skyColor: string; groundColor: string; intensity: number };
  };
}

const TONE: Record<string, ToneMapping> = { Neutral: NeutralToneMapping, AgX: AgXToneMapping, ACES: ACESFilmicToneMapping, None: NoToneMapping };

export async function applyLighting(view: View, phone: boolean, id?: string): Promise<string> {
  const { fetchBytes, fetchJson } = await import("../model/fetch.ts");
  const doc = await fetchJson<{ default_preset: string; presets: Preset[] }>("env/lighting.json");
  const p = doc.presets.find((x) => x.id === (id ?? doc.default_preset)) ?? doc.presets[0];
  const bytes = await fetchBytes(p.threejs.hdri_url.replace(/^\//, ""));
  return installLighting(view, phone, p, bytes);
}

/** The opening pack embeds the same preset and HDR transfer alongside its geometry. */
export function installLighting(view: View, phone: boolean, p: Preset, bytes: ArrayBuffer): string {
  const t = p.threejs;
  // HDRLoader.parse gives the raw data; build the texture the way its load() does (DataTextureLoader).
  const hdr = new HDRLoader().setDataType(HalfFloatType).parse(bytes);
  const tex = new DataTexture(hdr.data as never, hdr.width, hdr.height, RGBAFormat, hdr.type ?? HalfFloatType);
  tex.colorSpace = LinearSRGBColorSpace;
  tex.minFilter = tex.magFilter = LinearFilter;
  tex.generateMipmaps = false;
  tex.flipY = true;
  tex.mapping = EquirectangularReflectionMapping;
  tex.needsUpdate = true;
  const pmrem = new PMREMGenerator(view.renderer);
  const env = pmrem.fromEquirectangular(tex).texture;
  pmrem.dispose();
  const s = view.scene;
  s.environment = env;
  s.environmentIntensity = t.environmentIntensity;
  s.background = tex;
  s.backgroundIntensity = t.backgroundIntensity;
  s.backgroundBlurriness = t.backgroundBlurriness;
  s.environmentRotation.set(0, t.environmentRotationY_rad, 0);
  s.backgroundRotation.set(0, t.environmentRotationY_rad, 0);
  if (t.aerial) {
    // The air (library.ts): its density, and its radiance, the displayed colour through the tone mapping's inverse
    // (Neutral is the identity there, so the exposure alone). three's linear Fog would haze the far air a second time.
    libraryHaze.density.value = t.aerial.density_per_m;
    libraryHaze.start.value = t.aerial.start_m ?? 0;
    const c = new Color(t.aerial.color);
    libraryHaze.color.value.set(c.r, c.g, c.b).divideScalar(t.toneMappingExposure);
    s.fog = null;
  } else {
    libraryHaze.density.value = 0;
    libraryHaze.start.value = 0;
    s.fog = new Fog(new Color(t.fog.color), t.fog.near, t.fog.far);
  }
  // The preset names its tone mapping (Neutral since 30 Nov: Khronos PBR Neutral matched the footage best, measured with
  // tools/colour.mjs); a name this doesn't know fails the lighting rather than keep whatever was set before.
  const tone = TONE[t.toneMapping];
  if (tone === undefined) throw new Error(`env/lighting.json: unknown toneMapping "${t.toneMapping}" (known: ${Object.keys(TONE).join(", ")})`);
  view.renderer.toneMapping = tone;
  view.renderer.toneMappingExposure = t.toneMappingExposure;
  view.hemi.color.set(t.hemisphere.skyColor);
  view.hemi.groundColor.set(t.hemisphere.groundColor);
  view.hemi.intensity = t.hemisphere.intensity;
  view.sun.visible = t.sun.enabled;
  view.sun.color.set(t.sun.color);
  view.sun.intensity = t.sun.intensity;
  view.sun.position.set(...t.sun.position);
  // Live shadows on desktops only. Phones get no shadow pass (it doubles the draw calls: the phone budget, WP-29); their
  // shadows come from the baked lighting (WP-23).
  if (t.sun.castShadow && !phone) {
    view.renderer.shadowMap.enabled = true;
    view.renderer.shadowMap.type = PCFShadowMap;
    view.sun.castShadow = true;
    const cam = view.sun.shadow.camera;
    cam.left = cam.bottom = -32;
    cam.right = cam.top = 32;
    cam.near = 1;
    cam.far = 260;
    cam.updateProjectionMatrix();
    view.sun.shadow.mapSize.set(phone ? 1024 : 2048, phone ? 1024 : 2048);
    view.sun.shadow.bias = -0.0004;
    view.sun.shadow.normalBias = 0.03;
    view.sun.shadow.radius = 4;
  }
  return p.id;
}

/** Every mesh of the mill casts and takes shadows (the ground and water only take them). */
export function shadowsOn(root: Object3D): void {
  root.traverse((o) => {
    const m = o as Mesh;
    if (!m.isMesh) return;
    const mat = Array.isArray(m.material) ? m.material[0] : m.material;
    const flat = /ground|water/.test(mat?.name ?? "");
    m.castShadow = !flat;
    m.receiveShadow = true;
  });
}

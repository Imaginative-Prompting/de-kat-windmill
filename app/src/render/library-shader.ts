// Shader and shared uniforms for the opening and the canonical renderer.
import { Color, DoubleSide, Matrix4, MeshStandardMaterial, ShaderChunk, Vector2, Vector3, Vector4 } from "three";
import { FRESNEL_STEPS, waterFresnelTables, waveSlopeSigma } from "./water-fresnel.ts";
import type { Data3DTexture, Texture } from "three";
import { probeNormalOffset, probeOuterFade } from "./probe-atlas.ts";
import { applyBoardShader } from "./boarding.ts";
import { applyRainCoat, type RainCoat } from "./rain-coat.ts";
import { reliefDeclarations, reliefMapping, reliefNormals } from "./surface-relief.ts";
import { reedFragment, reedNormals, reedPars } from "./reed-surface.ts";
import { albedoGainFragment } from "./shed-surface.ts";
import { injectWhiteBalance, whiteBalance } from "./white-balance.ts";
import eave from "../../../spec/eave-roll.json" with { type: "json" };

/**
 * The skyline card's rows (tools/materials/build_r13_skyline_rows.py, the same constants): the card's UVs are azimuth
 * (u, 0..1 from north) and height (glTF v 0.98 at the water .. 0.04 at 60 m); its map holds five rows of 72 deg (+1 each
 * side) at one scale both ways, rows 409 px apart in 2048 (gutter 14, band 391 = 0..50 m, gutter 4). Above 50 m the
 * card reads its row's clear gutter. Release 7's single strip put 5.7 px a degree across: the far shore smeared.
 */
export const SKY_ROWS = { rows: 5, rowDeg: 72, marginDeg: 1, pitch: 409, gutterTop: 14, band: 391, tex: 2048, bandTopM: 50, cardTopM: 60 } as const;
const skyRows = (() => {
  const k = SKY_ROWS, f = (x: number) => x.toFixed(6);
  const span = k.rowDeg + 2 * k.marginDeg, zScale = k.cardTopM / k.bandTopM / 0.94;
  return `
            float libSkyZ = ( 0.98 - vLibUv.y ) * ${f(zScale)};
            float libSkyU = vLibUv.x * ${f(k.rows)};
            float libSkyR = clamp( floor( libSkyU ), 0.0, ${f(k.rows - 1)} );
            float libSkyX = ( ( libSkyU - libSkyR ) * ${f(k.rowDeg)} + ${f(k.marginDeg)} ) / ${f(span)};
            float libSkyY = libSkyZ > 1.0
              ? ( libSkyR * ${f(k.pitch)} + ${f(k.gutterTop / 2)} ) / ${f(k.tex)}
              : ( libSkyR * ${f(k.pitch)} + ${f(k.gutterTop)} + ( 1.0 - max( libSkyZ, 0.0 ) ) * ${f(k.band)} ) / ${f(k.tex)};
            libParallaxUv = vec2( libSkyX, libSkyY );
            vec2 libSkyK = vec2( ${f((k.rows * k.rowDeg) / span)}, ${f(zScale * k.band / k.tex)} );
            vec2 libSkyGx = vec2( dFdx( vLibUv.x ), dFdx( vLibUv.y ) ) * libSkyK;
            vec2 libSkyGy = vec2( dFdy( vLibUv.x ), dFdy( vLibUv.y ) ) * libSkyK;`;
})();

// The rolled eave's chart (spec/eave-roll.json): TEXCOORD_2.v runs round the bullnose from 1 at P1, 1.6 m to the repeat,
// so the reed courses and the net follow the surface down and under instead of the world height.
const { P1, P7 } = eave.stations;
const reedRollLay = `vLibGrain.y = (vWPos.y <= ${(P1.z + 0.002).toFixed(3)} && uv2.y >= 1.0 && uv2.y <= ${(P7.v + 0.0012).toFixed(4)}) ? ${P1.z.toFixed(3)} - (uv2.y - 1.0) * 1.6 : vWPos.y;`;

/** The texture tiers: preview (128 px, every material up front), phone, desktop 1K, desktop 2K (?tex=2k). */
export type Tier = "phone" | "1k" | "2k";
export interface LibVariant extends Partial<RainCoat> {
  /** A photographed finish on one part sharing the GLB's original library assignment. */
  byPart?: Record<string, LibVariant>;
  faceTileM?: [number, number];
  color: string; maps: Partial<Record<Tier | "preview", Partial<Record<string, string>>>>; alpha?: "OPAQUE" | "MASK" | "BLEND"; alpha_cutoff?: number;
  /** A camera-projected variant's tileable partner (the material library's, colour-matched): its colour map's fine
   * luminance detail shows where the projection is magnified on screen (the detail blend; `strength` scales it, 1 the
   * partner's own contrast). */
  detail?: { material: string; variant: string; strength?: number };
  roughness?: [number, number];
  orm_height_mm?: number;
  /** Multiplies the colour map (linear), as the bake does. */
  diffuseGain?: [number, number, number];
  /** With diffuseGain: `chalk` replaces it round the open pair, and nothing multiplies round `plain`
   * [model x, model y, full radius, gone radius] in metres. */
  tintByArea?: { chalk: [number, number, number]; plain: [number, number, number, number] };
  /** Board v2 (the material work): the stage skirt's laps, decoded from its packed RGBA by applyBoardShader. */
  boarding?: boolean;
}
export interface LibMaterial {
  scale_m: [number, number]; double_sided: boolean; alpha: string; metallic: number; roughness: [number, number]; normal_strength: number; variants: Record<string, LibVariant>;
  /** "in-texture": its maps already carry the chalk dust (its material.json says so), so none is drawn over them. */
  dust?: "in-texture";
}
export interface DustSettings {
  /** Where the open chalk pair is (heaviest dust), world. */
  centre: Vector3;
  /** Dust only below this height (the drive floor's planks: the ground floor is where the chalk is ground). */
  topY: number;
  /** ...and only inside the base (its half-width from the axis, m), never on the sheds and the yard. */
  insideR: number;
}

const CHALK = new Color("#dfd8cc");

/** The most probe grids one area draws (the whole-mill bake has 6). */
export const PROBE_GRIDS_MAX = 8;

/** Shader state shared by every library material (dust, its pattern). */
const waterFresnel = waterFresnelTables(waveSlopeSigma());
/**
 * Which pixels are the river's: the one test the water (below) and the city's ground (render/city.ts) share, so they are
 * exact complements. Close by it is the map's half-covered contour; where a pixel spans more than a ditch is wide, only
 * open water counts, and the thin ditches are painted into the ground, where their coverage filters smoothly instead of
 * flickering.
 */
export const CITY_WATER_GLSL = /* glsl */ `
  uniform sampler2D tCityNear; uniform sampler2D tCityFar; uniform vec2 uCityHalf;
  vec3 cityMap( vec2 en ) {
    vec3 near = texture2D( tCityNear, en / ( 2.0 * uCityHalf.x ) + 0.5 ).rgb;
    vec3 far = texture2D( tCityFar, en / ( 2.0 * uCityHalf.y ) + 0.5 ).rgb;
    float reach = max( abs( en.x ), abs( en.y ) );
    return reach <= uCityHalf.x * 0.995 ? near : reach <= uCityHalf.y * 0.995 ? far : vec3( 0.0 );
  }
  /** 0 close by … 1 where a pixel spans several metres. */
  float cityFarness( vec2 en ) { return smoothstep( 1.1, 3.2, sqrt( max( length( dFdx( en ) ) * length( dFdy( en ) ), 1e-6 ) ) ); }
  bool cityIsWater( float cover, float farness ) { return cover > mix( 0.5, 0.985, farness ); }
`;

const shared = {
  /** The eye's white balance (white-balance.ts): the one shared uniform, multiplied into the output before tone mapping. */
  uWhiteBalance: whiteBalance,
  tDust: { value: null as Texture | null },
  uHasDust: { value: 0 },
  uDustCentre: { value: new Vector3() },
  uDustTopY: { value: 3.5 },
  uDustInsideR: { value: 4.4 },
  uDustColor: { value: CHALK.clone() },
  /** What the baked light is multiplied by: the eye's exposure for the room it is in (eye.ts: the room's exposure_scale
   * times its calibration_rgb's luminance, eased like an eye; the same in all three channels), on the building, inside and
   * out. Its colour (the calibration at unit luminance) is the white balance, on everything drawn (uWhiteBalance). */
  uBakeTint: { value: new Vector3(1, 1, 1) },
  /** The same for the surroundings (LIB_OUTDOOR): always the outdoors' own exposure; seen from a room they take uOutdoorGain
   * on top, as release 11 measured on the frames (main.ts outdoorGainOf). Their colour is the frame's white balance. */
  uBakeTintOut: { value: new Vector3(1, 1, 1) },
  /** The chosen sky on the baked light (release 14, sky-control.ts), on top of the eye's: the building's (where the eye is)
   * and the surroundings'. And how much of the live sun the baked walls take. 1, 1 and 0 for "filmed": no change. */
  uSkyTint: { value: new Vector3(1, 1, 1) },
  uSkyTintOut: { value: new Vector3(1, 1, 1) },
  uSunOnBake: { value: 0 },
  /** The night bake (baked.ts, the lamps alone): its lightmap on the lit copies (LIB_LAMPMAP) and its probe grids,
   * stacked in tLibProbes uLibLampUp texels above the day's. Each with how bright it is now; all 0 by day. */
  tLampMap: { value: null as Texture | null },
  uLampMapGain: { value: 0 },
  uLibLampUp: { value: 0 },
  uLampProbeGain: { value: 0 },
  /** The lit area's probe grids, every one in ONE 3D texture (baked.ts packProbes): uLibProbeN grids, each with its
   * bounds, resolution, first slice in the atlas, and whether it owns its bounds (a fragment inside one takes it). One
   * sampler for every grid: three's own grids took one each (5 Dec: 16 of 16 texture units on a runner's granite). */
  tLibProbes: { value: null as Data3DTexture | null },
  uLibProbeN: { value: 0 },
  uLibProbeAtlas: { value: new Vector3(1, 1, 1) },
  uLibProbeMin: { value: Array.from({ length: PROBE_GRIDS_MAX }, () => new Vector3()) },
  uLibProbeMax: { value: Array.from({ length: PROBE_GRIDS_MAX }, () => new Vector3()) },
  uLibProbeRes: { value: Array.from({ length: PROBE_GRIDS_MAX }, () => new Vector3(1, 1, 1)) },
  uLibProbeZ0: { value: Array.from({ length: PROBE_GRIDS_MAX }, () => 0) },
  uLibProbeOwns: { value: Array.from({ length: PROBE_GRIDS_MAX }, () => 0) },
  /** The Zaan's reflection (mirror.ts): its target, world → target UV, on/off, and how far the ripples bend it. */
  tMirror: { value: null as Texture | null },
  uMirrorMatrix: { value: new Matrix4() },
  uHasMirror: { value: 0 },
  uMirrorDistort: { value: 0.02 },
  /** How much of the fresnel the reflection gets: 1, physics (release 13). 1 Dec it was 0.6 with a body of 0.15 × the
   * footage-sampled colour, fitted at the grazing 2065/2058 views; looking down from the stage (2052 f90–130) that left
   * the water at 0.007 of the white rail on screen against the footage's 0.57 (docs/decisions.md#release-13-light §3). 0 shows the
   * water's own light alone (a check). */
  uMirrorStrength: { value: 1 },
  /** The waves' reflectance by view angle (water-fresnel.ts): the visible-facet mean Fresnel and the facets' plain mean,
   * for the default wave slope (`uWaveSlope` 0.9; a sweep of the slope leaves these at it). At the grazing 2058/2065 the
   * visible facets reflect ~0.56–0.69 of a flat mirror: the 1 Dec 0.6, now from the waves' own slope statistics. */
  uWaterFresVis: { value: waterFresnel.vis },
  uWaterFresMean: { value: waterFresnel.mean },
  /** The Zaan's own light, the same physical water as the bake's sky (blender/bake/white_balance_hdri.py --physical-zaan):
   * murky peat water returns ρ_peat of the light falling on it (linear, measured on IMG_2065 by the light lane), and
   * the surface the rest by fresnel: L = F·sky + (1 − F)·ρ_peat·E. The water's diffuse colour IS ρ_peat (the footage-
   * sampled basecolour already looked like the sky it reflects); the scene's light (sky, fill, sun) lights it. */
  // 8 Dec, with the city's higher views: (0.072, 0.064, 0.046) left it dark and olive seen from above (30° down
  // rendered (71,69,61); IMG_2065 reads (146,154,168) at 6° down where this rendered (124,133,143)). IMG_2052's look
  // down from the stage is a warm taupe, which under this preset's blue-grey sky is a near-neutral grey.
  uPeat: { value: new Vector3(0.097, 0.092, 0.084) },
  /** The wind's larger waves on the water (1 Dec): the ripple normal map again at `uWaveScale` of its tile, twice (turned
   * against each other), tilting the normal the fresnel and the reflection's bend use by `uWaveSlope`. Facets turned
   * towards the eye reflect less and show the dark water; turned away, more sky: the dark-and-light pattern of the
   * open water, kept at distances where the small ripples fade out (they shimmered there). */
  uWaveScale: { value: 1 / 6 },
  uWaveSlope: { value: 0.9 },
  /** Seen from a room, the outdoors its windows and doors show (the environment's materials, env-*: the ground, the
   * water, the reeds, the skyline; and the sky, sky.ts) is scaled to the room's camera exposure, as a phone exposed for
   * the interior and the windows near-blew (1 Dec). The building's own parts never take it. 1 outdoors; main.ts sets it
   * from the lit area. (By what a part is, not by where a room's probe grid reaches: on earlier bakes the ground floor's
   * grid stopped short of its window wall, and that wall was brightened 3x.) */
  uOutdoorGain: { value: 1 },
  /** A mip LOD bias on the model's UV-mapped maps (0: none; a check's comparison, 1 Dec: does softening the runner
   * faces' fine grain bring them to the frame's?). */
  uMipBias: { value: 0 },
  /** The reeds sway with the simulation's live wind (1 Dec; LIB_SWAY): where it blows (world x, z, unit), how fast at
   * their height (m/s), and the sway's clock (s; it stops while the machine is held still). main.ts sets them. */
  uWindDir: { value: new Vector2(1, 0) },
  uWindSpeed: { value: 0 },
  uSwayTime: { value: 0 },
  /** Aerial perspective (release 5, with the bake): the air between the eye and a surface, out = L T + H (1 - T)
   * with T = exp(-density * distance), in linear light before tone mapping. Density per metre (0: none) and H, the
   * haze's radiance (the horizon sky as displayed, through the tone mapping's inverse). environment.ts sets both from
   * the lighting preset's `aerial`. */
  uHazeDensity: { value: 0 },
  /** Metres of air before the haze starts: what's nearer was calibrated against the frames, which hold that air
   * already (and the lens's glare), so it starts out there (the bake, release 5). */
  uHazeStart: { value: 0 },
  /** Past uHazeFarFrom metres the air thickens at uHazeFarScale of that rate (release 14: main.ts sets it with the city,
   * and at 1 it changes nothing). */
  uHazeFarFrom: { value: 0 },
  uHazeFarScale: { value: 1 },
  /** The city's ground maps (render/city.ts): red = water. The river is drawn only where they say water, the city's
   * ground only where they say land, so no two surfaces ever share a pixel. uHasCity 0: no city, the water as before. */
  tCityNear: { value: null as Texture | null },
  tCityFar: { value: null as Texture | null },
  uCityHalf: { value: new Vector2(1024, 8192) },
  uHasCity: { value: 0 },
  /** The far shore in the water (release 5): the skyline's card, drawn in the mirror's pass (its camera below the
   * water's plane, uWaterY), keeps only this much of itself against the haze: across rippled water a far shore
   * reflects as a thin hazy band, not the card's sharp dark copy. */
  uWaterY: { value: -1e9 },
  // 0.25 with the release 5 air (lighting.json's aerial, 0.0013/m from 25 m): 2058's water median 143.0 against the footage's
  // 141.8 (0.15: 147.4; 0.35: 137.4). Without the air, 0.15 fitted (143.2; 0, the card left out as in release 3: 150.4).
  uShoreReflect: { value: 0.25 },
  /** What the far shore's reflection dilutes into: the sky round the horizon as the mirror holds it (sky.ts draws the
   * photo's sRGB numbers raw, so these are those numbers: its 3.8 degree stop, #b1bdcb). main.ts sets it from sky.ts. */
  uShoreSky: { value: new Vector3(0.694, 0.741, 0.796) },
  uHazeColor: { value: new Vector3(0.5, 0.58, 0.7) },
  /** The flutter's share (the sway's fastest part). Half (1 Dec, 2065's view, live wind ~4.5 m/s at the reeds): at the
   * full amount thin stalks flickered (pixels jumping > 24 and straight back: 0.168% of the reeds' per frame); at half,
   * 0.070%, against 0.057% with none. */
  uSwayFlutter: { value: 0.5 },
  /** 1: paint the projection coordinates; 2: the decoded albedo, unlit and untoned; 3: what uOutdoorGain scales, white;
   * 4: a UV-mapped material's texture density, raw for reading back: R = (log2(colour-map texels per screen pixel) + 4)
   * / 8 (below 0.5 the map is magnified), G = 1 inside the 0..1 chart, B = 1 on a camera-projected material (debug);
   * 5: the diffuse light arriving at each point, linear (irradiance: the bake's, else the live sky's); 6: its world position. */
  uDebug: { value: 0 },
  /** The detail blend's strength for every projected material (0 off; checks compare). */
  uDetailStrength: { value: 1 },
  /** The exploded view (explode.ts). uExplodeLight: how far the baked light, lightmaps and probes both, has given way to
   * the live sky and sun (a piece that has left the building isn't lit by where it stood). uExplodeOn: 1 while open, for
   * what is laid by world position to stay by where it was. Both 0 otherwise, and everything is exactly as without them. */
  uExplodeLight: { value: 0 },
  uExplodeOn: { value: 0 },
};
export const libraryExplode = { light: shared.uExplodeLight, on: shared.uExplodeOn };
export const libraryDebug = shared.uDebug;
/** The detail blend on camera-projected materials, 0..1 (window.__windmill.detail). */
export const libraryDetail = shared.uDetailStrength;
/** The room's exposure for what is seen out of it (uOutdoorGain). */
export const libraryOutdoorGain = shared.uOutdoorGain;
/** The UV-mapped maps' mip LOD bias (uMipBias). */
export const libraryMipBias = shared.uMipBias;
/** The live wind the reeds sway in (LIB_SWAY). */
export const libraryWind = { dir: shared.uWindDir, speed: shared.uWindSpeed, time: shared.uSwayTime, flutter: shared.uSwayFlutter };
/** The air's haze (uHazeDensity, uHazeColor). */
export const libraryHaze = { density: shared.uHazeDensity, color: shared.uHazeColor, start: shared.uHazeStart, farFrom: shared.uHazeFarFrom, farScale: shared.uHazeFarScale };
/** The city's ground maps, which the river reads too (render/city.ts sets them). */
export const libraryCity = { near: shared.tCityNear, far: shared.tCityFar, half: shared.uCityHalf, on: shared.uHasCity };
/** The far shore's reflection (uWaterY, uShoreReflect). */
export const libraryShore = { waterY: shared.uWaterY, keep: shared.uShoreReflect, sky: shared.uShoreSky };
/** The baked light's multiplier for the room the eye is in, and the outdoors' own (eye.ts sets them). */
export const libraryBakeTint = shared.uBakeTint;
export const libraryBakeTintOut = shared.uBakeTintOut;
/** The chosen sky on the baked light (uSkyTint, uSkyTintOut, uSunOnBake). */
export const librarySky = { tint: shared.uSkyTint, tintOut: shared.uSkyTintOut, sun: shared.uSunOnBake };
/** The night bake's uniforms (baked.ts sets them). */
export const libraryLamps = { map: shared.tLampMap, mapGain: shared.uLampMapGain, up: shared.uLibLampUp, probeGain: shared.uLampProbeGain };
/** The lit area's probe grids, packed in one texture (baked.ts sets them). */
export const libraryProbes = {
  texture: shared.tLibProbes, count: shared.uLibProbeN, atlas: shared.uLibProbeAtlas,
  min: shared.uLibProbeMin, max: shared.uLibProbeMax, res: shared.uLibProbeRes, z0: shared.uLibProbeZ0, owns: shared.uLibProbeOwns,
};
/** The water's mirror uniforms (main.ts feeds them from mirror.ts each frame). */
export const libraryMirror = { texture: shared.tMirror, matrix: shared.uMirrorMatrix, on: shared.uHasMirror, strength: shared.uMirrorStrength, peat: shared.uPeat, waveScale: shared.uWaveScale, waveSlope: shared.uWaveSlope };

/**
 * The probe grids' sampling (WP-23, baked.ts), from ONE 3D texture holding every grid of the lit area (packProbes): each
 * grid's 7 SH sub-volumes (three's layout, 1 padding slice at each end) stacked along z after the grid before it, at the
 * atlas's corner in x and y. Per grid: its bounds, resolution and first slice. Three's own grids took one sampler each.
 */
const PROBE_PARS = `
  #define LIB_PROBE_MAX ${PROBE_GRIDS_MAX}
  uniform highp sampler3D tLibProbes; uniform int uLibProbeN; uniform vec3 uLibProbeAtlas;
  uniform vec3 uLibProbeMin[ LIB_PROBE_MAX ]; uniform vec3 uLibProbeMax[ LIB_PROBE_MAX ]; uniform vec3 uLibProbeRes[ LIB_PROBE_MAX ];
  uniform float uLibProbeZ0[ LIB_PROBE_MAX ]; uniform float uLibProbeOwns[ LIB_PROBE_MAX ];
  uniform float uLibLampUp; uniform float uLampProbeGain;
  // three's getLightProbeGridIrradiance (lightprobes_pars_fragment), reading grid i's block of the atlas.
  vec3 libProbeIrradiance( int i, vec3 worldPos, vec3 worldNormal, float up ) {
    vec3 res = uLibProbeRes[ i ], lo = uLibProbeMin[ i ], range = uLibProbeMax[ i ] - lo;
    vec3 samplePos = worldPos + worldNormal * ( range / res ) * 0.5;
    vec3 uvw = clamp( ( samplePos - lo ) / range, 0.5 / res, 1.0 - 0.5 / res );
    vec2 xy = uvw.xy * res.xy / uLibProbeAtlas.xy;
    float padded = res.z + 2.0, z = uLibProbeZ0[ i ] + up + uvw.z * res.z + 1.0, depth = uLibProbeAtlas.z;
    vec4 s0 = texture( tLibProbes, vec3( xy, z / depth ) );
    vec4 s1 = texture( tLibProbes, vec3( xy, ( z + padded ) / depth ) );
    vec4 s2 = texture( tLibProbes, vec3( xy, ( z + 2.0 * padded ) / depth ) );
    vec4 s3 = texture( tLibProbes, vec3( xy, ( z + 3.0 * padded ) / depth ) );
    vec4 s4 = texture( tLibProbes, vec3( xy, ( z + 4.0 * padded ) / depth ) );
    vec4 s5 = texture( tLibProbes, vec3( xy, ( z + 5.0 * padded ) / depth ) );
    vec4 s6 = texture( tLibProbes, vec3( xy, ( z + 6.0 * padded ) / depth ) );
    vec3 c0 = s0.xyz, c1 = vec3( s0.w, s1.xy ), c2 = vec3( s1.zw, s2.x ), c3 = s2.yzw, c4 = s3.xyz;
    vec3 c5 = vec3( s3.w, s4.xy ), c6 = vec3( s4.zw, s5.x ), c7 = s5.yzw, c8 = s6.xyz;
    float x = worldNormal.x, y = worldNormal.y, zz = worldNormal.z;
    vec3 r = c0 * 0.886227;
    r += c1 * 2.0 * 0.511664 * y;
    r += c2 * 2.0 * 0.511664 * zz;
    r += c3 * 2.0 * 0.511664 * x;
    r += c4 * 2.0 * 0.429043 * x * y;
    r += c5 * 2.0 * 0.429043 * y * zz;
    r += c6 * ( 0.743125 * zz * zz - 0.247708 );
    r += c7 * 2.0 * 0.429043 * x * zz;
    r += c8 * 0.429043 * ( x * x - y * y );
    return max( r, vec3( 0.0 ) );
  }`;

/**
 * three's light chunk with its probe-grid block replaced by the atlas's: the grid that holds a fragment best applies
 * inside its bounds and up to 0.75 m beyond (sampling clamps to the outermost probes), fading to the live light over the
 * next 0.5 m, so a grid's edge never cuts a seam through a part (30 Nov: the runners-n grid's floor, 0.88 m up, cut
 * jagged dark patches across the bed and the runners). Where grids overlap, the one the fragment is deepest inside wins,
 * except that a room grid owning its bounds (the bake's per-room probes) wins for any fragment inside its bounds; on a
 * tie the earlier grid (packProbes keeps three's order: the main grid, then the room grids, the owning ones last). The
 * best grid is chosen first and sampled once. The cap's outside (LIB_CAP_SKIN, library.ts capSkin) takes no room grid.
 */
const GRID_BLOCK = /#if NUM_LIGHT_PROBE_GRIDS > 0[\s\S]*?#pragma unroll_loop_end[\s\S]*?#pragma unroll_loop_end\s*#endif/;
if (!GRID_BLOCK.test(ShaderChunk.lights_fragment_begin)) throw new Error("three's lights_fragment_begin changed: library.ts's probe-grid block no longer fits");
const LIGHTS_BEGIN = ShaderChunk.lights_fragment_begin.replace(GRID_BLOCK, `
  float libGridW = 0.0;
  float libGridSel = -1.0;
  vec3 libGridIrr = vec3( 0.0 );
  vec3 libGridLamps = vec3( 0.0 ); // the same grid's lamps-only light
  if ( uLibProbeN > 0 ) {
    vec3 probeWorldPos = ( ( vec4( geometryPosition, 1.0 ) - viewMatrix[ 3 ] ) * viewMatrix ).xyz;
    vec3 probeWorldNormal = transformNormalByInverseViewMatrix( geometryNormal, viewMatrix );
    vec3 sp = probeWorldPos + probeWorldNormal * ${probeNormalOffset};
    float libGridScore = -1.0;
    int libGrid = -1;
    for ( int i = 0; i < LIB_PROBE_MAX; i ++ ) {
      if ( i >= uLibProbeN ) break;
      #ifdef LIB_CAP_SKIN
        if ( uLibProbeOwns[ i ] > 0.5 ) continue;
      #endif
      vec3 lo = uLibProbeMin[ i ] - sp, hi = sp - uLibProbeMax[ i ];
      float outside = max( max( max( lo.x, hi.x ), max( lo.y, hi.y ) ), max( lo.z, hi.z ) );
      float w = 1.0 - smoothstep( 0.75, ${probeOuterFade}, outside );
      float score = w + ( outside < 0.0 ? 1.0 + min( - outside, 1.0 ) : 0.0 ) + ( outside < 0.0 && uLibProbeOwns[ i ] > 0.5 ? 4.0 : 0.0 );
      if ( w > 0.0 && score > libGridScore ) { libGridScore = score; libGridW = w; libGrid = i; }
    }
    if ( libGrid >= 0 ) libGridIrr = libProbeIrradiance( libGrid, probeWorldPos, probeWorldNormal, 0.0 );
    if ( libGrid >= 0 && uLampProbeGain > 0.0 ) libGridLamps = libProbeIrradiance( libGrid, probeWorldPos, probeWorldNormal, uLibLampUp ) * uLampProbeGain;
    libGridSel = float( libGrid );
  }`);

export class Triplanar extends MeshStandardMaterial {
  u = {
    uBoardCourses: { value: new Vector2() },
    uFaceTile: { value: new Vector2(1, 1) },
    uReliefRect: { value: new Vector4() }, uReliefDepth: { value: 0 },
    tReliefAtlas: { value: null as Texture | null }, uReliefReady: { value: 0 },
    tReedPhoto: { value: null as Texture | null }, uReedPhotoReady: { value: 0 },
    tReedSurface: { value: null as Texture | null },
    tBase: { value: null as Texture | null }, uHasBase: { value: 0 },
    tOrm: { value: null as Texture | null }, uHasOrm: { value: 0 },
    tNormal: { value: null as Texture | null }, uHasNormal: { value: 0 },
    tBasePrev: { value: null as Texture | null }, uHasBasePrev: { value: 0 },
    tOrmPrev: { value: null as Texture | null }, uHasOrmPrev: { value: 0 },
    /** The full tier's weight over the preview (crossfades 0 → 1 as it lands), and the normal map's. */
    uDetail: { value: 0 }, uNormalFade: { value: 0 },
    uTile: { value: 1 }, uNormalStrength: { value: 1 },
    uRough: { value: [0.7, 0.9] as [number, number] }, uMetal: { value: 0 },
    /** The colour multiplier, its value round the open pair, and where there is none (world x, z, full, gone). */
    uGain: { value: new Vector3(1, 1, 1) }, uGainChalk: { value: new Vector3(1, 1, 1) }, uGainPlain: { value: new Vector4(0, 0, -2, -1) }, // (-2,-1): nowhere
    /** All-over dust (the open pair's stones), 0..1. */
    uDustAll: { value: 0 },
    /** A projected material's detail partner (LibVariant.detail): its colour map, one repeat per metre of uDetailTile,
     * and its strength. */
    tDetailMap: { value: null as Texture | null }, uHasDetailMap: { value: 0 }, uDetailTile: { value: 1 }, uProjectionMapSize: { value: new Vector2() }, uDetailAmount: { value: 1 },
    /** On grain UVs (LIB_GRAIN_UV): TEXCOORD_2's tiles in the partner's (uv2_scale_m / the partner's scale_m). */
    uGrainScale: { value: new Vector2(1, 1) },
  };

  private args: [LibMaterial, LibVariant, number, boolean, boolean, boolean];
  /** Copies made while this (an alpha material) waited for its colour map: they show when it does. */
  private hiddenCopies: Triplanar[] = [];

  /**
   * A copy that shares this one's textures, crossfades and shader (the part highlight tints a copy; a baked area lights
   * a copy), so maps that land after the copy was made show on it too. MeshStandardMaterial.copy() resets `defines` to
   * { STANDARD: "" }: without its own (LIB_UV, LIB_ALPHA, LIB_WATER) every copy sampled triplanar, which tiled the info
   * plaque 2×2 and upside down and dropped every baked surface's own UVs (the model build, 30 Nov). The shader hook and
   * the program key are the copy's own (its constructor sets them from the same arguments).
   */
  override clone(): this {
    const c = new Triplanar(...this.args) as this;
    c.copy(this);
    c.defines = { ...this.defines };
    (c as { u: Triplanar["u"] }).u = this.u;
    if (!this.visible) this.hiddenCopies.push(c);
    return c;
  }

  /** Shown once its colour map has landed (an alpha material waits for it), with every copy made meanwhile. */
  show(): void {
    this.visible = true;
    for (const c of this.hiddenCopies) c.visible = true;
    this.hiddenCopies.length = 0;
  }

  /** `uv`: sample by the mesh's own TEXCOORD_0 (1 = one repeat), else triplanar at the library's tile size; `water`: the
   * Zaan, with the mirror. */
  constructor(lib: LibMaterial, v: LibVariant, dustAll: number, doubleSided = false, uv = false, water = false) {
    const roughness = v.roughness ?? lib.roughness;
    super({ color: new Color(v.color), roughness: (roughness[0] + roughness[1]) / 2, metalness: lib.metallic, ...(lib.double_sided || doubleSided ? { side: DoubleSide } : {}) });
    this.u.uTile.value = 1 / lib.scale_m[0];
    this.u.uNormalStrength.value = lib.normal_strength;
    this.u.uRough.value = roughness;
    this.u.uMetal.value = lib.metallic;
    this.u.uDustAll.value = dustAll;
    this.args = [lib, v, dustAll, doubleSided, uv, water];
    if (v.faceTileM) {
      this.u.uFaceTile.value.set(1 / v.faceTileM[0], 1 / v.faceTileM[1]);
      this.defines = { ...this.defines, LIB_FACE_TILE: "" };
    }
    if (v.diffuseGain) {
      this.u.uGain.value.fromArray(v.diffuseGain);
      this.u.uGainChalk.value.fromArray(v.tintByArea?.chalk ?? v.diffuseGain);
      const plain = v.tintByArea?.plain;
      if (plain) this.u.uGainPlain.value.set(plain[0], -plain[1], plain[2], plain[3]); // model y is world -z
      this.defines = { ...this.defines, LIB_GAIN: "" };
    }
    if (v.clearcoat) this.defines = { ...this.defines, USE_CLEARCOAT: "" };
    if (uv) this.defines = { ...this.defines, LIB_UV: "" };
    if (water) this.defines = { ...this.defines, LIB_WATER: "" };
    // Alpha (the reeds' cards cut out, the skyline blends): from the colour map's alpha. An alpha material stays hidden
    // until its first colour map lands, so a card never shows as an opaque rectangle meanwhile.
    if (v.alpha === "MASK" || v.alpha === "BLEND") {
      this.defines = { ...this.defines, LIB_ALPHA: "" };
      if (v.alpha === "MASK") { this.alphaTest = v.alpha_cutoff ?? 0.5; this.alphaToCoverage = true; }
      else { this.transparent = true; this.depthWrite = false; }
      this.visible = false;
    }
    this.customProgramCacheKey = () => (uv ? "library-v12-uv" : "library-v12-triplanar");
    this.onBeforeCompile = (sh) => {
      Object.assign(sh.uniforms, this.u, shared);
      sh.vertexShader = sh.vertexShader
        .replace("#include <common>", "#include <common>\nvarying vec3 vObjPos; varying vec3 vObjNormal; varying vec3 vWPos; varying vec3 vWNormal; varying vec2 vLibUv; varying vec3 vLibRest;\n#ifdef LIB_REED\nattribute vec3 reedOffset;\n#endif\nuniform vec2 uWindDir; uniform float uWindSpeed; uniform float uSwayTime; uniform float uSwayFlutter;\n#ifdef LIB_GRAIN_UV\n#ifndef USE_UV2\nattribute vec2 uv2;\n#endif\nvarying vec2 vLibGrain; uniform vec2 uGrainScale;\n#endif")
        // Object space in metres: the GLB is quantized (KHR_mesh_quantization), so raw positions are integers and the
        // metres live in the node's scale. Scaling by the model matrix's own scale keeps the maps fixed to each part.
        .replace("#include <begin_vertex>", "#include <begin_vertex>\nvec3 sc = vec3(length(modelMatrix[0].xyz), length(modelMatrix[1].xyz), length(modelMatrix[2].xyz));\nvObjPos = position * sc; vObjNormal = normalize(normal / sc); vWPos = (modelMatrix * vec4(position, 1.0)).xyz; vWNormal = normalize(mat3(modelMatrix) * (normal / sc)); vLibUv = uv;\n#ifdef LIB_REED\ntransformed -= reedOffset * smoothstep(5.5,9.5,distance(vWPos,cameraPosition));\n#endif\n#ifdef LIB_GRAIN_UV\nvLibGrain = uv2 * uGrainScale;\n#ifdef LIB_REED_ROLL\n" + reedRollLay + "\n#endif\n#endif")
        // The reeds sway (LIB_SWAY): their tips lean downwind with the drag (speed squared, at most 0.45 m), gust waves run
        // across the bed at the wind's own speed, and a light flutter; bent by height (V is 1 at the foot, 0 at the
        // tip), so the feet stay put. In world space, then back into the mesh's own (a batch's is the world's).
        .replace("#include <project_vertex>", `#ifdef LIB_SWAY
          {
            float swH = clamp( 1.0 - uv.y, 0.0, 1.1 ); swH *= swH;
            vec3 swP = ( modelMatrix * vec4( transformed, 1.0 ) ).xyz;
            float swS = uWindSpeed;
            float swLean = clamp( 0.012 * swS * swS, 0.0, 0.45 );
            float swWave = 0.5 + 0.5 * sin( ( dot( swP.xz, uWindDir ) - swS * uSwayTime ) * 0.55 );
            float swFlutter = sin( uSwayTime * 5.0 + dot( swP.xz, vec2( 3.1, 1.7 ) ) ) * ( 0.01 + 0.012 * swS ) * uSwayFlutter;
            vec3 swD = vec3( uWindDir.x, 0.0, uWindDir.y ) * ( swLean * ( 0.55 + 0.45 * swWave ) + swFlutter ) * swH;
            transformed += inverse( mat3( modelMatrix ) ) * swD;
            vWPos += swD;
          }
          #endif
          #include <project_vertex>`)
        // A skinned batch (batch.ts: the machinery merged across its moving groups) is placed by its bones: the world
        // position and normal come after skinning. Its object-space position is the bind pose, so only the UV-mapped
        // materials are skinned (triplanar reads object space).
        .replace("#include <skinning_vertex>", "#include <skinning_vertex>\nvec3 libRestPos = vWPos; vLibRest = libRestPos;\n#ifdef USE_SKINNING\nvWPos = (modelMatrix * vec4(transformed, 1.0)).xyz; vWNormal = normalize(mat3(modelMatrix) * objectNormal);\n#endif");
      sh.fragmentShader = sh.fragmentShader
        .replace("#include <common>", `#include <common>
          varying vec3 vObjPos; varying vec3 vObjNormal; varying vec3 vWPos; varying vec3 vWNormal; varying vec2 vLibUv;
          varying vec3 vLibRest; uniform float uExplodeOn;
          ${reliefDeclarations}
          #ifdef LIB_REED
            uniform sampler2D tReedSurface; uniform sampler2D tReedPhoto; uniform float uReedPhotoReady;
            ${reedPars}
          #endif
          uniform mat3 normalMatrix;
          uniform sampler2D tBase; uniform float uHasBase; uniform sampler2D tOrm; uniform float uHasOrm;
          uniform sampler2D tNormal; uniform float uHasNormal; uniform float uTile; uniform float uNormalStrength;
          uniform sampler2D tBasePrev; uniform float uHasBasePrev; uniform sampler2D tOrmPrev; uniform float uHasOrmPrev;
          uniform float uDetail; uniform float uNormalFade; uniform vec3 uBakeTint; uniform vec3 uBakeTintOut; uniform float uExplodeLight;
          uniform vec3 uSkyTint; uniform vec3 uSkyTintOut; uniform float uSunOnBake;
          ${PROBE_PARS}
          #ifdef LIB_OUTDOOR
            #define LIB_EYE uBakeTintOut
            #define LIB_TINT ( uBakeTintOut * uSkyTintOut )
          #else
            #define LIB_EYE uBakeTint
            #define LIB_TINT ( uBakeTint * uSkyTint )
          #endif
          #ifdef LIB_LAMPMAP
            uniform sampler2D tLampMap; uniform float uLampMapGain;
          #endif
          #ifdef LIB_WATER
            uniform sampler2D tMirror; uniform mat4 uMirrorMatrix; uniform float uHasMirror; uniform float uMirrorDistort; uniform float uMirrorStrength; uniform vec3 uPeat; uniform float uWaterFresVis[${FRESNEL_STEPS}]; uniform float uWaterFresMean[${FRESNEL_STEPS}];
            uniform float uWaveScale; uniform float uWaveSlope;
            ${CITY_WATER_GLSL}
          #endif
          #if defined( LIB_WATER ) || defined( LIB_GRASS )
            uniform float uHasCity;
            float libHash( vec2 p ) { return fract( sin( dot( p, vec2( 127.1, 311.7 ) ) ) * 43758.5453 ); }
            float libNoise( vec2 p ) { vec2 i = floor( p ), f = fract( p ); f = f * f * ( 3.0 - 2.0 * f );
              return mix( mix( libHash( i ), libHash( i + vec2( 1, 0 ) ), f.x ), mix( libHash( i + vec2( 0, 1 ) ), libHash( i + vec2( 1, 1 ) ), f.x ), f.y ); }
          #endif
          uniform vec2 uRough; uniform float uMetal; uniform float uDustAll; uniform float uOutdoorGain; uniform float uMipBias;
          uniform float uHazeDensity; uniform vec3 uHazeColor; uniform float uHazeStart; uniform float uHazeFarFrom; uniform float uHazeFarScale; uniform float uWaterY; uniform float uShoreReflect; uniform vec3 uShoreSky;
          #ifdef LIB_GRAIN_UV
            varying vec2 vLibGrain;
          #endif
          uniform sampler2D tDetailMap; uniform float uHasDetailMap; uniform float uDetailTile; uniform vec2 uProjectionMapSize; uniform float uDetailAmount; uniform float uDetailStrength;
          uniform float uDebug; uniform sampler2D tDust; uniform float uHasDust; uniform vec3 uDustCentre; uniform float uDustTopY; uniform float uDustInsideR; uniform vec3 uDustColor;
          uniform vec3 uGain; uniform vec3 uGainChalk; uniform vec4 uGainPlain;
          vec3 triW(vec3 n) { vec3 w = pow(abs(n), vec3(4.0)); return w / (w.x + w.y + w.z); }
          vec4 tri(sampler2D t, vec3 p, vec3 w) { return texture2D(t, p.zy) * w.x + texture2D(t, p.xz) * w.y + texture2D(t, p.xy) * w.z; }
          #if defined( LIB_SKYLINE ) && defined( LIB_UV )
            // The skyline's card reads its map in rows (SKY_ROWS): the gradients come from the card's own UVs, so the
            // filtering never sees a row's seam.
            #define LIBTEX(t) textureGrad(t, libParallaxUv, libSkyGx, libSkyGy)
          #elif defined( LIB_UV )
            #define LIBTEX(t) texture2D(t, libParallaxUv, uMipBias)
          #else
            #define LIBTEX(t) tri(t, tp, tw)
          #endif`)
        .replace("#include <map_fragment>", `#include <map_fragment>
          vec2 libParallaxUv = vLibUv;
          ${reliefMapping}
          #if defined( LIB_SKYLINE ) && defined( LIB_UV )
            ${skyRows}
          #endif
          vec3 tw = triW(normalize(vObjNormal));
          vec3 tp = vObjPos * uTile;
          // The water's ripples fade where a pixel spans too much of their tile: at grazing angles the view runs along many
          // tiles in depth within one pixel, more than the filtering can average, and they shimmered into stripes.
          float libRipple = 1.0;
          #ifdef LIB_WATER
            if ( uHasCity > 0.5 ) {
              // The map's land is the city ground's (render/city.ts, the exact complement of this test).
              vec2 libEn = vec2( vWPos.x, - vWPos.z );
              if ( ! cityIsWater( cityMap( libEn ).r, cityFarness( libEn ) ) ) discard;
            }
            #ifdef LIB_UV
              vec2 libRip = vLibUv;
            #else
              vec2 libRip = tp.xz;
            #endif
            float libSpan = max( length( dFdx( libRip ) ), length( dFdy( libRip ) ) );
            libRipple = 1.0 - smoothstep( 0.02, 0.08, libSpan );
            // The wind's waves: the same map, larger, twice (the second turned and scaled, so their tiling doesn't line
            // up), faded the same way at their own scale. Their slopes, in the water's plane (it is level).
            vec2 libWaveA = libRip * uWaveScale, libWaveB = mat2( 0.8, -0.6, 0.6, 0.8 ) * libRip * ( uWaveScale * 1.37 );
            float libWaveFade = 1.0 - smoothstep( 0.02, 0.08, libSpan * uWaveScale * 1.37 );
            vec2 libWave = ( texture2D( tNormal, libWaveA ).xy + texture2D( tNormal, libWaveB ).xy - 1.0 ) * uWaveSlope * libWaveFade * step( 0.5, uHasNormal ); // flat until the map lands
            // With the city (release 14): where those have faded, a longer swell of the same map, which stays above a pixel
            // five times further, so the wind's roughness carries to the far bank instead of the river turning to glass.
            float libFarFade = uHasCity * ( 1.0 - libWaveFade ) * ( 1.0 - smoothstep( 0.02, 0.09, libSpan * uWaveScale * 0.23 ) ) * step( 0.5, uHasNormal );
            libWave += ( texture2D( tNormal, mat2( 0.92, 0.39, -0.39, 0.92 ) * libRip * ( uWaveScale * 0.23 ) ).xy * 2.0 - 1.0 ) * uWaveSlope * 0.6 * libFarFade;
          #endif
          // The full maps over the preview (or the material's colour before the preview lands), crossfading by uDetail.
          vec4 libBase;
          if (uHasBase > 0.5 && uDetail >= 0.999) libBase = LIBTEX(tBase);
          else {
            vec4 lowB = uHasBasePrev > 0.5 ? LIBTEX(tBasePrev) : vec4(diffuseColor.rgb, 1.0);
            libBase = uHasBase > 0.5 ? mix(lowB, LIBTEX(tBase), uDetail) : lowB;
          }
          diffuseColor.rgb = libBase.rgb;
          #ifdef LIB_GAIN
          {
            float gainChalk = 1.0 - smoothstep(1.2, 4.5, length(vWPos.xz - uDustCentre.xz));
            float gainPlain = 1.0 - smoothstep(uGainPlain.z, uGainPlain.w, length(vWPos.xz - uGainPlain.xy));
            diffuseColor.rgb *= mix(mix(uGain, uGainChalk, gainChalk), vec3(1.0), gainPlain);
          }
          #endif
          #ifdef LIB_ALPHA
            diffuseColor.a *= libBase.a;
          #endif
          #if defined(LIB_PROJECTED) && !defined(LIB_REED)
            // The detail blend (release 6): close up, a projection's atlas is magnified (2051's deck: one texel over ~7
            // pixels at the phone tier) and smears. Its tileable partner adds the luminance detail finer than one
            // projection texel: the partner as the screen sees it over the partner low-passed to a projection texel
            // (the same gradients scaled by k). Where the projection isn't magnified k = 1, the two are one sample and
            // the ratio is exactly 1. It scales all three channels alike: the projection's colour (chroma) is kept.
            if (uHasDetailMap > 0.5 && uDetailStrength * uDetailAmount > 0.0) {
              vec2 libPs = uHasBase > 0.5 ? vec2(textureSize(tBase, 0)) : vec2(textureSize(tBasePrev, 0));
              if (uProjectionMapSize.x > 0.0) libPs = uProjectionMapSize;
              float libPpp = max(length(dFdx(vLibUv * libPs)), length(dFdy(vLibUv * libPs))); // projection texels per pixel
              // The partner along the part's real grain (its TEXCOORD_2, in the partner's tiles); without it, on the
              // surface's dominant plane in object space at the partner's size (a deck's grain then runs one fixed way).
              #ifdef LIB_GRAIN_UV
                vec2 libDq = vLibGrain;
              #else
                vec3 libAn = abs(vObjNormal);
                vec2 libDq = (libAn.x > libAn.y && libAn.x > libAn.z ? vObjPos.zy : (libAn.y > libAn.z ? vObjPos.xz : vObjPos.xy)) * uDetailTile;
              #endif
              vec2 libGx = dFdx(libDq), libGy = dFdy(libDq);
              float libK = max(1.0, 1.0 / max(libPpp, 1e-4));
              float libHi = dot(textureGrad(tDetailMap, libDq, libGx, libGy).rgb, vec3(0.2126, 0.7152, 0.0722));
              float libLo = dot(textureGrad(tDetailMap, libDq, libGx * libK, libGy * libK).rgb, vec3(0.2126, 0.7152, 0.0722));
              diffuseColor.rgb *= mix(1.0, clamp((libHi + 0.02) / (libLo + 0.02), 0.5, 2.0), uDetailStrength * uDetailAmount);
            }
          #endif
          ${albedoGainFragment}
          ${reedFragment}
          vec4 orm;
          if (uHasOrm > 0.5 && uDetail >= 0.999) orm = LIBTEX(tOrm);
          else {
            vec4 lowO = uHasOrmPrev > 0.5 ? LIBTEX(tOrmPrev) : vec4(1.0, 0.5, uMetal, 1.0);
            orm = uHasOrm > 0.5 ? mix(lowO, LIBTEX(tOrm), uDetail) : lowO;
          }
          #ifdef LIB_RELIEF
            orm.r *= mix(1.0,relief.g,reliefAmount);
            orm.g = mix(orm.g,relief.b,0.22*reliefAmount);
          #endif
          #ifdef LIB_REED
            orm.r *= mix(1.0,reed.a,reedNear*0.74);
          #endif
          float libHasOrm = max(uHasOrm, uHasOrmPrev);
          // Chalk dust: below the stage, on up-facing surfaces and in crevices, thickest round the open pair.
          // (In the exploded view a part keeps the dust that lay on it where it stood.)
          vec3 dustAt = uExplodeOn > 0.5 ? vLibRest : vWPos;
          float below = (1.0 - smoothstep(uDustTopY - 0.4, uDustTopY, dustAt.y)) * (1.0 - smoothstep(uDustInsideR - 0.4, uDustInsideR, length(dustAt.xz)));
          float near = 1.0 - smoothstep(1.2, 4.5, length(dustAt.xz - uDustCentre.xz));
          float up = clamp((normalize(vWNormal).y - 0.3) / 0.55, 0.0, 1.0);
          float pattern = uHasDust > 0.5 ? tri(tDust, dustAt * 0.5, triW(vWNormal)).a : 0.75;
          float crevice = 1.0 - orm.r;
          float dust = below * clamp(up * up * (0.15 + 0.6 * near) * (0.4 + 0.8 * pattern) + crevice * 0.12 * near + uDustAll * near * (0.5 + 0.5 * pattern), 0.0, 0.9);
          #ifdef LIB_NODUST
            dust = 0.0; // the feed's charge (it IS the material), and the photographs (the dust is in them)
          #endif
          diffuseColor.rgb = mix(diffuseColor.rgb, uDustColor, dust);
          // With the city (release 14): the winter field of the frames. IMG_2065's grass is straw, sRGB (121,109,88) and
          // mottled (RMS 21), where the tile alone gave an even olive, (110,115,102) and 12.
          #ifdef LIB_GRASS
            if ( uHasCity > 0.5 ) {
              float libFoot = length( fwidth( vWPos.xz ) );
              float libTuft = mix( 0.5, libNoise( vWPos.xz * 3.1 ), clamp( 1.4 - libFoot * 3.0, 0.0, 1.0 ) );
              float libStraw = smoothstep( 0.32, 0.68, libNoise( vWPos.xz / 2.6 ) * 0.65 + libNoise( vWPos.xz / 9.0 ) * 0.35 );
              diffuseColor.rgb *= mix( vec3( 0.84, 0.72, 0.66 ), vec3( 1.6, 1.06, 0.82 ), libStraw ) * ( 0.6 + 0.8 * libTuft );
            }
          #endif
          #ifdef LIB_UV
            if (abs(uDebug - 1.0) < 0.5) diffuseColor.rgb = vec3(fract(vLibUv), 0.0);
          #else
            if (abs(uDebug - 1.0) < 0.5) diffuseColor.rgb = fract(tp);
          #endif`)
        .replace("#include <roughnessmap_fragment>", `#include <roughnessmap_fragment>
          if (libHasOrm > 0.5) roughnessFactor = clamp(orm.g, uRough.x, uRough.y);
          roughnessFactor = mix(roughnessFactor, 0.97, dust);`)
        .replace("#include <metalnessmap_fragment>", `#include <metalnessmap_fragment>
          if (libHasOrm > 0.5) metalnessFactor = uMetal * orm.b;
          metalnessFactor *= 1.0 - dust;`)
        .replace("#include <normal_fragment_maps>", `#include <normal_fragment_maps>
          #ifdef LIB_UV
          if (uHasNormal > 0.5) {
            // No tangents in the GLB: a cotangent frame from screen derivatives (view space).
            vec2 luv = libParallaxUv;
            vec3 q0 = dFdx(-vViewPosition), q1 = dFdy(-vViewPosition);
            vec2 st0 = dFdx(luv), st1 = dFdy(luv);
            vec3 N = normalize(nonPerturbedNormal);
            vec3 q1p = cross(q1, N), q0p = cross(N, q0);
            vec3 T = q1p * st0.x + q0p * st1.x, B = q1p * st0.y + q0p * st1.y;
            float det = max(dot(T, T), dot(B, B));
            float sc = det == 0.0 ? 0.0 : inversesqrt(det);
            vec3 mapN = texture2D(tNormal, luv).xyz * 2.0 - 1.0;
            mapN.xy *= uNormalStrength * uNormalFade * libRipple * (1.0 - 0.6 * dust);
            normal = normalize(mat3(T * sc, B * sc, N) * mapN);
          }
          #else
          if (uHasNormal > 0.5) {
            vec3 n0 = normalize(vObjNormal);
            vec3 tnX = texture2D(tNormal, tp.zy).xyz * 2.0 - 1.0;
            vec3 tnY = texture2D(tNormal, tp.xz).xyz * 2.0 - 1.0;
            vec3 tnZ = texture2D(tNormal, tp.xy).xyz * 2.0 - 1.0;
            float ns = uNormalStrength * uNormalFade * libRipple * (1.0 - 0.6 * dust);
            tnX.xy *= ns; tnY.xy *= ns; tnZ.xy *= ns;
            // Whiteout blend (Golus): each projection's normal swizzled into object space.
            tnX = vec3(tnX.xy + n0.zy, abs(tnX.z) * n0.x);
            tnY = vec3(tnY.xy + n0.xz, abs(tnY.z) * n0.y);
            tnZ = vec3(tnZ.xy + n0.xy, abs(tnZ.z) * n0.z);
            vec3 objN = normalize(tnX.zyx * tw.x + tnY.xzy * tw.y + tnZ.xyz * tw.z);
            normal = normalize(normalMatrix * objN);
            #ifdef DOUBLE_SIDED
              normal *= faceDirection;
            #endif
          }
          #endif
          ${reedNormals}
          ${reliefNormals}`)
        // Baked light (WP-23, baked.ts): a lightmapped copy takes its diffuse light from its lightmap, anything else inside
        // a baked probe grid from that grid; there the live sun, sky fill and ambient are off (the bake has them), and the
        // sky's reflections are only as bright as the baked light (dark inside the mill).
        // The Zaan's diffuse colour is its peat water's (uPeat), whatever its maps say.
        .replace("#include <lights_physical_fragment>", `
          #ifdef LIB_WATER
            diffuseColor.rgb = uPeat;
          #endif
          #include <lights_physical_fragment>`)
        .replace("#include <lights_fragment_begin>", `${LIGHTS_BEGIN}
          #ifdef USE_LIGHTMAP
            // The live light off, unless the exploded view is open: then the bake gives way to it by uExplodeLight.
            irradiance *= uExplodeLight;
            vec3 libLive = irradiance;
            float libSun = max( uExplodeLight, uSunOnBake );
            reflectedLight.directDiffuse *= libSun; reflectedLight.directSpecular *= libSun;
          #else
            libGridW *= 1.0 - uExplodeLight;
            if ( libGridW > 0.0 ) {
              irradiance = mix( irradiance, libGridIrr * LIB_TINT + libGridLamps * LIB_EYE, libGridW );
              // The grid holds the filmed sky's light; under a chosen sky the live sun still falls on it from outside.
              float libShade = libGridW * ( 1.0 - uSunOnBake );
              reflectedLight.directDiffuse *= 1.0 - libShade; reflectedLight.directSpecular *= 1.0 - libShade;
            }
          #endif`)
        .replace("#include <lights_fragment_maps>", `#include <lights_fragment_maps>
          vec3 libLightIn = irradiance; // set below: the diffuse light arriving (debug 5)
          {
            float libBaked = 0.0;
            #ifdef USE_LIGHTMAP
              libBaked = 1.0 - uExplodeLight;
              vec3 libLampIn = vec3( 0.0 );
              #ifdef LIB_LAMPMAP
                libLampIn = texture2D( tLampMap, vLightMapUv ).rgb * uLampMapGain;
              #endif
              // The lightmaps' light alone is tinted: the day's by the sky too, the lamps' by the eye only.
              irradiance = libLive + ( ( irradiance - libLive ) * LIB_TINT + libLampIn * LIB_EYE ) * libBaked;
            #else
              libBaked = libGridW;
            #endif
            if ( libBaked > 0.0 ) {
              float bakedLum = dot( irradiance, vec3( 0.2126, 0.7152, 0.0722 ) );
              float envLum = max( dot( iblIrradiance, vec3( 0.2126, 0.7152, 0.0722 ) ), 1e-4 );
              radiance *= mix( 1.0, clamp( bakedLum / envLum, 0.0, 1.0 ), libBaked );
              iblIrradiance *= 1.0 - libBaked;
            }
            libLightIn = irradiance;
          }`)
        // The water (LIB_WATER): the mirror (mirror.ts) mixed in by fresnel, bent by the ripples' normals.
        .replace("#include <opaque_fragment>", `
          // The air between the eye and this surface (aerial perspective): from the camera drawing it, so in the water's
          // mirror pass it is the whole reflected path. Not on the skyline's photo card (LIB_NOHAZE): its haze is in it.
          #ifdef LIB_NOHAZE
            float libHaze = 1.0;
          #else
            float libFar = length( vWPos - cameraPosition );
            float libHaze = exp( - uHazeDensity * max( min( libFar, uHazeFarFrom ) + max( libFar - uHazeFarFrom, 0.0 ) * uHazeFarScale - uHazeStart, 0.0 ) );
          #endif
          vec3 libHazeColor = uHazeColor;
          #ifdef LIB_SKYLINE
            // In the water's mirror (its camera below the plane): the far shore as rippled water shows it, mostly the sky
            // round the horizon as the mirror holds it.
            if ( cameraPosition.y < uWaterY ) { libHaze = uShoreReflect; libHazeColor = uShoreSky; }
          #endif
          #define LIB_HAZED(c) mix( libHazeColor, (c), libHaze )
          // The outdoors (an environment material) takes the room's exposure (uOutdoorGain); the building never does.
          #ifdef LIB_OUTDOOR
            float libOut = uOutdoorGain;
          #else
            float libOut = 1.0;
          #endif
          // Gained light stops short of white: 1.28 tone-maps (Neutral, exposure 0.92) to ~245 sRGB, so a near-blown
          // window never clips (the 2053 frame clips none of it); what was already brighter stays as it was.
          #define LIB_GAINED(c) ( libOut > 1.0 ? min( (c) * libOut, max( (c), vec3( 1.28 ) ) ) : (c) )
          #ifdef LIB_WATER
            if ( uHasMirror > 0.5 ) {
              vec3 nW = normalize( normal );
              // The waves' normal, in view space (the water is level: its slopes are along world x and z).
              vec3 nWave = normalize( ( viewMatrix * vec4( normalize( vec3( libWave.x, 1.0, libWave.y ) ), 0.0 ) ).xyz );
              vec2 bend = ( nW - normalize( nonPerturbedNormal ) ).xy * uMirrorDistort + ( nWave - normalize( nonPerturbedNormal ) ).xy * 0.06;
              vec4 mc = uMirrorMatrix * vec4( vWPos, 1.0 );
              // Out on the wide river (past the water calibrated against the frames): the reflection shivers where a pixel
              // can still show it, and long wind lanes ruffle it. Fixed to the water, so a still camera sees no crawl.
              float libOpen = uHasCity * smoothstep( 35.0, 90.0, length( vWPos.xz ) );
              float libWob = ( 1.0 - smoothstep( 0.15, 0.7, length( fwidth( vWPos.xz ) ) ) ) * libOpen;
              bend.y += ( libNoise( vWPos.xz * vec2( 0.55, 1.3 ) ) - 0.5 ) * 0.012 * libWob;
              mc.xy += bend * mc.w;
              vec2 libLaneAt = vec2( dot( vWPos.xz, vec2( 0.94, 0.34 ) ), dot( vWPos.xz, vec2( -0.34, 0.94 ) ) );
              float libLane = smoothstep( 0.48, 0.72, 0.65 * libNoise( libLaneAt / vec2( 70.0, 14.0 ) ) + 0.35 * libNoise( libLaneAt / vec2( 23.0, 5.5 ) ) ) * libOpen;
              // Where the waves are finer than a pixel they can't be drawn, but they still stretch what the water mirrors
              // up and down: the reflection is read along a vertical footprint, longer in a wind lane. (With the city the
              // mirror's target carries mipmaps for it; without, this is the plain lookup.)
              vec2 libAt = mc.xy / mc.w;
              float libStretch = uHasCity * ( 1.0 - libWaveFade ) * ( 0.016 + 0.034 * libLane );
              vec3 refl = textureGrad( tMirror, libAt, dFdx( libAt ), dFdy( libAt ) + vec2( 0.0, libStretch ) ).rgb;
              refl = mix( refl, uHazeColor * uWhiteBalance * 0.74, libLane * 0.35 );
              // The reflectance (water-fresnel.ts): the waves' visible-facet Fresnel for this view, each pixel lighter or
              // darker by its own wave facet's Fresnel against the facets' plain mean; where the waves fade under a pixel,
              // the visible-facet value itself. From the waves' normal: the small ripples' would swing with every crest.
              float cosV = clamp( dot( normalize( vViewPosition ), nWave ), 0.0, 1.0 );
              float cosFlat = clamp( dot( normalize( vViewPosition ), normalize( nonPerturbedNormal ) ), 0.0, 1.0 );
              float fx = cosFlat * ${FRESNEL_STEPS - 1}.0; int fi = min( int( fx ), ${FRESNEL_STEPS - 2} ); float ff = fx - float( fi );
              float fVis = mix( uWaterFresVis[ fi ], uWaterFresVis[ fi + 1 ], ff );
              float fMean = mix( uWaterFresMean[ fi ], uWaterFresMean[ fi + 1 ], ff );
              float fFacet = 0.02 + 0.98 * pow( 1.0 - cosV, 5.0 ), fFlat = 0.02 + 0.98 * pow( 1.0 - cosFlat, 5.0 );
              float fres = fVis * fFacet / mix( fFlat, fMean, max( libWaveFade * step( 0.5, uHasNormal ), libFarFade ) );
              // The water's own light is what its peat scatters from inside (its diffuse, ρ_peat); every reflection is the
              // mirror's, weighted by the fresnel alone: L = (1 − F)·body + F·sky.
              // Its standard specular reflected the sky a second time: the darks where the mill is mirrored lifted to
              // grey (1 Dec, 2065: the water's p10 luma 102 against the footage's 50, its p90 147 against the footage's 165).
              // The mirror's image was drawn with the gain already (the same shader): only the body takes it here. It carries
              // the white balance too (every draw does, a render target's included), so it is divided out here: the whole
              // takes it once, below, before the tone mapping.
              // The reflection carries its own air (the mirror's camera saw the whole path); the body takes this one's.
              outgoingLight = mix( LIB_GAINED( LIB_HAZED( totalDiffuse ) ), refl / uWhiteBalance, clamp( fres * uMirrorStrength, 0.0, 1.0 ) );
            } else {
              outgoingLight = LIB_GAINED( LIB_HAZED( outgoingLight ) );
            }
          #else
            outgoingLight = LIB_GAINED( LIB_HAZED( outgoingLight ) );
          #endif
          #include <opaque_fragment>`)
        // 2: the albedo as decoded, unlit and untoned (tools/colour.mjs checks the textures' decode with it).
        .replace("#include <dithering_fragment>", `#include <dithering_fragment>
          if (uDebug > 1.5 && uDebug < 2.5) gl_FragColor = linearToOutputTexel(vec4(diffuseColor.rgb, 1.0));
          #ifdef LIB_OUTDOOR
            if (uDebug > 2.5 && uDebug < 3.5) gl_FragColor = vec4(1.0);
          #else
            if (uDebug > 2.5 && uDebug < 3.5) gl_FragColor = vec4(vec3(0.0), 1.0);
          #endif
          if (uDebug > 3.5 && uDebug < 4.5) {
            #ifdef LIB_UV
              vec2 libTs = vec2(textureSize(tBase, 0)) * step(0.5, uHasBase) + vec2(textureSize(tBasePrev, 0)) * (1.0 - step(0.5, uHasBase));
              float libTpp = max(length(dFdx(vLibUv * libTs)), length(dFdy(vLibUv * libTs)));
              float libIn = step(0.0, vLibUv.x) * step(vLibUv.x, 1.0) * step(0.0, vLibUv.y) * step(vLibUv.y, 1.0);
              #ifdef LIB_PROJECTED
                float libProj = 1.0;
              #else
                float libProj = 0.0;
              #endif
              gl_FragColor = vec4(clamp((log2(max(libTpp, 1e-6)) + 4.0) / 8.0, 0.0, 1.0), libIn, libProj, 1.0);
            #else
              gl_FragColor = vec4(0.0, 0.0, 0.0, 1.0);
            #endif
          }
          // 5: the diffuse light arriving at the point, linear (the bake's or the live sky's; not the sun's direct light, the
          // textures' occlusion or the view); 6: its world position (alpha 2). Read from a float target (tools/walk-light.mjs).
          if (uDebug > 4.5 && uDebug < 5.5) gl_FragColor = vec4(libLightIn, 1.0);
          if (uDebug > 5.5 && uDebug < 6.5) gl_FragColor = vec4(vWPos, 2.0);
          if (uDebug > 6.5 && uDebug < 7.5) gl_FragColor = vec4(normalize(vWNormal) * (gl_FrontFacing ? 1.0 : -1.0), 2.0);
          // 8: which probe grid lights the point (packProbes' order; Okabe-Ito: none black, 0 grey, 1 blue, 2 vermilion,
          // 3 yellow, 4 green, 5 sky blue, 6+ pink), darker where it is blended out (libGridW < 1). tools/probe-map.mjs.
          if (uDebug > 7.5 && uDebug < 8.5) {
            vec3 gc = libGridSel < -0.5 ? vec3(0.0) : libGridSel < 0.5 ? vec3(0.6) : libGridSel < 1.5 ? vec3(0.0, 0.447, 0.698)
              : libGridSel < 2.5 ? vec3(0.835, 0.369, 0.0) : libGridSel < 3.5 ? vec3(0.941, 0.894, 0.259) : libGridSel < 4.5 ? vec3(0.0, 0.62, 0.451)
              : libGridSel < 5.5 ? vec3(0.337, 0.706, 0.914) : vec3(0.8, 0.475, 0.655);
            gl_FragColor = vec4(gc * (0.35 + 0.65 * libGridW), 1.0);
          }`)
        .replace("#include <aomap_fragment>", `#include <aomap_fragment>
          if (libHasOrm > 0.5) { reflectedLight.indirectDiffuse *= orm.r; reflectedLight.indirectSpecular *= orm.r; }`);
      if (this.defines?.LIB_STAGE_BOARD !== undefined) applyBoardShader(sh);
      if (v.faceTileM) {
        sh.vertexShader = sh.vertexShader
          .replace("#include <common>", "#include <common>\nuniform vec2 uFaceTile; uniform float uExplodeOn;")
          .replace("#include <project_vertex>", `// Laid by where it stands, and in the exploded view by where it stood (or the boards would slide on it).
            vec3 faceAt = uExplodeOn > 0.5 ? libRestPos : vWPos;
            vec2 face = vWNormal.xz;
            if (dot(face,face)<0.12) face=faceAt.xz;
            vec2 along = normalize(vec2(-face.y,face.x));
            vLibUv = vec2(dot(faceAt.xz,along),faceAt.y)*uFaceTile;
            #include <project_vertex>`);
      }
      if (v.clearcoat) applyRainCoat(sh, v);
      // The white balance, on everything this draws (light, reflections, the air), before the tone mapping: last, after
      // every other edit (the rain coat's included). The debug outputs above replace gl_FragColor after it, so they never
      // take it (debug 5 stays the light arriving, pre-balance).
      sh.fragmentShader = injectWhiteBalance(sh.fragmentShader);
    };
  }
}

export const dustUniforms = {
  uDustCentre: shared.uDustCentre,
  uDustTopY: shared.uDustTopY,
  uDustInsideR: shared.uDustInsideR,
  tDust: shared.tDust,
  uHasDust: shared.uHasDust,
};

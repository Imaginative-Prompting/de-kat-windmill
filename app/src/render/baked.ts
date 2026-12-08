// WP-23: the bake's baked light (app/public/bake/), in the app.
// - Probes: each area's grids of L2 spherical-harmonic probes (Cycles) are packed into ONE 3D texture (packProbes), filled
//   from probes.json directly (no GPU bake), with each grid's bounds as uniforms (library.ts's libraryProbes). The lit
//   area's grids are on: a fragment in their reach takes its light from them, per pixel, so the machinery and everything
//   unbaked round the camera is lit by the bake's light (library.ts drops the live sun, sky fill and ambient there and
//   fades to them at a grid's edge). Release 12's whole-mill bake is one area, always lit: one exposure everywhere, so
//   nothing swaps as the camera moves; the eye's adaptation to each room is eye.ts's.
// - Lightmaps: the area the camera is in swaps its static units (tools/bake-static.ts: part × library material, on the
//   shipped surface) for copies with their lightmap UVs, in the same library materials plus that area's lightmap, batched.
//   A shipped batch (batch.ts) that holds some of those units is hidden while the area is lit, and a remainder batch of
//   its other members drawn instead, so views with no area lit cost no extra draws. One area lights at a time: each was
//   exposure-matched to the footage of it.
// - Night (release 14): bake/<area>-lamps/ is the same atlas lit by the lamps alone (bake_area.py --lamps-only). It is
//   asked for by name when the sky is at night, never by day: its lightmap goes on the same copies and its probe grids
//   above the day's in the same texture. A release without it keeps the night the sky draws on the day bake.

import { Box3, ClampToEdgeWrapping, Data3DTexture, DataUtils, Group, HalfFloatType, LinearFilter, RGBAFormat, SRGBColorSpace, Vector3 } from "three";
import type { Material, Mesh, Object3D, Texture, WebGLRenderer } from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import type { KTX2Loader } from "three/examples/jsm/loaders/KTX2Loader.js";
import { MeshoptDecoder } from "three/examples/jsm/libs/meshopt_decoder.module.js";
import { LoadError, fetchBytes, fetchJson } from "../model/fetch.ts";
import { nodeName } from "../model/mill.ts";
import { HIDDEN_LAYER, batchMeshes, mergeInto } from "./batch.ts";
import { PROBE_GRIDS_MAX, ktx2For, libraryLamps, libraryProbes } from "./library.ts";
import type { Tier } from "./library.ts";

interface Manifest {
  area: string;
  lamps_only?: boolean;
  /** The export it was baked from, and its lightmap atlas as a hash (areas_io.uv_layout_sha256). */
  source_glb_sha256?: string;
  uv_atlas?: { layout_sha256?: string };
  /** calibration_rgb: the area's colour balance to the footage (per channel, on top of its scalar calibration). */
  /** calibration_scale: how much its baked light was scaled to match the footage of the room (main.ts: the rooms'
   * relative camera exposure, for the windows' gain). */
  exposure?: { calibration_rgb?: [number, number, number]; calibration_scale?: number };
  lightmap: { threejs_lightMapIntensity: number; phone_1k?: { url: string }; desktop_2k?: { url: string } };
  probes: { url: string; bounds_min: [number, number, number]; bounds_max: [number, number, number]; resolution: [number, number, number] };
  /** the bake's per-room probe volumes (bake_area.py's extra_probe_volumes): more grids lit with the area's. One that
   * owns its bounds wins inside them (priority 1) and its bounds are the area's too (the camera in that room is in it). */
  extra_probes?: { id: string; url: string; bounds_min: [number, number, number]; bounds_max: [number, number, number]; resolution: [number, number, number]; owns_bounds?: boolean }[];
  /** The whole-mill bake (release 12): one physical exposure for everything; each room's exposure and colour balance to his
   * footage, for the eye to adapt to (eye.ts), never baked in. */
  room_exposures?: RoomExposure[];
}
export interface RoomExposure { id: string; outdoors?: boolean; bounds_min: [number, number, number]; bounds_max: [number, number, number]; exposure_scale: number; calibration_rgb?: [number, number, number] }
interface Probes { resolution: [number, number, number]; bounds_min: [number, number, number]; bounds_max: [number, number, number]; probes: [number, number, number][][] }

interface Area {
  id: string;
  manifest: Manifest;
  /** Its probe grids, packed: the main grid, then its room grids (the bounds-owning ones last). */
  probes: PackedProbes;
  /** The same grids unpacked, for the night's to be stacked on. */
  grids: GridList;
  units: Set<string>;
  glb: string;
  /** Bytes to fetch to light it: its lightmap at this tier and its lit copies (0 where not known). */
  bytes: number;
  bounds: Box3;
  volume: number;
  /** The lit copies (loaded when first needed), hidden until the area is lit. */
  group: Group | null;
  loading: Promise<void> | null;
  /** Its lightmap as drawn now, and the lit copies' materials that carry it (setLightmap swaps it in place). */
  lightmap: Texture | null;
  lit: Material[];
  /** Shipped batches this area re-lights part of, each with a remainder batch of its other members (or none). */
  swaps: { batch: Mesh; remainder: Mesh | null; rest: Mesh[] }[];
  /** Shipped meshes drawn on their own (not batched) that this area re-lights: hidden while it's lit. */
  singles: Mesh[];
  /**
   * The other members of a swapped batch whose remainder couldn't be merged (their attributes differ): normally hidden
   * (their batch draws them), drawn themselves while the area is lit and their batch is off.
   */
  loose: Mesh[];
}

/**
 * Shows an area's swaps (on) or puts them back (off): its batches off and their remainders (or loose members) on, its
 * relit singles off; or the other way round. Idempotent. (30 Nov: loose members were handled as singles, so leaving an
 * area put batched originals back on layer 0 to draw again over their own batch: 14 extra draws on the dyke after the
 * water, the shed's and the stage's.)
 */
export function applySwaps(a: Pick<Area, "swaps" | "singles" | "loose">, on: boolean): void {
  for (const s of a.swaps) {
    s.batch.visible = !on;
    if (s.remainder) s.remainder.visible = on;
    for (const m of s.rest) { if (on && s.remainder) m.userData.drawnBy = s.remainder; else delete m.userData.drawnBy; }
  }
  for (const m of a.singles) m.layers.set(on ? HIDDEN_LAYER : 0);
  for (const m of a.loose) m.layers.set(on ? 0 : HIDDEN_LAYER);
}

/** The part a mesh belongs to (its nearest `part:` ancestor). */
export function partOf(o: Object3D): string {
  for (let p: Object3D | null = o; p; p = p.parent) {
    const n = nodeName(p);
    if (n.startsWith("part:")) return n.slice(5);
  }
  return "";
}

/** The library pick a mesh's material carries (library.ts sets it on every slot material). */
export function pickOf(m: Mesh): string | null {
  const l = (m.material as Material).userData?.library as { material?: string; variant?: string } | undefined;
  return l?.material && l.variant ? `${l.material}/${l.variant}` : null;
}

export interface PackedProbes {
  texture: Data3DTexture;
  /** The atlas's size in texels (x, y, z). */
  size: [number, number, number];
  grids: { name: string; min: [number, number, number]; max: [number, number, number]; res: [number, number, number]; z0: number; owns: boolean }[];
  /** With the night's grids stacked above (packNight): how many texels over a grid's day block its night block is. */
  up?: number;
}
/** `id`: a room grid's, as the manifest's extra_probes name it (the main grid has none). */
export type GridList = { name: string; id?: string; probes: Probes; owns?: boolean }[];

/**
 * Several probe grids as ONE 3D texture (library.ts samples it): each grid's 7 RGBA sub-volumes of the 27 SH floats, as
 * three's LightProbeGridWebGL lays one grid out (sub-volume t at slices t*(nz+2) .. t*(nz+2)+nz+1, the first and last a
 * copy of the data slice next to them), stacked along z after the grid before it, at x = y = 0. Past a grid's own x and y
 * its edge texels repeat, so filtering at its outermost probes never reads anything else.
 */
export function packProbes(list: GridList): PackedProbes {
  const W = Math.max(1, ...list.map((g) => g.probes.resolution[0])), H = Math.max(1, ...list.map((g) => g.probes.resolution[1]));
  const D = Math.max(1, list.reduce((d, g) => d + 7 * (g.probes.resolution[2] + 2), 0));
  const data = new Uint16Array(W * H * D * 4);
  const grids: PackedProbes["grids"] = [];
  let z0 = 0;
  for (const { name, probes: p, owns } of list) {
    const [nx, ny, nz] = p.resolution, padded = nz + 2;
    for (let t = 0; t < 7; t++) for (let s = 0; s < padded; s++) {
      const iz = Math.min(nz - 1, Math.max(0, s - 1)), z = z0 + t * padded + s;
      for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
        const f = p.probes[Math.min(x, nx - 1) + nx * (Math.min(y, ny - 1) + ny * iz)].flat(), o = (x + W * (y + H * z)) * 4;
        for (let c = 0; c < 4; c++) data[o + c] = DataUtils.toHalfFloat(f[4 * t + c] ?? 0);
      }
    }
    grids.push({ name, min: p.bounds_min, max: p.bounds_max, res: p.resolution, z0, owns: !!owns });
    z0 += 7 * padded;
  }
  const texture = new Data3DTexture(data, W, H, D);
  texture.format = RGBAFormat;
  texture.type = HalfFloatType;
  texture.minFilter = texture.magFilter = LinearFilter;
  texture.wrapS = texture.wrapT = texture.wrapR = ClampToEdgeWrapping;
  texture.unpackAlignment = 1;
  texture.needsUpdate = true;
  return { texture, size: [W, H, D], grids };
}

/** The day's grids and, above them in the same texture, the night's: one sampler for both. Null when they don't pair. */
export function packNight(day: GridList, night: GridList): PackedProbes | null {
  if (day.length !== night.length || day.some((g, i) => g.probes.resolution.some((n, k) => n !== night[i].probes.resolution[k]))) return null;
  const all = packProbes([...day, ...night]);
  return { ...all, grids: all.grids.slice(0, day.length), up: all.grids[day.length].z0 };
}

/** Why a night bake can't light this day bake's copies, or null: it must be lamps only, from the same export, on the
 * same lightmap atlas. */
export function nightMismatch(day: Manifest, night: Manifest): string | null {
  if (!night.lamps_only) return "not a lamps-only bake";
  if (night.area !== day.area) return `baked for ${night.area}, not ${day.area}`;
  if (!day.source_glb_sha256 || night.source_glb_sha256 !== day.source_glb_sha256) return "baked from another export of the model";
  const a = day.uv_atlas?.layout_sha256, b = night.uv_atlas?.layout_sha256;
  if (!a || !b) return `the ${a ? "night" : "day"} bake doesn't say how its atlas is laid out`;
  return a === b ? null : "its lightmap atlas is laid out differently";
}

/**
 * The night bake's manifest, or null where there is none to use: no folder (a refusal, or a host that answers every
 * missing file with its front page) says nothing; one that doesn't fit says why. A dropped link throws: ask again.
 */
export async function readNight(day: Manifest, read: (url: string) => Promise<Manifest>, warn: (why: string) => void): Promise<Manifest | null> {
  let night: Manifest;
  try {
    night = await read(`bake/${day.area}-lamps/manifest.json`);
  } catch (e) {
    if (e instanceof LoadError && ((e.status !== null && e.status >= 400 && e.status < 500) || e.message.includes("not valid JSON"))) return null;
    throw e;
  }
  const why = nightMismatch(day, night);
  if (why) warn(why);
  return why ? null : night;
}

/** Puts an area's packed grids in the shaders (library.ts), or none. */
export function useProbes(p: PackedProbes | null): void {
  const P = libraryProbes;
  if (p && p.grids.length > PROBE_GRIDS_MAX) throw new Error(`${p.grids.length} probe grids: the shaders take ${PROBE_GRIDS_MAX}`);
  P.texture.value = p?.texture ?? null;
  P.count.value = p?.grids.length ?? 0;
  libraryLamps.up.value = p?.up ?? 0;
  if (!p) return;
  P.atlas.value.set(...p.size);
  p.grids.forEach((g, i) => {
    P.min.value[i].set(...g.min);
    P.max.value[i].set(...g.max);
    P.res.value[i].set(...g.res);
    P.z0.value[i] = g.z0;
    P.owns.value[i] = g.owns ? 1 : 0;
  });
}

/** A texture set up as a baked lightmap: sRGB, on UV channel 1 (TEXCOORD_1), not flipped (glTF's UVs). */
function asLightmap(map: Texture): Texture {
  map.colorSpace = SRGBColorSpace;
  map.channel = 1;
  map.flipY = false;
  map.needsUpdate = true;
  return map;
}

export class BakedLighting {
  readonly areas: Area[] = [];
  readonly status = { areas: 0, active: null as string | null, failed: [] as string[] };
  private ktx2: Promise<KTX2Loader>;
  private renderer: WebGLRenderer;
  private enabled = true;
  private root: Object3D;
  private sceneRoot: Object3D;
  private tier: Tier;
  /** The night bake: not asked for, coming, in the shaders, or none to be had. */
  night: "unasked" | "loading" | "in" | "none" = "unasked";
  private nightIntensity = 0;
  private nightTries = 0;
  private nightAgain = 0;

  private constructor(root: Object3D, renderer: WebGLRenderer, tier: Tier, sceneRoot: Object3D) {
    this.root = root;
    this.sceneRoot = sceneRoot;
    this.tier = tier;
    this.renderer = renderer;
    this.ktx2 = ktx2For(renderer);
  }

  /** Reads the areas (small JSON) and puts every probe grid in the scene; lightmaps and lit copies load when needed. */
  /**
   * `moving(part)`: is the part under a moving node? Its units aren't baked here (1 Dec: the cap's thatch and frame were
   * upper-cap units; their static lit copies stayed at the bake's cap yaw as the cap turned, and drew beside the cap's
   * own skinned batch): it stays drawn by its shipped batch, lit by the area's probe grid like the rest of the machinery.
   */
  static async load(root: Object3D, sceneRoot: Object3D, renderer: WebGLRenderer, tier: Tier, moving: (part: string) => boolean = () => false): Promise<BakedLighting> {
    const b = new BakedLighting(root, renderer, tier, sceneRoot);
    const shipped = await fetchJson<{ areas: { area: string; units: string[]; glb: string; bytes?: number }[] }>("models/bake/index.json");
    const sizes = await fetchJson<{ areas: Record<string, { phone_1k_bytes?: number; desktop_2k_bytes?: number }> }>("bake/index.json").catch(() => null);
    for (const a of shipped.areas) {
      try {
        const manifest = await fetchJson<Manifest>(`bake/${a.area}/manifest.json`);
        const probes = await fetchJson<Probes>(manifest.probes.url);
        // The camera is "in" an area a little beyond its probes, and in any room grid that owns its bounds.
        const bounds = new Box3(new Vector3(...probes.bounds_min), new Vector3(...probes.bounds_max)).expandByScalar(0.5);
        // Its room grids (the bounds-owning ones last: three's order, priority then creation, which the shader's ties keep).
        const extras = [...(manifest.extra_probes ?? [])].sort((x, y) => Number(!!x.owns_bounds) - Number(!!y.owns_bounds));
        const list: GridList = [{ name: `probes:${a.area}`, probes, owns: false }];
        for (const ep of extras) {
          list.push({ name: `probes:${a.area}:${ep.id}`, id: ep.id, probes: await fetchJson<Probes>(ep.url), owns: !!ep.owns_bounds });
          if (ep.owns_bounds) bounds.union(new Box3(new Vector3(...ep.bounds_min), new Vector3(...ep.bounds_max)).expandByScalar(0.5));
        }
        const s = bounds.getSize(new Vector3());
        const lmBytes = (tier === "phone" ? sizes?.areas[a.area]?.phone_1k_bytes : sizes?.areas[a.area]?.desktop_2k_bytes ?? sizes?.areas[a.area]?.phone_1k_bytes) ?? 0;
        b.areas.push({ id: a.area, manifest, probes: packProbes(list), grids: list, units: new Set(a.units.filter((u: string) => !moving(u.split("|")[0]))), glb: a.glb, bytes: lmBytes + (a.bytes ?? 0), bounds, volume: s.x * s.y * s.z, group: null, loading: null, lightmap: null, lit: [], swaps: [], singles: [], loose: [] });
      } catch (e) {
        b.status.failed.push(`${a.area}: ${e instanceof Error ? e.message : String(e)}`);
      }
    }
    b.status.areas = b.areas.length;
    // One area (the whole-mill bake): its probe grids light the machinery from the start, before its lightmap is in.
    if (b.areas.length === 1) useProbes(b.areas[0].probes);
    return b;
  }

  /** Is this shipped mesh drawn by the lit area: its lit copy, or the remainder of its batch (the undrawn-parts guard)? */
  standsIn(m: Mesh): boolean {
    const a = this.areas.find((x) => x.id === this.status.active);
    if (!a?.group?.visible) return false;
    const r = m.userData.drawnBy as Mesh | undefined;
    if (r?.visible) return true;
    const pick = pickOf(m);
    return !!(pick && a.units.has(`${partOf(m)}|${pick}`));
  }

  /** On or off (the grey comparison turns the baked light off). */
  enable(on: boolean): void {
    this.enabled = on;
    if (!on) this.light(null);
  }

  /**
   * Lights the area the camera stands in (areaFor). Until release 11 the look point chose first, so turning the head
   * switched the light (the 4 Dec note); 30 Nov's cases (cameras_2053 between areas, IMG_2036 f57 just outside the open
   * pair's box) are indoors, where the nearest interior area now lights, never the exterior.
   */
  update(eye: Vector3, _target?: Vector3, indoors = false): void {
    if (!this.enabled) return;
    const current = this.areas.find((a) => a.id === this.status.active);
    const outdoors = this.outdoors();
    const next = this.areaFor(eye, undefined, indoors);
    // Indoors, the lit room stays while the eye is still in its bounds, or between rooms (a door) while it is still the
    // nearest: a step across a threshold doesn't flip the light back and forth.
    if (current && (current === next || (indoors && current !== outdoors && (current.bounds.containsPoint(eye) || current === this.nearestInside(eye))))) return;
    if (!next) { this.light(null); return; }
    this.wanted = next;
    void this.prepare(next).then(() => { if (this.enabled && this.wanted === next) this.light(next); });
  }

  private wanted: Area | null = null;
  /**
   * The area a view is in, by where the camera STANDS, never by where it looks (design note, 4 Dec: the light must not
   * change with where the camera looks. On the stage, looking at the thatch lit an interior area, whose box reaches out
   * through the tower walls, and the deck lost its bake; looking down lit the stage again). Outdoors: the exterior,
   * always. Indoors: the smallest interior area holding the eye, else the nearest one. The look point is ignored.
   */
  areaFor(eye: Vector3, _target?: Vector3, indoors = false): Area | null {
    const outdoors = this.outdoors();
    if (!indoors) return outdoors;
    const smallest = (list: Area[]) => list.sort((a, b) => a.volume - b.volume)[0] ?? null;
    return smallest(this.areas.filter((a) => a !== outdoors && a.bounds.containsPoint(eye))) || this.nearestInside(eye) || outdoors;
  }

  private outdoors(): Area | null {
    return [...this.areas].sort((a, b) => b.volume - a.volume)[0] ?? null;
  }

  /** Indoors but in no area's bounds (between them, at a door): the nearest interior area, never the exterior's light. */
  private nearestInside(eye: Vector3): Area | null {
    const out = this.outdoors();
    return [...this.areas].filter((a) => a !== out).sort((a, b) => a.bounds.distanceToPoint(eye) - b.bounds.distanceToPoint(eye))[0] ?? null;
  }

  /**
   * Every area's lightmap and lit copies, before the reveal (release 8: the first step inside waited for them). One at a
   * time, reporting bytes as each area lands; a failure stays reported and that area stays unlit.
   */
  async prepareAll(onProgress?: (done: number, total: number) => void): Promise<void> {
    const total = this.areas.reduce((a, x) => a + (x.bytes || 1), 0);
    let done = 0;
    onProgress?.(0, total);
    for (const a of this.areas) {
      await this.prepare(a).catch(() => { /* reported in status.failed */ });
      done += a.bytes || 1;
      onProgress?.(done, total);
    }
  }

  /**
   * Some areas' light, one at a time, reporting bytes as each lands (release 9: before the reveal only the areas the
   * opening track can light; the rest at the head of phase 2). A failure stays reported and that area stays unlit.
   */
  async prepareSome(ids: Iterable<string>, onProgress?: (done: number, total: number) => void): Promise<void> {
    const list = [...new Set(ids)].map((id) => this.areas.find((a) => a.id === id)).filter((a): a is Area => !!a);
    const total = list.reduce((a, x) => a + (x.bytes || 1), 0);
    let done = 0;
    onProgress?.(0, total);
    for (const a of list) {
      await this.prepare(a).catch(() => { /* reported in status.failed */ });
      done += a.bytes || 1;
      onProgress?.(done, total);
    }
  }

  /** Is this area loaded (or failed, so never to be)? No area (null) is. */
  isPrepared(id: string | null): boolean {
    const a = id ? this.areas.find((x) => x.id === id) : null;
    return !a || !!a.group || this.status.failed.some((f) => f.startsWith(`${a.id}:`));
  }

  /** Is every area loaded (or failed)? */
  get prepared(): boolean {
    return this.areas.every((a) => a.group || this.status.failed.some((f) => f.startsWith(`${a.id}:`)));
  }

  /** Lights one area now (the proof stills), loading it first. */
  async lightArea(id: string | null): Promise<void> {
    const a = this.areas.find((x) => x.id === id) ?? null;
    if (a) await this.prepare(a);
    this.light(a);
  }

  private light(a: Area | null): void {
    // Put back what the last area swapped.
    const last = this.areas.find((x) => x.id === this.status.active);
    if (last) applySwaps(last, false);
    for (const x of this.areas) if (x.group) x.group.visible = false;
    useProbes(a?.probes ?? null);
    this.status.active = a?.id ?? null;
    if (!a || !a.group) return;
    a.group.visible = true;
    applySwaps(a, true);
  }

  /**
   * Swaps an area's lightmap in place (the load work's loader: a small level of the same chain first, the full one
   * when it lands; same UVs, so it reads as sharpening). The lit copies keep their UV channel, intensity and everything
   * else; the texture is set up as the bake's (sRGB, UV channel 1, not flipped, the old one's wrapping) and sent to the GPU
   * now. Before the area is prepared, prepare() takes it instead of fetching the tier's file. The one it replaces is
   * disposed unless `keep`. Default area: the only one (the whole-mill bake).
   */
  setLightmap(texture: Texture, opts: { area?: string; keep?: boolean } = {}): void {
    const a = opts.area ? this.areas.find((x) => x.id === opts.area) : this.areas.length === 1 ? this.areas[0] : undefined;
    if (!a) throw new Error(`setLightmap: no area ${opts.area ?? "(several areas: name one)"}`);
    const old = a.lightmap, map = asLightmap(texture);
    if (old && old !== map) { map.wrapS = old.wrapS; map.wrapT = old.wrapT; }
    this.renderer.initTexture(map);
    a.lightmap = map;
    for (const m of a.lit) (m as Material & { lightMap: Texture | null }).lightMap = map;
    if (old && old !== map && !opts.keep) old.dispose();
  }

  /**
   * Asks for the lamps' own bake (the sky does, when it is night; every frame is fine). Only the whole-mill bake has one:
   * a release of several areas has no night bake.
   */
  wantNight(): void {
    const a = this.areas.length === 1 ? this.areas[0] : null;
    if (!a || !this.enabled || this.night !== "unasked" || performance.now() < this.nightAgain) return;
    this.night = "loading";
    this.loadNight(a).then(
      (found) => { this.night = found ? "in" : "none"; },
      (e) => {
        // A dropped link: again in half a minute, three times in all. The sky's night stands meanwhile.
        const again = ++this.nightTries < 3;
        this.night = again ? "unasked" : "none";
        this.nightAgain = performance.now() + 30_000;
        console.warn(`[baked] night bake: ${e instanceof Error ? e.message : String(e)}${again ? "" : " (given up)"}`);
      },
    );
  }

  /** How bright the lamps are now: 0 by day, and always while there is no night bake in. */
  nightGain(amount: number): void {
    const on = this.night === "in" ? amount : 0;
    libraryLamps.mapGain.value = on * this.nightIntensity;
    libraryLamps.probeGain.value = this.areas[0]?.probes.up ? on : 0;
  }

  private async loadNight(a: Area): Promise<boolean> {
    const night = await readNight(a.manifest, (url) => fetchJson<Manifest>(url, { tries: 1 }), (why) => console.warn(`[baked] night bake not used: ${why}`));
    if (!night) return false;
    const url = this.tier === "phone" ? night.lightmap.phone_1k?.url : night.lightmap.desktop_2k?.url ?? night.lightmap.phone_1k?.url;
    const [loaded, grids] = await Promise.all([
      this.ktx2.then((loader) => loader.loadAsync(url!)),
      Promise.all(a.grids.map(async (g) => {
        const at = g.id ? night.extra_probes?.find((x) => x.id === g.id)?.url : night.probes?.url;
        return at ? { ...g, probes: await fetchJson<Probes>(at) } : null;
      })),
      this.prepare(a), // the copies the map goes on
    ]);
    const map = asLightmap(loaded);
    if (a.lightmap) { map.wrapS = a.lightmap.wrapS; map.wrapT = a.lightmap.wrapT; }
    this.renderer.initTexture(map);
    libraryLamps.map.value = map;
    this.nightIntensity = night.lightmap.threejs_lightMapIntensity;
    const packed = grids.every((g) => g !== null) ? packNight(a.grids, grids as GridList) : null;
    if (packed) {
      const old = a.probes.texture, shown = libraryProbes.texture.value === old;
      a.probes = packed;
      if (shown) useProbes(packed);
      old.dispose();
    } else console.warn("[baked] night bake: its probe grids don't pair with the day's; the lightmap alone is lit");
    for (const m of a.lit) {
      m.defines = { ...m.defines, LIB_LAMPMAP: "" };
      m.needsUpdate = true;
    }
    return true;
  }

  /** Loads an area's lightmap and lit copies, dressing each unit in its shipped meshes' library material plus the map. */
  private prepare(a: Area): Promise<void> {
    if (a.group) return Promise.resolve();
    a.loading ??= (async () => {
      const lm = this.tier === "phone" ? a.manifest.lightmap.phone_1k?.url : a.manifest.lightmap.desktop_2k?.url ?? a.manifest.lightmap.phone_1k?.url;
      const [loaded, gltf] = await Promise.all([
        a.lightmap ? null : this.ktx2.then(loader => loader.loadAsync(lm!)),
        fetchBytes(a.glb).then(bytes => new GLTFLoader().setMeshoptDecoder(MeshoptDecoder).parseAsync(bytes, "")),
      ]);
      // A supplied texture can arrive while the geometry and canonical map are in flight.
      if (loaded) {
        if (a.lightmap) loaded.dispose();
        else {
          loaded.userData.sourceUrl = lm;
          a.lightmap = asLightmap(loaded);
          this.renderer.initTexture(a.lightmap);
        }
      }
      const map = a.lightmap!;
      // The shipped material of each unit: the library slot its shipped meshes wear.
      const slotOf = new Map<string, Material>();
      this.root.traverse((o) => {
        const m = o as Mesh;
        if (!m.isMesh || m.userData.batch) return;
        const pick = pickOf(m);
        if (pick) slotOf.set(`${partOf(m)}|${pick}`, m.material as Material);
      });
      const lit = new Map<Material, Material>();
      const group = new Group();
      group.name = `baked:${a.id}`;
      const meshes: Mesh[] = [];
      gltf.scene.traverse((o) => { if ((o as Mesh).isMesh) meshes.push(o as Mesh); });
      for (const [ci, m] of meshes.entries()) {
        let unit = "";
        for (let p: Object3D | null = m; p; p = p.parent) { const n = nodeName(p); if (n.startsWith("unit:")) { unit = n.slice(5); break; } }
        const base = slotOf.get(unit);
        if (!base || !a.units.has(unit)) continue; // a moving part's unit stays live (load's `moving`)
        let mat = lit.get(base);
        if (!mat) {
          mat = base.clone() as Material & { lightMap: Texture | null; lightMapIntensity: number };
          (mat as Material & { lightMap: Texture | null }).lightMap = map;
          a.lit.push(mat);
          (mat as Material & { lightMapIntensity: number }).lightMapIntensity = a.manifest.lightmap.threejs_lightMapIntensity;
          mat.name = `${base.name}+bake:${a.id}`;
          // A projected slot on its grain UVs: the bake's copy draws the bake's geometry, which must carry them too
          // (bake-static keeps TEXCOORD_2 or leaves the unit live); without them it samples on the object-space plane.
          if (mat.defines?.LIB_GRAIN_UV !== undefined && !m.geometry.attributes.uv2) {
            const { LIB_GRAIN_UV: _, ...rest } = mat.defines;
            mat.defines = rest;
            // (bake-static notes it in the area's report; a re-bake that carries TEXCOORD_2 restores it.)
          }
          lit.set(base, mat);
        } else if ((mat.defines?.LIB_GRAIN_UV !== undefined) !== !!m.geometry.attributes.uv2) {
          console.warn(`[baked] ${a.id}: ${unit}'s grain UVs differ from its material's other units (bake-static keeps them together)`);
        }
        m.updateWorldMatrix(true, false);
        const copy = m.clone();
        copy.material = mat;
        // Its identity for the visible set (visible.ts sigOf): the area and its place in the area's GLB.
        copy.userData.area = a.id;
        copy.userData.copyIndex = ci;
        // Its part, for the exploded view (explode.ts), which moves the copy as it would the part's own mesh.
        copy.userData.unit = unit;
        copy.applyMatrix4(m.matrixWorld);
        group.add(copy);
      }
      // The unit copies are static: one draw per material.
      batchMeshes(group, []);
      group.visible = false;
      this.sceneRoot.add(group);
      // The shipped batches this area re-lights part of: a remainder batch of their other members for while it's lit.
      const relit = (m: Mesh) => { const pick = pickOf(m); return !!pick && a.units.has(`${partOf(m)}|${pick}`); };
      this.root.traverse((o) => {
        const m = o as Mesh;
        if (!m.isMesh) return;
        // A skinned batch is the machinery (batch.ts): it holds no baked unit, and a remainder of it couldn't be a plain
        // batch under one node.
        if (m.userData.skinned) return;
        if (m.userData.batch && Array.isArray(m.userData.members) && !m.userData.remainderOf) {
          const members = m.userData.members as Mesh[];
          if (!members.some(relit)) return;
          const rest = members.filter((x) => !relit(x));
          const remainder = rest.length ? mergeInto(m.parent!, m.material as Material, rest) : null;
          if (remainder) {
            remainder.visible = false; remainder.userData.remainderOf = m; remainder.name = `${m.name}-${a.id}`;
            // Its identity for the visible set (visible.ts sigOf): the shipped meshes it draws.
            const idx = rest.map((x) => x.userData.meshIndex).filter((i): i is number => typeof i === "number");
            if (idx.length === rest.length) remainder.userData.sig = `r:${a.id}:${idx.sort((x, y) => x - y).join(",")}`;
          }
          a.swaps.push({ batch: m, remainder, rest: remainder ? rest : [] });
          // A remainder that couldn't be merged: draw those members themselves while lit.
          if (!remainder && rest.length) for (const x of rest) a.loose.push(x);
        } else if (!m.userData.batch && !m.userData.batchedInto && relit(m)) a.singles.push(m);
      });
      a.group = group;
    })().catch((e) => { this.status.failed.push(`${a.id}: ${e instanceof Error ? e.message : String(e)}`); throw e; });
    return a.loading;
  }
}

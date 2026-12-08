// The material library on the grey mill. Every mesh first gets its material's colour (instantly), then a small preview of
// its maps (every material, up front), then its full maps (the device's tier: phone, 1K or 2K) in the order the app asks
// for: what the current track sees first, nearest and largest first, then the other tracks, nearest track first
// (stream-plan.ts). Each full map crossfades in over the preview, so a view sharpens and never pops from grey. Which material a mesh wears
// comes from the model (its material's extras.library, docs/contract.md) or, until the model covers it, the fallback in
// library-map.ts. A mesh the model dressed carries its UVs (TEXCOORD_0, glTF's own meaning: 1 = one repeat; the asset step
// checks a tileable's density against its uv_scale_m); one the fallback dressed has none, so its maps are projected
// triplanar in its part's own space (they turn with the wheels), at the library's real tile size.
// Chalk dust settles on up-facing surfaces below the stage, thickest round the open chalk pair, and in the textures'
// crevices; the open pair's stones and bed are dusted all over.

import { ClampToEdgeWrapping, DataTexture, DoubleSide, LinearFilter, LinearMipmapLinearFilter, RGBAFormat, RepeatWrapping, SRGBColorSpace, Vector3 } from "three";
import type { Mesh, Object3D, Texture, WebGLRenderer } from "three";
import type { KTX2Loader } from "three/examples/jsm/loaders/KTX2Loader.js";
import { bundledJson, fetchBytes, fetchJson } from "../model/fetch.ts";
import type { Mill } from "../model/mill.ts";
import { nodeName } from "../model/mill.ts";
import type { SurfaceAtlas } from "./surface-relief.ts";
import { reedSurface } from "./reed-surface.ts";
import { shedDefines } from "./shed-surface.ts";
import { DUST, dress, variantForPart } from "./library-map.ts";
import type { ModelPick, Pick } from "./library-map.ts";

import { hasRolledEave } from "./reed-courses.ts";
import { boardCourses } from "./boarding.ts";
import { Triplanar, dustUniforms } from "./library-shader.ts";
import type { DustSettings, LibMaterial, LibVariant, Tier } from "./library-shader.ts";
import { mipRamps } from "./mip-ramp.ts";
export * from "./library-shader.ts";

interface Library {
  relief?: SurfaceAtlas;
  reedPhoto?: string;
  materials: Record<string, LibMaterial>;
  /** Each map's size in bytes (the loading bar) and its width in pixels (what view it covers). */
  sizes?: Record<string, number>;
  widths?: Record<string, number>;
}

/** A slot's full-tier files: its colour and ORM (the "core": what the first view waits for), then its normal map. */
/** A material's maps: colour, ORM, normal, and a projected variant's detail partner. */
type MapKind = "base" | "orm" | "normal" | "detail";
/** What the first view waits for behind the opening view (release 13): all but the normal maps, which it lends. */
export const WITHOUT_NORMALS: readonly MapKind[] = ["base", "orm", "detail"];
interface Slot { key: string; pick: Pick; variant: LibVariant; material: Triplanar; meshes: Mesh[]; core: Job[]; normal: Job[]; fading: boolean; normalFading: boolean; tileM: number | null;
  /** The phone tier's maps, where the session's tier is larger (release 8): the opening view's first load when they
   * cover what it needs (liteCap: their smallest width in pixels; 0 when there are none). */
  lite: Job[]; liteCap: number;
  /** The maps the session's tier has, the best tier landed (or failed) for each, and the best applied: texels across,
   * Infinity for the session's own tier. A lower tier never replaces a higher one. */
  kinds: MapKind[]; landed: Record<MapKind, number>; applied: Record<MapKind, number>;
  /** A projected slot on its grain UVs: TEXCOORD_2's tile size in metres (uv2_scale_m). */
  grainM?: [number, number];
  /** The normal map on loan from the opening view (lend), until this session's own lands. */
  lent?: Texture }
interface Job {
  url: string; apply: (t: Texture) => void;
  /** A slot's map: which, and its tier's texels across (Infinity: the session's tier). */ slot?: Slot; kind?: MapKind; rank?: number;
  /** A cut-out or blended card's map (wrapFor). */ card?: boolean;
}

/**
 * How a map wraps. Tiling maps repeat both ways. A card's (an alpha variant: the reeds, the skyline, a sign) repeats
 * along the card but not down it: its image is one tile tall, and a card a little taller than its tile (the reeds'
 * clumps reach V -0.074) wrapped the image's foot onto its top (1 Dec: once the reeds' feet were shaded dark, every tall
 * card wore a black bar across its top).
 */
export function wrapFor(card: boolean): { s: typeof RepeatWrapping; t: typeof RepeatWrapping | typeof ClampToEdgeWrapping } {
  return { s: RepeatWrapping, t: card ? ClampToEdgeWrapping : RepeatWrapping };
}

export interface LibraryStatus {
  slots: number;
  /** Files loaded and failed. */
  loaded: number;
  failed: string[];
  unknown: string[];
  /** Projected slots on their grain UVs (TEXCOORD_2), and those on the object-space plane with why. */
  grain: { uv: string[]; plane: string[] };
  /** previews, first view, streaming, done. */
  phase: "colours" | "previews" | "first view" | "streaming" | "done";
  /** When the first track's set was in (ms after the page's time origin: performance.timeOrigin + firstViewAt is the
   * wall clock), and its slots; firstViewReady says the same for the perf gate (tools/perf/check.mjs). */
  firstViewAt: number | null;
  firstViewReady: boolean;
  /** When the first view's materials also had their normal maps (full detail). */
  fullDetailAt: number | null;
  firstViewSlots: number;
  /** Full-tier files still to come. */
  pending: number;
}

/** A slot as the stream planner sees it: its meshes, one texture repeat in metres (null: a 0..1 chart), and its preview's
 * size in texels (0: none). */
export interface LibrarySlot { key: string; meshes: readonly Mesh[]; tileM: number | null; previewTexels: number }

/** The preview tier's size (the material library's ktx2_preview). */
export const PREVIEW_TEXELS = 128;

const FADE_S = 0.6;
/** A material loads its phone tier first only where that covers twice the texels the opening view's plan says it needs. */
const LITE_MARGIN = 2;

/**
 * The chalk dust a library material wears. None on a camera-projected material (`*-projected`): it is the photograph
 * of that surface, the real dust and all (30 Nov, the material library: the all-over veil roughly halved the red X's a* on
 * runner-n-2, vivid red to faint pink). The open pair's stones and bed (`runner-*`, `bed-*` parts within 3 m of the
 * pair) wear it all over, since they turn and it can't sit on top; everything else, on top and in crevices only. None
 * either on a material whose own maps carry the dust (`dust: "in-texture"` in its material.json; 2 Dec, the material library: the
 * drawn dust, 0.9 over the open bed's lip, hid the reworked chalk-bed-curb and runner-floor-boards from the IMG_2053).
 */
export function dustFor(material: string, part: string, nearPair: boolean, inTexture = false): { allOver: number; none: boolean } {
  const none = inTexture || /-projected$/.test(material);
  return { none, allOver: !none && nearPair && /^(runner-|bed-)/.test(part) ? 0.5 : 0 };
}

/**
 * The cap's own outside: its thatch, paint and tar (ext-*), not its lining or its oak. A room's probe grid takes every
 * point inside its box; the cap turns, so the corners of upper-cap's box cut through its outer thatch wherever it faces
 * (8 Dec: a black and a brown wedge from across the water). These surfaces are never lit by a room's grid.
 */
export function capSkin(part: string, material: string): boolean {
  return part === "cap" && material.startsWith("ext-");
}

/** One KTX2 loader (and transcoder pool) for the whole app: the library and the baked lightmaps share it. */
const sharedKtx2 = new WeakMap<WebGLRenderer, Promise<KTX2Loader>>();
/**
 * A material lit as the library's surfaces are (the baked area's probes and lightmap light, no live sun or sky inside,
 * the environment's light dimmed where baked, the area's colour balance), coloured by `colour` (a texture the caller
 * fills, by the mesh's own UVs; with instance colours, it multiplies them). For the feed's charge (charge.ts, tub.ts):
 * as a plain MeshStandardMaterial it took the baked probes, the live lights and the full outdoor environment at once,
 * and the Red Room's red ochre (albedo 142, 60, 41) rendered at 215, 135, 90 (30 Nov). No chalk dust on it.
 */
export function litLikeLibrary(colour: Texture, opts: { alpha?: boolean; roughness?: number } = {}): Triplanar {
  const r = opts.roughness ?? 0.92;
  const lib: LibMaterial = { scale_m: [1, 1], double_sided: true, alpha: opts.alpha ? "BLEND" : "OPAQUE", metallic: 0, roughness: [r, r], normal_strength: 0, variants: {} };
  const m = new Triplanar(lib, { color: "#ffffff", maps: {}, ...(opts.alpha ? { alpha: "BLEND" as const } : {}) }, 0, true, true, false);
  m.defines = { ...m.defines, LIB_NODUST: "" };
  m.u.tBase.value = colour;
  m.u.uHasBase.value = 1;
  m.u.uDetail.value = 1;
  m.show();
  return m;
}

/** A 1×1 colour texture (sRGB bytes) for litLikeLibrary. */
export function swatchTexture(rgb: readonly number[]): DataTexture {
  const t = new DataTexture(new Uint8Array([rgb[0], rgb[1], rgb[2], 255]), 1, 1, RGBAFormat);
  t.colorSpace = SRGBColorSpace;
  t.needsUpdate = true;
  return t;
}

export function ktx2For(renderer: WebGLRenderer): Promise<KTX2Loader> {
  let pending=sharedKtx2.get(renderer);
  if(!pending){
    pending=import("three/examples/jsm/loaders/KTX2Loader.js")
      .then(({KTX2Loader}) => new KTX2Loader().setTranscoderPath("basis/").detectSupport(renderer))
      .catch(e => {sharedKtx2.delete(renderer);throw e;});
    sharedKtx2.set(renderer,pending);
  }
  return pending;
}

/** A Basis worker takes ownership of this buffer. Each parse gets an independent checked member. */
export function previewMember(buffer: ArrayBuffer, range: readonly number[] | undefined): ArrayBuffer | undefined {
  if (!range || range.length !== 2) return;
  const [start, length] = range;
  if (!Number.isSafeInteger(start) || !Number.isSafeInteger(length) || start < 0 || length <= 0 || start > buffer.byteLength - length) return;
  return buffer.slice(start, start + length);
}

export class MaterialLibrary {
  private slots = new Map<string, Slot>();
  private lib: Library | null = null;
  private ktx2: Promise<KTX2Loader>;
  readonly status: LibraryStatus = { slots: 0, loaded: 0, failed: [], unknown: [], grain: { uv: [], plane: [] }, phase: "colours", firstViewAt: null, firstViewReady: false, fullDetailAt: null, firstViewSlots: 0, pending: 0 };
  readonly tier: Tier;
  private originals = new Map<Mesh, Mesh["material"]>();
  private loads = new Map<string, Promise<Texture>>();
  /** Whether each map URL is a card's (wrapFor); false once any tiling slot wants it too. */
  private cardUrl = new Map<string, boolean>();
  /** The full-tier order the app asked for (slot keys); slots not in it come after. The first `current` are the current
   * track's: their colour and ORM, then their normals, before anything of the others. */
  private order: string[] = [];
  private current = 0;
  private firstView: Set<string> | null = null;
  private firstNeeds: Map<string, number> | null = null;
  private firstJobs: Job[] = [];
  private firstFiles = new Set<string>();
  /** The first view's slots that loaded their phone tier first (their full tier follows in phase 2): the swap proof. */
  readonly liteKeys: string[] = [];
  private dustJob: Job | null = null;
  private renderer: WebGLRenderer;
  private mips: ReturnType<typeof mipRamps>;
  /** Each slot's full-tier files (colour, ORM, normal, detail partner), and the files landed or failed. */
  private files = new Map<string, string[]>();
  private doneUrls = new Set<string>();
  /** Waiters on a set of slots being complete (whenComplete). */
  private waiters: { needs: ReadonlyMap<string, number>; kinds?: readonly MapKind[]; resolve: () => void }[] = [];
  /**
   * Behind the loading screen (release 8, the design note of 1 Dec: no pop-in) the app sets this: a landed map shows at once,
   * no fade from its preview. After the reveal (off again), a map that lands on a slot in view still eases in.
   */
  instant = false;
  private started = false;
  /** The full tier waits for the app's first plan (setFirstView); the previews don't. */
  private planned!: Promise<void>;
  private markPlanned!: () => void;

  constructor(renderer: WebGLRenderer, tier: Tier) {
    this.tier = tier;
    this.renderer = renderer;
    this.mips = mipRamps(renderer);
    this.planned = new Promise((ok) => { this.markPlanned = ok; });
    this.ktx2 = ktx2For(renderer);
  }

  /** Reads the library list and gives every mesh its material's colour. Maps follow with `start`. */
  async apply(mill: Mill, dust: DustSettings): Promise<void> {
    this.lib = await fetchJson<Library>("textures/library.json");
    dustUniforms.uDustCentre.value.copy(dust.centre);
    dustUniforms.uDustTopY.value = dust.topY;
    dustUniforms.uDustInsideR.value = dust.insideR;
    mill.root.updateMatrixWorld(true);
    const box = new Vector3();
    mill.root.traverse((o) => {
      const m = o as Mesh;
      if (!m.isMesh || Array.isArray(m.material)) return;
      const part = partOf(m);
      m.geometry.computeBoundingBox();
      const centre = m.geometry.boundingBox!.getCenter(box).applyMatrix4(m.matrixWorld);
      const hasUv0 = !!m.geometry.attributes.uv;
      const d = dress({ part, material: m.material.name, extras: m.material.userData, hasUv0 }, centre.y < dust.topY - 0.3);
      if (d.from !== "model" && d.from !== "fallback") return; // environment surfaces keep their own material
      const pick = d.pick;
      const authored = this.lib!.materials[pick.material]?.variants[pick.variant];
      if (!authored) { this.status.unknown.push(`${part}: ${pick.material}/${pick.variant}`); return; }
      // The model's meshes carry their UVs (the asset step refuses one that doesn't); the fallback's are triplanar.
      const uv = d.from === "model" && hasUv0;
      const { allOver, none: projected } = dustFor(pick.material, part, centre.distanceTo(dust.centre) < 3, this.lib!.materials[pick.material].dust === "in-texture");
      // Keep the model's own sidedness: its single planes (the shed roofs, the boarding) are drawn from both sides.
      const twoSided = m.material.side === DoubleSide;
      // The Zaan's water (the material library's env-zaan-water, on part:water) carries the mirror.
      const water = pick.material === "env-zaan-water" || part === "water";
      const variant = variantForPart(authored, part);
      const skin = capSkin(part, pick.material);
      const key = `${pick.material}/${pick.variant}/${allOver}/${twoSided ? 2 : 1}/${uv ? "uv" : "tri"}${skin ? "/cap-skin" : ""}${water ? "/water" : ""}${variant !== authored ? "/" + part : ""}`;
      let slot = this.slots.get(key);
      if (!slot) {
        const L = this.lib!.materials[pick.material];
        // One repeat's size: the model's uv_scale_m for its tileables (none: a 0..1 chart), the library's for triplanar.
        const courses = variant.boarding ? boardCourses(m) : undefined;
        const tileM = courses ? 4 * courses[1] : variant.faceTileM ? Math.max(...variant.faceTileM) : uv ? (d.from === "model" && d.pick.uvScaleM ? Math.max(...d.pick.uvScaleM) : null) : L.scale_m[0];
        const none = { base: 0, orm: 0, normal: 0, detail: 0 };
        slot = { key, pick, variant, material: new Triplanar(L, variant, allOver, twoSided, uv, water), meshes: [], core: [], normal: [], fading: false, normalFading: false, tileM,
          lite: [], liteCap: 0, kinds: [], landed: { ...none }, applied: { ...none } };
        if (courses) {
          slot.material.defines = { ...slot.material.defines, LIB_STAGE_BOARD: "" };
          slot.material.u.uBoardCourses.value.set(...courses);
        }
        const atlas = this.lib!.relief;
        const partner = variant.detail;
        const surface = atlas?.surfaces[partner ? `${partner.material}/${partner.variant}` : `${pick.material}/${pick.variant}`];
        if (atlas && surface?.depth_mm && !variant.clearcoat && !variant.faceTileM && pick.material !== "ext-reed-thatch" && pick.variant !== "thatch-body") {
          const [cols, rows] = atlas.grid;
          const uniforms = slot.material.u;
          uniforms.uReliefRect.value.set((surface.cell % cols + 1/16) / cols,
            (Math.floor(surface.cell / cols) + 1/16) / rows, 0.875 / cols, 0.875 / rows);
          uniforms.uReliefDepth.value = surface.depth_mm / 1000;
          uniforms.uDetailTile.value = 1 / (partner ? this.lib!.materials[partner.material].scale_m[0] : L.scale_m[0]);
          slot.material.defines = { ...slot.material.defines, LIB_RELIEF: "", ...(partner ? { LIB_RELIEF_PARTNER: "" } : {}) };
        }
        if (pick.material === "ext-reed-thatch" || (pick.material === "exterior-projected" && pick.variant === "thatch-body")) {
          slot.material.defines = { ...slot.material.defines, LIB_REED: "" };
          if (pick.variant === "thatch-body") slot.material.defines.LIB_REED_TOWER = "";
          slot.material.u.tReedSurface.value = reedSurface();
        }
        if (projected) slot.material.defines = { ...slot.material.defines, LIB_NODUST: "", LIB_PROJECTED: "" };
        // The shed's tar and tiles, at the level of the videos (shed-calibration.json).
        if (pick.material === "exterior-projected") slot.material.defines = { ...slot.material.defines, ...shedDefines(pick.variant) };
        if (skin) slot.material.defines = { ...slot.material.defines, LIB_CAP_SKIN: "" };
        // The environment (env-*) is the outdoors a room's windows show: it takes uOutdoorGain.
        if (pick.material.startsWith("env-")) slot.material.defines = { ...slot.material.defines, LIB_OUTDOOR: "" };
        if (pick.material === "env-dyke-grass-path" && pick.variant === "dyke-grass") slot.material.defines = { ...slot.material.defines, LIB_GRASS: "" };
        // The photographs hold the real air already (LIB_NOHAZE): the skyline's card and the camera-projected materials
        // (1 Dec, release 5: the projected building matched the darks with no haze, 2065 p10 14.2 vs the footage's 15.1, and any
        // haze lifted them past the footage's, 25.7 at 0.0005/m; the sails, an albedo, needed it).
        if (pick.material === "env-skyline-backdrop" || projected) slot.material.defines = { ...slot.material.defines, LIB_NOHAZE: "" };
        if (pick.material === "env-skyline-backdrop") slot.material.defines = { ...slot.material.defines, LIB_SKYLINE: "" };
        // The reeds move with the wind (LIB_SWAY).
        if (pick.material === "env-foreground-reeds") slot.material.defines = { ...slot.material.defines, LIB_SWAY: "" };
        slot.material.name = `lib:${key}`;
        // The pick travels with the material, so a batch of this slot's meshes (batch.ts) still says what it wears.
        slot.material.userData.library = { material: pick.material, variant: pick.variant };
        this.slots.set(key, slot);
      }
      this.originals.set(m, m.material);
      m.material = slot.material;
      slot.meshes.push(m);
    });
    // A projected slot samples its detail partner along the real grain (TEXCOORD_2, contract faf953c) when the model
    // gives it its size and every mesh of the slot carries it; otherwise on the object-space plane, with why.
    for (const slot of this.slots.values()) {
      if (!/-projected$/.test(slot.pick.material)) continue;
      const grainM = (slot.pick as ModelPick).uv2ScaleM;
      const have = slot.meshes.filter((m) => m.geometry.attributes.uv2).length;
      const why = !have ? "no TEXCOORD_2" : have < slot.meshes.length ? `TEXCOORD_2 on ${have} of ${slot.meshes.length} meshes` : !grainM ? "TEXCOORD_2 without uv2_scale_m" : "";
      if (why) { this.status.grain.plane.push(`${slot.key}: ${why}`); continue; }
      slot.grainM = grainM;
      if (slot.material.defines?.LIB_REED_TOWER !== undefined && slot.meshes.some(m => hasRolledEave(m.geometry))) {
        slot.material.defines.LIB_REED_ROLL = "";
      }
      slot.material.defines = { ...slot.material.defines, LIB_GRAIN_UV: "" };
      this.status.grain.uv.push(slot.key);
    }
    this.status.slots = this.slots.size;
    this.takeLoans();
  }

  /** The water's meshes (the slots that carry the mirror). */
  waterMeshes(): Mesh[] {
    return [...this.slots.values()].filter((s) => s.key.endsWith("/water")).flatMap((s) => s.meshes);
  }

  /** The slots and their meshes (for the stream planner). */
  list(): LibrarySlot[] {
    return [...this.slots.values()].map((s) => {
      const pv = s.variant.maps.preview ?? {};
      return { key: s.key, meshes: s.meshes, tileM: s.tileM, previewTexels: pv.basecolor ? PREVIEW_TEXELS : 0 };
    });
  }

  /** The order to stream the full tier in (slot keys, most wanted first; the first `current` are the current track's);
   * can change any time (a track change). */
  prioritize(order: readonly string[], current = order.length): void {
    this.order = [...order];
    this.current = Math.min(current, order.length);
  }

  /** The slots of the first view: when all their full maps are in, the first view is done. With normalsLater their
   * normal maps are not part of it: they follow it, and ease in. */
  setFirstView(keys: readonly string[], needs?: ReadonlyMap<string, number>, normalsLater = false): void {
    this.firstView = new Set(keys.filter((k) => this.slots.has(k)));
    this.status.firstViewSlots = this.firstView.size;
    // What each needs, texels across (none given: its full tier). Release 8: a slot whose phone-tier maps cover its need
    // loads those first (the opening view looks the same: a far surface samples only its low mips); the session's own
    // tier follows in phase 2. The rest load their full tier now.
    this.firstNeeds = new Map([...this.firstView].map((k) => [k, needs?.get(k) ?? Infinity]));
    for (const [k, need] of this.firstNeeds) {
      const s = this.slots.get(k)!;
      // Twice what the plan estimates (its few sample points per mesh can miss the nearest part of a big one).
      const lite = s.lite.length && need * LITE_MARGIN <= s.liteCap;
      if (lite) this.liteKeys.push(k);
      let jobs = lite ? s.lite.splice(0) : [...s.core.splice(0), ...s.normal.splice(0)];
      if (normalsLater) {
        // The session's own stay queued (nextFull takes them straight after the first view); a lite one is not fetched.
        if (!lite) s.normal.push(...jobs.filter((j) => j.kind === "normal"));
        jobs = jobs.filter((j) => j.kind !== "normal");
      }
      if (lite) this.status.pending += jobs.length;
      this.firstJobs.push(...jobs);
    }
    this.firstFiles = new Set(this.firstJobs.map((j) => j.url));
    this.markPlanned();
  }

  /** The first view's own files, landed and in all (bytes): the loading screen's bar. */
  firstViewProgress(): { done: number; total: number } {
    let done = 0, total = 0;
    for (const u of this.firstFiles) { const b = this.lib?.sizes?.[u] ?? 1; total += b; if (this.doneUrls.has(u)) done += b; }
    return { done, total };
  }

  /**
   * Streams: every slot's preview (small); then the current track's colour and ORM in the asked order (the first view is
   * in when its slots have theirs), then its normals; then the other slots in order; the dust pattern last. Resolves
   * when everything is in.
   */
  async start(concurrency = 4): Promise<void> {
    if (!this.lib || this.started) return;
    this.started = true;
    const tierMaps = (v: LibVariant) => v.maps[this.tier] ?? v.maps["1k"] ?? {};
    const previews: Job[] = [];
    for (const slot of this.slots.values()) {
      const v = slot.variant, u = slot.material.u;
      const card = v.alpha === "MASK" || v.alpha === "BLEND"; // as the material's own cut-out (Triplanar)
      const pv = v.maps.preview ?? {};
      if (pv.basecolor) previews.push({ card, url: pv.basecolor, apply: (t) => { t.colorSpace = SRGBColorSpace; u.tBasePrev.value = t; u.uHasBasePrev.value = 1; slot.material.show(); } });
      if (pv.orm) previews.push({ card, url: pv.orm, apply: (t) => { u.tOrmPrev.value = t; u.uHasOrmPrev.value = 1; } });
      // The maps of a tier, as jobs that apply only over a lower tier (release 8: the opening view's phone-tier maps may
      // land after the session's own, never over them).
      const jobsAt = (maps: Partial<Record<string, string>>, durl: string | undefined, rank: number) => {
        const put = (kind: MapKind, set: (t: Texture) => void) => (t: Texture) => { if (rank < slot.applied[kind]) return; slot.applied[kind] = rank; set(t); };
        const core: Job[] = [], normal: Job[] = [];
        if (maps.basecolor) core.push({ card, url: maps.basecolor, slot, kind: "base", rank, apply: put("base", (t) => { t.colorSpace = SRGBColorSpace; u.tBase.value = t; u.uHasBase.value = 1; slot.material.show(); this.fadeIn(slot); }) });
        if (maps.orm) core.push({ card, url: maps.orm, slot, kind: "orm", rank, apply: put("orm", (t) => { u.tOrm.value = t; u.uHasOrm.value = 1; this.fadeIn(slot); }) });
        if (durl) normal.push({ url: durl, slot, kind: "detail", rank, apply: put("detail", (t) => { t.colorSpace = SRGBColorSpace; u.tDetailMap.value = t; u.uHasDetailMap.value = 1; }) });
        if (maps.normal) normal.push({ card, url: maps.normal, slot, kind: "normal", rank, apply: put("normal", (t) => { u.tNormal.value = t; u.uHasNormal.value = 1; this.repay(slot, t); if (this.instant) u.uNormalFade.value = 1; else slot.normalFading = true; }) });
        return { core, normal };
      };
      const maps = tierMaps(v);
      // A projected variant's detail partner (its colour map at this tier): with the normals, after the first view.
      const dp = v.detail && this.lib.materials[v.detail.material];
      const dv = dp && dp.variants[v.detail!.variant];
      // The dressed reed shader supplies its own swatch. Its legacy netted
      // high-pass colour is never sampled; omit that fetch from the plan.
      const projected = !!dp && /-projected$/.test(slot.pick.material) && slot.material.defines?.LIB_REED === undefined;
      const durl = projected ? (dv && tierMaps(dv).basecolor) || undefined : undefined;
      if (dp && durl) {
        u.uDetailTile.value = 1 / dp.scale_m[0];
        if (slot.grainM) u.uGrainScale.value.set(slot.grainM[0] / dp.scale_m[0], slot.grainM[1] / dp.scale_m[1]);
        u.uDetailAmount.value = v.detail!.strength ?? 1;
      }
      const full = jobsAt(maps, durl, Infinity);
      slot.core = full.core;
      slot.normal = full.normal;
      slot.kinds = [...full.core, ...full.normal].map((j) => j.kind!);
      // The phone tier as the opening view's lite load, where this session's tier is larger: only if it has every map the
      // session's tier has, and covers what its smallest map's width does.
      const phoneMaps = this.tier !== "phone" ? v.maps.phone ?? {} : {};
      const pd = projected && dv ? dv.maps.phone?.basecolor : undefined;
      const lite = jobsAt(phoneMaps, durl ? pd : undefined, 0);
      const liteJobs = [...lite.core, ...lite.normal];
      // Not for the water (its ripples, a normal map, bend the whole reflection: the phone tier's showed when it swapped)
      // nor a cut-out or blended card (its edges fall on other pixels at another tier: the reeds) (release 8's swap proof).
      const water = slot.key.endsWith("/water");
      if (!card && !water && liteJobs.length && slot.kinds.every((k) => liteJobs.some((j) => j.kind === k))) {
        slot.liteCap = Math.min(...liteJobs.map((j) => this.lib!.widths?.[j.url] ?? 0));
        for (const j of liteJobs) j.rank = slot.liteCap;
        slot.lite = liteJobs;
      }
      this.files.set(slot.key, [...slot.core, ...slot.normal].map((j) => j.url));
      if (!slot.kinds.length) for (const k of ["base", "orm", "normal", "detail"] as MapKind[]) slot.landed[k] = Infinity; // nothing to fetch
    }
    const reedPhoto = this.lib.reedPhoto;
    if (reedPhoto) {
      previews.push({ url: reedPhoto, apply: (texture) => {
        texture.colorSpace = SRGBColorSpace;
        for (const slot of this.slots.values()) if (slot.material.defines?.LIB_REED !== undefined) {
          slot.material.u.tReedPhoto.value = texture;
          slot.material.u.uReedPhotoReady.value = 1;
        }
      } });
    }
    const relief = this.lib.relief;
    if (relief) {
      const url = this.tier === "phone" ? relief.phone : relief.desktop;
      // Shared by every material. Load alongside the first previews so the first
      // draw and subsequent track changes have the same surface.
      previews.push({ url, apply: (texture) => {
        for (const slot of this.slots.values()) {
          slot.material.u.tReliefAtlas.value = texture;
          slot.material.u.uReliefReady.value = 1;
        }
      } });
      for (const files of this.files.values()) files.push(url);
    }
    const dust = tierMaps(this.lib.materials[DUST.material]?.variants[DUST.variant] ?? { color: "", maps: {} }).basecolor;
    if (dust) this.dustJob = { url: dust, apply: (t) => { dustUniforms.tDust.value = t; dustUniforms.uHasDust.value = 1; } };
    this.status.phase = "previews";
    this.status.pending = previews.length + [...this.slots.values()].reduce((a, s) => a + s.core.length + s.normal.length, 0) + (this.dustJob ? 1 : 0);

    const run = async (next: () => Job | null) => {
      const worker = async () => {
        for (let j = next(); j; j = next()) { await this.resumed; await this.run(j); }
      };
      await Promise.all(Array.from({ length: concurrency }, worker));
    };
    this.settleWaiters();
    await run(() => previews.shift() ?? null);
    this.previewPack = undefined; // Workers now own their slices. Release the whole archive after the preview queue drains.
    // The dust pattern with the previews: the opening view shows it (it came last, after every map, before release 8).
    if (this.dustJob) await this.run(this.dustJob);
    await this.planned;
    this.status.phase = "first view";
    this.checkFirstView();
    await run(() => this.nextFull());
    this.status.phase = "done";
  }

  /** Full-tier maps still to come, or one still crossfading in: a frame taken now may differ from one a moment later
   * (2 Dec: the visible-set proof's zoomed water view caught a sail's full tier landing between its captures). */
  get settling(): boolean {
    return this.status.pending > 0 || this.mips.busy || [...this.slots.values()].some((s) => s.fading || s.normalFading);
  }

  /** Eases each landed full tier in over its preview; call every frame. */
  update(dt: number): void {
    this.mips.step(dt);
    for (const s of this.slots.values()) {
      const u = s.material.u;
      if (s.fading) { u.uDetail.value = Math.min(1, u.uDetail.value + dt / FADE_S); if (u.uDetail.value >= 1) s.fading = false; }
      if (s.normalFading) { u.uNormalFade.value = Math.min(1, u.uNormalFade.value + dt / FADE_S); if (u.uNormalFade.value >= 1) s.normalFading = false; }
    }
  }

  /** Every loaded map's filtering (a check's comparison: anisotropy, and mipmaps on or off). */
  setFiltering(f: { anisotropy?: number; mipmaps?: boolean }): void {
    for (const p of this.loads.values()) void p.then((t) => {
      if (f.anisotropy !== undefined) t.anisotropy = f.anisotropy;
      if (f.mipmaps !== undefined) t.minFilter = f.mipmaps ? LinearMipmapLinearFilter : LinearFilter;
      t.needsUpdate = true;
    });
  }

  /** Back to the grey materials (for comparison and the checks). */
  grey(on: boolean): void {
    for (const slot of this.slots.values()) for (const m of slot.meshes) m.material = on ? this.originals.get(m)! : slot.material;
  }

  /** A slot's own normal map takes over from the one on loan: after the reveal its extra sharpness eases in. */
  private repay(slot: Slot, own: Texture): void {
    const lent = slot.lent;
    if (!lent) return;
    slot.lent = undefined;
    if (!this.instant) this.mips.add(own, (lent.image as { width: number }).width, FADE_S);
    lent.dispose();
  }

  private fadeIn(slot: Slot): void {
    // Colour and ORM land a moment apart: the fade starts with the first and carries the second. Behind the loading
    // screen there is nothing to ease: it shows at once.
    if (this.instant) { slot.material.u.uDetail.value = 1; slot.fading = false; return; }
    if (slot.material.u.uDetail.value < 1) slot.fading = true;
  }

  /** Every fade finished now (the reveal: nothing eases in after the loading screen lifts). */
  settle(): void {
    for (const s of this.slots.values()) {
      const u = s.material.u;
      if (u.uHasBase.value) u.uDetail.value = 1;
      if (u.uHasNormal.value) u.uNormalFade.value = 1;
      s.fading = s.normalFading = false;
    }
  }

  /** Slots still easing a landed map in (the checks: none at the reveal). */
  fadingCount(): number {
    let n = 0;
    for (const s of this.slots.values()) if (s.fading || s.normalFading) n++;
    return n;
  }

  /** Are these slots' full-tier maps all in (colour, ORM, normal, detail; a failed one counts, it stays reported)? */
  complete(keys: Iterable<string>): boolean {
    for (const k of keys) if (this.levelOf(k) < Infinity) return false;
    return true;
  }

  /** Does every slot have a tier at least as fine as it needs (texels across; a failed map counts, it stays reported)?
   * Of all its maps, or of the given kinds. */
  covers(needs: ReadonlyMap<string, number>, kinds?: readonly MapKind[]): boolean {
    for (const [k, n] of needs) if (this.levelOf(k, kinds) < n) return false;
    return true;
  }

  /** Resolves when every slot has what it needs (covers). */
  whenCovered(needs: ReadonlyMap<string, number>, kinds?: readonly MapKind[]): Promise<void> {
    if (this.started && this.covers(needs, kinds)) return Promise.resolve();
    return new Promise((resolve) => this.waiters.push({ needs, kinds, resolve }));
  }

  /**
   * Normal maps the opening view already holds, by slot: shown until this session's own arrive, so the swap from that
   * view changes nothing (they are the same maps, as sharp as it needs). A slot with its own already keeps it. The loan
   * can come before the model has its materials (apply): it waits for them.
   */
  lend(normals: ReadonlyMap<string, Texture>): void {
    this.loans = new Map(normals);
    this.takeLoans();
  }

  private loans = new Map<string, Texture>();

  private takeLoans(): void {
    for (const [key, texture] of this.loans) {
      const slot = this.slots.get(key);
      if (!slot) continue;
      this.loans.delete(key);
      if (slot.applied.normal > 0) continue;
      const u = slot.material.u;
      u.tNormal.value = slot.lent = texture;
      u.uHasNormal.value = 1;
      u.uNormalFade.value = 1;
    }
  }

  private settleWaiters(): void {
    this.waiters = this.waiters.filter((w) => { if (!this.covers(w.needs, w.kinds)) return true; w.resolve(); return false; });
  }

  /** Bytes of these slots' full-tier maps landed, and in all (a file counts once however many slots share it). */
  progress(keys: Iterable<string>): { done: number; total: number } {
    const urls = new Set<string>();
    for (const k of keys) for (const u of this.files.get(k) ?? []) urls.add(u);
    let done = 0, total = 0;
    for (const u of urls) { const b = this.lib?.sizes?.[u] ?? 1; total += b; if (this.doneUrls.has(u)) done += b; }
    return { done, total };
  }

  private resumed: Promise<void> = Promise.resolve();
  private resume: (() => void) | null = null;
  /** Hold the stream once the first view's files are all under way (a check's stand-in for a slow link). */
  holdAfterFirstView = false;

  /** Holds the stream before its next file, or lets it go on (a check's early switch: a track that isn't ready yet). */
  pause(on: boolean): void {
    if (on && !this.resume) this.resumed = new Promise((ok) => { this.resume = ok; });
    if (!on && this.resume) { this.resume(); this.resume = null; }
  }

  /** These slots next, before anything else still to come (a visitor switching to a track that isn't ready yet). */
  want(keys: readonly string[]): void {
    const first = keys.filter((k) => this.slots.has(k)), set = new Set(first);
    this.prioritize([...first, ...this.order.filter((k) => !set.has(k))], first.length);
  }

  /** The next full-tier file: the first view's colour and ORM (the opening frame), then the current track's, then its
   * normals; then the other slots in order (each colour, ORM, normal); then any slot left. */
  private nextFull(): Job | null {
    const slot = (k: string) => this.slots.get(k);
    if (this.firstJobs.length) return this.firstJobs.shift()!;
    // A check's slow link (holdAfterFirstView): everything after the first view waits for pause(false).
    if (this.holdAfterFirstView) { this.holdAfterFirstView = false; this.pause(true); }
    const here = this.order.slice(0, this.current);
    for (const k of here) { const s = slot(k); if (s?.core.length) return s.core.shift()!; }
    for (const k of here) { const s = slot(k); if (s?.normal.length) return s.normal.shift()!; }
    for (const k of this.order.slice(this.current)) {
      const s = slot(k);
      if (s?.core.length) return s.core.shift()!;
      if (s?.normal.length) return s.normal.shift()!;
    }
    for (const s of this.slots.values()) {
      if (s.core.length) return s.core.shift()!;
      if (s.normal.length) return s.normal.shift()!;
    }
    return null;
  }

  /** The first view: colour and ORM at the tier it needs (firstViewAt), then every map (fullDetailAt). */
  private checkFirstView(): void {
    if (this.status.phase === "colours" || this.status.phase === "previews" || !this.firstNeeds) return;
    const needs = [...this.firstNeeds];
    if (this.status.firstViewAt === null) {
      if (!needs.every(([k, n]) => this.levelOf(k, ["base", "orm"]) >= n)) return;
      this.status.firstViewAt = performance.now();
      this.status.firstViewReady = true;
      this.status.phase = "streaming";
    }
    if (this.status.fullDetailAt === null && needs.every(([k, n]) => this.levelOf(k) >= n)) this.status.fullDetailAt = performance.now();
  }

  /** A slot's level: the lowest tier landed among its maps (or the given ones), texels across; Infinity when full. */
  private levelOf(key: string, only?: readonly MapKind[]): number {
    const s = this.slots.get(key);
    if (!s) return Infinity;
    const kinds = only ? s.kinds.filter((k) => only.includes(k)) : s.kinds;
    return kinds.length ? Math.min(...kinds.map((k) => s.landed[k])) : Infinity;
  }

  private previewPack?: Promise<{ bytes: ArrayBuffer; files: Record<string, [number, number]> } | null>;

  private async loadMap(url: string): Promise<Texture> {
    const loader = await this.ktx2;
    const path = url.replace(/^\.?\//, "");
    if (path.startsWith("textures-preview/")) {
      this.previewPack ??= bundledJson<{ url: string; files: Record<string, [number, number]> }>("textures/preview-pack.json")
        .then(async (pack) => pack ? { files: pack.files, bytes: await fetchBytes(pack.url, { cache: "default", tries: 1 }) } : null)
        .catch(() => null);
      const pack = await this.previewPack;
      const range = pack?.files[path];
      const bytes = pack && previewMember(pack.bytes, range);
      if (bytes) return new Promise((ok, no) => loader.parse(bytes, ok, no));
    }
    return loader.loadAsync(url);
  }

  /** One file: fetched once however many slots use it (byte-identical maps share a URL), applied when it lands. */
  private async run(j: Job): Promise<void> {
    let p = this.loads.get(j.url);
    // A map is fetched once per URL: one wanted as a card's and as a tiling map keeps repeating (tiling must not break).
    const was = this.cardUrl.get(j.url);
    if (was !== undefined && was !== !!j.card) {
      console.warn(`[library] ${j.url} is a card's map and a tiling one: it repeats`);
      this.cardUrl.set(j.url, false);
      void p?.then((t) => { t.wrapT = RepeatWrapping; t.needsUpdate = true; }); // loaded clamped already: repeat it
    }
    else if (was === undefined) this.cardUrl.set(j.url, !!j.card);
    if (!p) {
      p = this.loadMap(j.url).then((t) => {
        t.userData.sourceUrl = j.url;
        // Tiling maps: KTX2Loader leaves textures clamped to their edges, which flattens every surface past the first
        // tile to one edge colour. A card's repeats along it only (wrapFor).
        const w = wrapFor(this.cardUrl.get(j.url) === true);
        t.wrapS = w.s; t.wrapT = w.t;
        t.anisotropy = 4;
        t.needsUpdate = true;
        // Up to the GPU as it lands: behind the loading screen, so the reveal's first frame uploads nothing; after it,
        // one map at a time as they come, not a burst on the first frame a track shows them.
        this.renderer.initTexture(t);
        return t;
      });
      this.loads.set(j.url, p);
    }
    try {
      j.apply(await p);
      this.status.loaded++;
    } catch (e) {
      this.status.failed.push(`${j.url}: ${e instanceof Error ? e.message : String(e)}`);
    }
    this.status.pending--;
    this.doneUrls.add(j.url);
    // A slot's map landed or failed at this tier (a failure stays on what it had, reported): its level may rise.
    if (j.slot && j.kind) {
      j.slot.landed[j.kind] = Math.max(j.slot.landed[j.kind], j.rank ?? Infinity);
      this.checkFirstView();
      this.settleWaiters();
    }
  }
}

function partOf(o: Object3D): string {
  for (let p: Object3D | null = o; p; p = p.parent) {
    const n = nodeName(p);
    if (n.startsWith("part:")) return n.slice(5);
  }
  return "";
}

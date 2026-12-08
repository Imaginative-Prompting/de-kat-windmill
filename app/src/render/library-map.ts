// Which library material (assets/materials/*, the material library's) each mesh of the GLB wears. The contract
// (docs/contract.md, "Materials: the model decides, the app follows"): the model assigns every visible mesh its material
// as material extras.library = { material, variant } (+ uv_scale_m, a tileable's tile size in metres) with TEXCOORD_0 for
// its UVs (glTF's own meaning: 1 = one repeat), and the app follows. For meshes the model hasn't assigned yet, a fallback picks from the mesh's grey material name and its part
// (and whether it sits below the stage, where chalk dust settles); it shrinks to nothing as the model covers every part.
// A check fails the asset step and the tests when a visible mesh has neither, or names something the catalog doesn't
// have, or a tileable lacks its UVs. Plain data, shared by the app, the asset step and the tests.

export interface Pick {
  material: string;
  variant: string;
}

/** Part finishes supply a complete set of maps and shader parameters. */
export function variantForPart<T>(authored: T & { byPart?: Record<string, T> }, part: string): T {
  return authored.byPart?.[part] ?? authored;
}

/** The model's assignment: a pick, and for a tileable its tile size in metres (TEXCOORD_0 already counts repeats; the size
 * is for the density check). */
export interface ModelPick extends Pick {
  uvScaleM?: [number, number];
  /** A camera-projected part's grain UV (TEXCOORD_2, contract faf953c): its tile size in metres (extras.library
   * uv2_scale_m), for the detail blend and the density check. */
  uv2ScaleM?: [number, number];
}

const FLOORS = /^(floor-\d|stage|stair-|ladder-|quay|dock)/;
const SAILS = /^sail-\d$/;

/** Surfaces the scene colours and lights itself (no library material): deliberate, not missing. */
export const ENVIRONMENT = new Set(["grey-ground"]);

/** The fallback: a library material from the mesh's grey material name, its part id, and whether it's below the stage. */
export function pickMaterial(grey: string, part: string, belowStage: boolean): Pick | null {
  const oak = { material: "weathered-oak", variant: belowStage ? "chalk-dusted" : "default" };
  switch (grey) {
    case "grey-wood":
    case "grey-wood-dark":
      if (SAILS.test(part)) return { material: "sail-lattice-wood", variant: "default" };
      if (part === "stage") return { material: "ext-stage-deck", variant: "chevron-wet" };
      if (FLOORS.test(part)) return { material: "worn-pine-floor", variant: "default" };
      return oak;
    case "grey-cog":
      return oak;
    case "grey-wood-dusted":
      return { material: "weathered-oak", variant: "chalk-dusted" };
    case "grey-stone":
      return /^runner-/.test(part) ? { material: "granite", variant: "default" } : { material: "hardstone-bluestone", variant: "default" };
    case "grey-bed-stone":
      return { material: "chalk-bed-curb", variant: "bed" };
    case "grey-iron":
      return part === "windshaft" ? { material: "cast-iron", variant: "default" } : { material: "wrought-iron", variant: "default" };
    case "grey-cast-iron":
      return { material: "cast-iron", variant: "default" };
    // Outside, the material library's footage-derived set (WP-21b, assets/materials/exterior_part_mapping.json).
    case "grey-paint":
      return part === "red-room" ? { material: "mill-paint-greens", variant: "red-accent" } : { material: "ext-mill-paint", variant: "zaans-green" };
    // Light paint is white everywhere: the winding wheel's maroon rim is grey-paint-red, and its light paint is the white
    // handle tips (spaken; the model build's release 3, IMG_2058). Release 1 painted the whole wheel light and mapped it red.
    case "grey-paint-light":
      return { material: "ext-mill-paint", variant: "rail-white" };
    case "grey-paint-blue":
      return { material: "ext-mill-paint", variant: "cap-blue" };
    case "grey-paint-red":
      return { material: "ext-mill-paint", variant: "wheel-red" };
    case "grey-paint-weeg":
      // The model's weeg paint is the light sage green of the octagon skirt and railing (blender/mill/geom.py;
      // assets/materials/exterior_part_mapping.json, stage_rail_slats_and_octagon_skirt).
      return { material: "ext-mill-paint", variant: "skirt-green" };
    case "grey-thatch":
      return { material: "ext-reed-thatch", variant: "mossy" };
    case "grey-thatch-netted":
      return { material: "ext-reed-thatch", variant: "netted" };
    case "grey-shed":
      return { material: "ext-shed-cladding", variant: "tarred-boarding" };
    case "grey-wall-interior":
      return { material: "kapperij-timber", variant: "wall-boards" };
    case "grey-roof":
      return { material: "ext-shed-cladding", variant: "red-pantiles" };
    case "grey-floor":
      return { material: "worn-pine-floor", variant: "default" };
    case "grey-floor-ground":
      return { material: "runner-floor-boards", variant: "default" };
    case "grey-post-timber":
      return { material: "runner-post-timber", variant: "default" };
    case "grey-stage-deck":
      return { material: "ext-stage-deck", variant: "chevron-wet" };
    case "grey-rope":
      return { material: "rope", variant: "indoor" };
    case "grey-sail":
      return { material: "ext-sailcloth-brown", variant: "default" };
    case "grey-sail-lattice":
      return { material: "sail-lattice-wood", variant: "default" };
    case "grey-water":
      // The Zaan: the material library's water, which carries the mirror (library.ts, mirror.ts).
      return { material: "env-zaan-water", variant: "default" };
    default:
      return null;
  }
}

/** The model's own pick from a material's extras (GLTFLoader puts them in material.userData), or null if it has none. */
export function modelPick(extras: unknown): ModelPick | null | "malformed" {
  const lib = (extras as { library?: unknown } | null | undefined)?.library;
  if (lib === undefined) return null;
  const l = lib as { material?: unknown; variant?: unknown; uv_scale_m?: unknown; uv2_scale_m?: unknown };
  if (!l || typeof l.material !== "string" || typeof l.variant !== "string") return "malformed";
  // A tile size: one positive number or a positive [u, v] pair, in metres.
  const size = (s: unknown): [number, number] | "malformed" => {
    const pair = typeof s === "number" ? [s, s] : s;
    return Array.isArray(pair) && pair.length === 2 && pair.every((x) => typeof x === "number" && x > 0) ? [pair[0], pair[1]] : "malformed";
  };
  const out: ModelPick = { material: l.material, variant: l.variant };
  if (l.uv_scale_m !== undefined) { const s = size(l.uv_scale_m); if (s === "malformed") return s; out.uvScaleM = s; }
  if (l.uv2_scale_m !== undefined) { const s = size(l.uv2_scale_m); if (s === "malformed") return s; out.uv2ScaleM = s; }
  return out;
}

/** One mesh as the check sees it. */
export interface MeshInfo {
  /** For messages: part and grey material. */
  part: string;
  material: string;
  extras: unknown;
  hasUv0: boolean;
}

/** How a mesh is dressed: by the model, by the fallback, as an environment surface, or not at all. */
export type Dressing =
  | { from: "model"; pick: ModelPick }
  | { from: "fallback"; pick: Pick }
  | { from: "environment" }
  | { from: "none"; why: string };

export function dress(m: MeshInfo, belowStage: boolean): Dressing {
  const own = modelPick(m.extras);
  if (own === "malformed") return { from: "none", why: "extras.library is malformed" };
  if (own) return { from: "model", pick: own };
  if (ENVIRONMENT.has(m.material)) return { from: "environment" };
  const fb = pickMaterial(m.material, m.part, belowStage);
  return fb ? { from: "fallback", pick: fb } : { from: "none", why: "no extras.library and no fallback pick" };
}

/** The catalog as the check needs it: material id → its variant ids. */
export type CatalogIndex = Map<string, Set<string>>;

/** Every way the meshes break the contract (empty = all dressed). Repeats are folded into one line per mesh kind. */
export function materialFailures(meshes: MeshInfo[], catalog: CatalogIndex): string[] {
  const out = new Map<string, number>();
  const fail = (msg: string) => out.set(msg, (out.get(msg) ?? 0) + 1);
  for (const m of meshes) {
    const at = `part:${m.part || "(none)"} (${m.material})`;
    for (const below of [false, true]) {
      const d = dress(m, below);
      if (d.from === "none") { fail(`${at}: ${d.why}`); break; }
      if (d.from === "environment") break;
      const { material, variant } = d.pick;
      if (!catalog.has(material)) fail(`${at}: material "${material}" isn't in the catalog`);
      else if (!catalog.get(material)!.has(variant)) fail(`${at}: "${material}" has no variant "${variant}"`);
      if (d.from === "model") {
        if (!m.hasUv0) fail(`${at}: extras.library names ${material}/${variant} but the mesh has no TEXCOORD_0`);
        break; // the model's pick doesn't depend on height
      }
    }
  }
  return [...out].map(([msg, n]) => (n > 1 ? `${msg} (${n} meshes)` : msg));
}

/** Every pick the meshes use (both heights for the fallback), for the asset step's list of textures to ship. */
export function usedPicks(meshes: MeshInfo[]): Pick[] {
  const seen = new Map<string, Pick>();
  for (const m of meshes) for (const below of [false, true]) {
    const d = dress(m, below);
    if (d.from === "model" || d.from === "fallback") seen.set(`${d.pick.material}/${d.pick.variant}`, { material: d.pick.material, variant: d.pick.variant });
  }
  return [...seen.values()];
}

export interface GltfJson {
  nodes?: { name?: string; mesh?: number; children?: number[] }[];
  meshes?: { primitives: { material?: number; attributes: Record<string, number | undefined> }[] }[];
  materials?: { name?: string; extras?: unknown }[];
}

/** Every primitive of a glTF (its JSON chunk) as the check sees it: part (nearest `part:` ancestor), material, extras, UVs. */
export function gltfMeshes(g: GltfJson): MeshInfo[] {
  const nodes = g.nodes ?? [];
  const parent = new Map<number, number>();
  nodes.forEach((n, i) => (n.children ?? []).forEach((c) => parent.set(c, i)));
  const partOf = (i: number): string => {
    for (let j: number | undefined = i; j !== undefined; j = parent.get(j)) {
      const name = nodes[j].name ?? "";
      if (name.startsWith("part:")) return name.slice(5);
    }
    return "";
  };
  const out: MeshInfo[] = [];
  nodes.forEach((n, i) => {
    if (n.mesh === undefined) return;
    for (const p of g.meshes?.[n.mesh]?.primitives ?? []) {
      const mat = p.material === undefined ? undefined : g.materials?.[p.material];
      out.push({ part: partOf(i), material: mat?.name ?? "", extras: mat?.extras, hasUv0: p.attributes.TEXCOORD_0 !== undefined });
    }
  });
  return out;
}

/** The chalk-dust overlay's pattern, sampled across the dusty floors. */
export const DUST = { material: "chalk-dust-overlay", variant: "default" };

/** The maps the app loads per material: colour, normal, and occlusion/roughness/metal packed in one. */
export const MAPS = ["basecolor", "orm", "normal"] as const;

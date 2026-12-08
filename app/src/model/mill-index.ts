// The mill as the app sees it: the scene graph plus its `part:` and `anchor:` nodes, from the GLB or the stand-in.
// GLTFLoader strips ':' from node names (PropertyBinding.sanitizeNodeName) and keeps the original in userData.name, so
// names are always read from userData.name first.

import type { Material, Mesh, Object3D } from "three";

export interface Mill {
  root: Object3D;
  source: "glb" | "standin";
  url?: string;
  parts: Map<string, Object3D>;
  anchors: Map<string, Object3D>;
  /** Meshes the camera checks against: floors and everything solid, glass included (a camera never passes a pane); not
   * cloth or water. */
  solids: Mesh[];
  /**
   * The see-through ones among the solids: glass (the Red Room's panes, review 1 Dec: the frames look through them).
   * A mesh is glass when its GLB material says so (isGlass): the library material it wears is a glass one (an id ending
   * in "-glass": window-glass; the lamps' frosted runner-lamp/glass is a lamp), or glTF itself makes it see-through
   * (KHR_materials_transmission, or blended with alpha under 0.7). Sight passes through it (probe.sees, the checks'
   * frame rays); room and clearance don't.
   */
  glass: Mesh[];
  /** Floors and ground, for the free camera. */
  floors: Mesh[];
  /** What's missing or odd against docs/contract.md. */
  report: string[];
  /** sha-256 of the GLB's bytes (for the baked tracks), when it could be computed. */
  sha256?: string;
}

/** docs/contract.md, "Names": what the app needs. */
export const REQUIRED_PARTS = [
  "cap", "windshaft", "sails", "sail-1", "sail-2", "sail-3", "sail-4", "brake-wheel", "brake-blocks", "brake-lever", "wallower",
  "upright-shaft", "lantern", "lower-wallower",
  "stone-wheel-n", "stone-wheel-s", "spindle-n", "spindle-s", "runner-frame-n", "runner-frame-s",
  "runner-n-1", "runner-n-2", "runner-s-1", "runner-s-2", "bed-n", "bed-s", "sweeps-n", "sweeps-s",
  "cam-wheel", "camshaft", "chisel-1", "tub", "tail", "winding-wheel",
  "floor-0", "floor-1", "floor-2", "stage",
];

export const REQUIRED_ANCHORS = [
  "ground-floor", "drive-floor", "stage-floor", "stage-door", "cap-centre", "runners-n", "runners-s", "kapperij",
  "winding-wheel", "mesh-brake-wallower", "mesh-lantern-stone", "view-water", "view-dyke",
];

/** Is this GLB material see-through glass? See Mill.glass. */
export function isGlass(mat: Material): boolean {
  const lib = (mat.userData?.library as { material?: string } | undefined)?.material;
  if (lib && /(^|-)glass$/.test(lib)) return true;
  return ((mat as Material & { transmission?: number }).transmission ?? 0) > 0 || (mat.transparent && mat.opacity < 0.7);
}

export function nodeName(o: Object3D): string {
  return (o.userData?.name as string | undefined) ?? o.name;
}

export function indexMill(root: Object3D, source: Mill["source"], url?: string): Mill {
  const parts = new Map<string, Object3D>();
  const anchors = new Map<string, Object3D>();
  const report: string[] = [];
  const solids: Mesh[] = [];
  const glass: Mesh[] = [];
  const floors: Mesh[] = [];
  root.traverse((o) => {
    const n = nodeName(o);
    if (n.startsWith("part:")) {
      const id = n.slice(5);
      if (parts.has(id)) report.push(`duplicate part:${id}`);
      else parts.set(id, o);
    } else if (n.startsWith("anchor:")) {
      const id = n.slice(7);
      if (anchors.has(id)) report.push(`duplicate anchor:${id}`);
      else anchors.set(id, o);
    }
  });
  for (const id of REQUIRED_PARTS) if (!parts.has(id)) report.push(`missing part:${id}`);
  for (const id of REQUIRED_ANCHORS) if (!anchors.has(id)) report.push(`missing anchor:${id}`);
  // Classify meshes by their nearest named ancestor.
  root.updateMatrixWorld(true);
  root.traverse((o) => {
    const m = o as Mesh;
    if (!m.isMesh) return;
    const mat = Array.isArray(m.material) ? m.material[0] : m.material;
    const see = !!mat && isGlass(mat);
    let p: Object3D | null = m;
    let owner = "";
    while (p) {
      const n = nodeName(p);
      if (n.startsWith("part:")) { owner = n.slice(5); break; }
      p = p.parent;
    }
    if (/^(floor-|stage$|ground$)/.test(owner)) floors.push(m);
    if (!/^(water|sails?$|sail-)/.test(owner)) { solids.push(m); if (see) glass.push(m); }
  });
  return { root, source, url, parts, anchors, solids, glass, floors, report };
}

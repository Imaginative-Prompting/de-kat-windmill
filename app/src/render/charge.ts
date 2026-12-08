// The charge on the beds (WP-32): what the visitor shovels in and the stones grind, drawn from the simulation's own
// bed maps (sim/grind/visual.ts bedMaps: per sector and ring, the charge's depth and the blend colour of its size mix)
// and its coarse pieces (coarseChunks: the lumps still big enough to see, by size class, with their own colour). A
// shovelful lands as a heap of lumps near the curb; the runners spread it, the lumps break up and the surface goes from
// the raw material's colour to the powder's. Nothing here is invented: depth, colour and pieces are the sim's.
//
// Per bed, two draws: the surface (an annulus displaced by the depth, coloured by the map, see-through where the layer
// is thin so the bed's own photographed surface shows) and the pieces (one instanced draw). Both are built in the bed's
// angle frame (its sector angle, increasing with the spindle angle: clockwise from above, like the scene's spindle) and
// turned each frame so the sim's runner 1 lies under the scene's runner 1 (they're driven by the same angle; the turn
// only fixes the frames' origin).

import { BufferAttribute, BufferGeometry, Color, DataTexture, Group, IcosahedronGeometry, InstancedMesh, LinearFilter, Matrix4, Mesh, Quaternion, RGBAFormat, SRGBColorSpace, Vector3 } from "three";
import { Plane, Ray } from "three";
import type { Camera, Object3D } from "three";
import model from "../../../blender/dimensions.json" with { type: "json" };
import { pairGeometry } from "../sim/grind/geometry.ts";
import { bedMapHeight, bedMapWidth } from "../sim/grind/visual.ts";
import { litLikeLibrary, swatchTexture } from "./library.ts";
import type { BedChunks, BedMaps } from "../simview/worker-visuals.ts";
import type { RunnerDust } from "../sim/grind/visual.ts";

type Pair = "n" | "s";
const TAU = Math.PI * 2;
/** The bed's top (the runners roll on it): the model's dimension, glTF y. */
const BED_TOP_Y = (model.dims as Record<string, { value: unknown }>)["beds.top_z"].value as number;
/**
 * The layer is drawn opaque from this depth; thinner, see-through in proportion (the bed's photo shows). A powder of
 * 20-50 um grains covers the stone within a fraction of a millimetre: at 4 mm the Red Room's 1.6 mm red ochre batch was
 * drawn 40% opaque over the pale photographed bed stone, red over beige: coral (30 Nov).
 */
const OPAQUE_DEPTH_M = 0.0006;
/** The surface's resolution: angular and radial vertices per map pixel column/row. */
const SEGMENTS = bedMapWidth, RINGS = bedMapHeight;
const MAX_PIECES = 256;

/** A sector angle (the bed's frame) and a radius to the bed group's local position: a bearing, clockwise from north. */
const local = (angleRad: number, radiusM: number, y: number, out = new Vector3()) =>
  out.set(Math.sin(angleRad) * radiusM, y, -Math.cos(angleRad) * radiusM);

class OneBed {
  readonly group = new Group();
  readonly surface: Mesh;
  readonly pieces: InstancedMesh;
  private texture: DataTexture;
  private pixels: Uint8Array;
  private positions: Float32Array;
  private spindle: Object3D;
  private runner1: Object3D;
  private inner: number;
  private outer: number;
  /** When each piece (by its stable id) first appeared, and where it rests: new ones fall onto the bed. */
  private born = new Map<number, number>();
  private resting: { matrix: Matrix4; fallFrom: number; born: number }[] = [];
  private first = true;

  constructor(pair: Pair, parts: ReadonlyMap<string, Object3D>) {
    const g = pairGeometry[pair];
    this.inner = g.innerRadiusM; this.outer = g.bedRadiusM;
    this.spindle = parts.get(`spindle-${pair}`)!;
    this.runner1 = parts.get(`runner-${pair}-1`)!;
    this.group.name = `charge-${pair}`;

    // The surface: (SEGMENTS + 1) × (RINGS + 1) vertices, u round the bed, v from the eye to the rim.
    const n = (SEGMENTS + 1) * (RINGS + 1);
    this.positions = new Float32Array(n * 3);
    const uv = new Float32Array(n * 2), index: number[] = [];
    for (let j = 0; j <= RINGS; j++) for (let i = 0; i <= SEGMENTS; i++) {
      const k = j * (SEGMENTS + 1) + i;
      uv[k * 2] = i / SEGMENTS; uv[k * 2 + 1] = j / RINGS;
      local((i / SEGMENTS) * TAU, this.inner + (this.outer - this.inner) * (j / RINGS), 0, V).toArray(this.positions, k * 3);
      if (i < SEGMENTS && j < RINGS) { const a = k, b = k + 1, c = k + SEGMENTS + 1, d = c + 1; index.push(a, c, b, b, c, d); }
    }
    const geo = new BufferGeometry();
    geo.setAttribute("position", new BufferAttribute(this.positions, 3));
    geo.setAttribute("uv", new BufferAttribute(uv, 2));
    geo.setIndex(index);
    geo.computeVertexNormals();
    this.pixels = new Uint8Array(bedMapWidth * bedMapHeight * 4);
    this.texture = new DataTexture(this.pixels, bedMapWidth, bedMapHeight, RGBAFormat);
    this.texture.colorSpace = SRGBColorSpace;
    this.texture.magFilter = this.texture.minFilter = LinearFilter;
    this.texture.needsUpdate = true;
    // Lit as the library's surfaces are (library.ts litLikeLibrary): the baked area's light, not the outdoor sky too.
    const surfaceMat = litLikeLibrary(this.texture, { alpha: true, roughness: 1 });
    surfaceMat.polygonOffset = true; surfaceMat.polygonOffsetFactor = -1; surfaceMat.polygonOffsetUnits = -1;
    this.surface = new Mesh(geo, surfaceMat);
    this.surface.name = `charge-surface-${pair}`;
    this.surface.renderOrder = 1;
    this.surface.frustumCulled = false; // its bounds change with the charge
    this.surface.visible = false;

    const piecesMat = litLikeLibrary(swatchTexture([255, 255, 255]), { roughness: 1 });
    piecesMat.flatShading = true;
    const ico = new IcosahedronGeometry(0.5, 0);
    ico.setAttribute("uv", new BufferAttribute(new Float32Array(ico.attributes.position.count * 2), 2));
    this.pieces = new InstancedMesh(ico, piecesMat, MAX_PIECES);
    this.pieces.name = `charge-pieces-${pair}`;
    this.pieces.count = 0;
    this.pieces.frustumCulled = false;
    for (const m of [this.surface, this.pieces]) { m.raycast = () => {}; m.userData.noReflect = true; this.group.add(m); }
  }

  /** New maps and pieces from the simulation. */
  set(map: BedMaps[Pair], pieces: BedChunks[Pair] | undefined): void {
    const { heightM, rgba, width, height } = map;
    let any = false;
    for (let i = 0; i < width * height; i++) {
      const depth = heightM[i];
      this.pixels[i * 4] = rgba[i * 4]; this.pixels[i * 4 + 1] = rgba[i * 4 + 1]; this.pixels[i * 4 + 2] = rgba[i * 4 + 2];
      this.pixels[i * 4 + 3] = depth > 0 ? Math.round(255 * Math.min(1, depth / OPAQUE_DEPTH_M)) : 0;
      if (depth > 0) any = true;
    }
    this.texture.needsUpdate = true;
    // Each vertex at the bed top plus the mean depth of the (up to four) map pixels round it.
    for (let j = 0; j <= RINGS; j++) for (let i = 0; i <= SEGMENTS; i++) {
      let sum = 0, count = 0;
      for (const dj of [-1, 0]) for (const di of [-1, 0]) {
        const y = j + dj, x = (i + di + width) % width;
        if (y < 0 || y >= height) continue;
        sum += heightM[y * width + x]; count++;
      }
      this.positions[(j * (SEGMENTS + 1) + i) * 3 + 1] = BED_TOP_Y + (count ? sum / count : 0) + 0.0005;
    }
    const geo = this.surface.geometry;
    geo.attributes.position.needsUpdate = true;
    geo.computeVertexNormals();
    this.surface.visible = any;

    // The pieces: on the surface at their cell, sized by their class, coloured as the sim colours them. A piece seen for
    // the first time (a shovelful landing) falls from a shovel's height; the first publication is already there.
    const list = pieces ?? [];
    const now = performance.now(), seen = new Set<number>();
    this.resting = [];
    const m = new Matrix4(), q = new Quaternion(), p = new Vector3(), sc = new Vector3(), c = new Color();
    let k = 0;
    for (const piece of list) {
      if (k >= MAX_PIECES) break;
      const a = ((piece.angleRad % TAU) + TAU) % TAU;
      const x = Math.min(width - 1, Math.floor((a / TAU) * width));
      const y = Math.min(height - 1, Math.max(0, Math.floor(((piece.radiusM - this.inner) / (this.outer - this.inner)) * height)));
      local(a, piece.radiusM, BED_TOP_Y + heightM[y * width + x] + piece.diameterM * 0.3, p);
      q.setFromAxisAngle(UP, piece.spinRad);
      sc.setScalar(piece.diameterM);
      m.compose(p, q, sc);
      seen.add(piece.id);
      if (!this.born.has(piece.id)) this.born.set(piece.id, this.first ? -1e9 : now);
      this.resting.push({ matrix: m.clone(), fallFrom: 0.45 + 0.25 * ((piece.id * 0.618) % 1), born: this.born.get(piece.id)! });
      this.pieces.setMatrixAt(k, m);
      this.pieces.setColorAt(k, c.setRGB(piece.colour[0] / 255, piece.colour[1] / 255, piece.colour[2] / 255, SRGBColorSpace));
      k++;
    }
    for (const id of this.born.keys()) if (!seen.has(id)) this.born.delete(id);
    this.first = false;
    this.pieces.count = k;
    this.pieces.instanceMatrix.needsUpdate = true;
    if (this.pieces.instanceColor) this.pieces.instanceColor.needsUpdate = true;
    this.pieces.visible = k > 0;
  }

  /** New pieces falling: y = rest + h − g t²/2 until they land (gravity accelerates, impacts land). */
  fall(now: number): void {
    let moving = false;
    const m = new Matrix4();
    for (let k = 0; k < this.resting.length; k++) {
      const r = this.resting[k], t = (now - r.born) / 1000;
      const fallS = Math.sqrt((2 * r.fallFrom) / 9.81);
      if (t >= fallS + 0.05) continue;
      const drop = t < 0 ? r.fallFrom : Math.max(0, r.fallFrom - 0.5 * 9.81 * t * t);
      m.copy(r.matrix);
      m.elements[13] += drop;
      this.pieces.setMatrixAt(k, m);
      moving = true;
    }
    if (moving || this.wasMoving) this.pieces.instanceMatrix.needsUpdate = true;
    this.wasMoving = moving;
  }
  private wasMoving = false;

  /** A world point on (or over) the bed to the bed's own frame: its sector angle and radius. */
  bedPoint(world: Vector3): { angleRad: number; radiusM: number } {
    const p = this.group.worldToLocal(world.clone());
    return { angleRad: ((Math.atan2(p.x, -p.z) % TAU) + TAU) % TAU, radiusM: Math.hypot(p.x, p.z) };
  }

  /** Line the bed's frame up with the scene: the spindle's axis, and the sim's runner 1 under the scene's. */
  place(runner1AngleRad: number | undefined): void {
    this.spindle.updateWorldMatrix(true, false);
    this.runner1.updateWorldMatrix(true, false);
    const axis = this.spindle.getWorldPosition(V), r = this.runner1.getWorldPosition(W);
    this.group.position.set(axis.x, 0, axis.z);
    if (runner1AngleRad === undefined) return;
    // The scene runner's bearing (clockwise from north, -z) minus the sim's angle for it: the frames' offset.
    const bearing = Math.atan2(r.x - axis.x, -(r.z - axis.z));
    this.group.rotation.y = -(bearing - runner1AngleRad);
  }
}

const V = new Vector3(), W = new Vector3(), UP = new Vector3(0, 1, 0);

export class BedCharges {
  readonly beds: Record<Pair, OneBed>;
  private version = -1;

  constructor(parts: ReadonlyMap<string, Object3D>, parent: Object3D) {
    this.beds = { n: new OneBed("n", parts), s: new OneBed("s", parts) };
    for (const b of Object.values(this.beds)) parent.add(b.group);
  }

  /** Each frame, from the sim view's frame: new maps when they change; the frames lined up from the runners' dust. */
  update(maps: BedMaps | undefined, chunks: BedChunks | undefined, version: number, dust: Record<Pair, RunnerDust[]> | undefined): void {
    if (maps && version !== this.version) {
      this.version = version;
      for (const p of ["n", "s"] as const) this.beds[p].set(maps[p], chunks?.[p]);
    }
    const now = performance.now();
    for (const p of ["n", "s"] as const) { this.beds[p].place(dust?.[p]?.find((d) => d.runner === 1)?.angleRad); this.beds[p].fall(now); }
  }

  /** Where on a bed the view looks: the bed point under the screen point (ndc y), on the bed's top; null off the bed. */
  aim(pair: Pair, camera: Camera, ndcY: number): { angleRad: number; radiusM: number } | null {
    const ray = new Ray().copy(new Ray(camera.position.clone(), new Vector3(0, ndcY, 0.5).unproject(camera).sub(camera.position).normalize()));
    const hit = ray.intersectPlane(new Plane(new Vector3(0, 1, 0), -BED_TOP_Y), new Vector3());
    if (!hit) return null;
    const b = this.beds[pair].bedPoint(hit), g = pairGeometry[pair];
    if (b.radiusM < g.innerRadiusM || b.radiusM > g.bedRadiusM + 0.3) return null;
    // A shovelful goes near the curb, in front of the runners: the outer band, where the miller's own goes (bed.ts).
    return { angleRad: b.angleRad, radiusM: Math.min(g.bedRadiusM - 0.05, Math.max(g.bedRadiusM - 0.25, b.radiusM)) };
  }
}

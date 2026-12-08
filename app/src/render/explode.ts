// The exploded view (r13): `set(a)` and, before each render, `apply()`; at 0 the mill is drawn exactly as it was.
//
// Nothing in the model, its batches or its baked copies is changed. While a > 0, every drawn mesh that holds something
// that moves is put on the layer no camera draws, and a piece made from it is drawn instead: the same vertices, material
// and lightmap, cut up by group (explode-cut.ts) and rigidly skinned to one bone per (group, turning node), so a wheel
// that turns goes on turning wherever its group has gone. Meshes that wear the same material are one piece, whatever
// they are cut from (a phone has 150 draws): their vertices brought into the world's frame where the material is laid by
// its UVs alone (as batch.ts does for the closed mill), else only those that already share a frame. The pieces are built once, on the first opening, and again
// only if what the mill draws has changed since (the grey view, a baked area arriving). What fades (the shed, the Red
// Room's walls) lies last in its piece, and while it is part-way it is drawn apart, blended by a constant, in a copy of
// the material; before that it is drawn with the rest, and once gone not at all (explode-plan.ts drawsOf).

import {
  BufferAttribute, BufferGeometry, ConstantAlphaFactor, CustomBlending, Group, Matrix3, Matrix4, Mesh, OneMinusConstantAlphaFactor,
  Quaternion, Skeleton, SkinnedMesh, Uint16BufferAttribute, Vector3,
} from "three";
import type { Bone, Camera, Material, Object3D, Scene, Texture, WebGLRenderer } from "three";
import { HIDDEN_LAYER } from "./batch.ts";
import { partition, type Corner, type Tri } from "./explode-cut.ts";
import { drawsOf, FADES, fadeKey, intoCapFrame, lightFade, opacityOf, placeOf, type Pose, type Run, type Vec3 } from "./explode-plan.ts";
import { libraryExplode } from "./library.ts";
import { REFLECT_LAYER } from "./mirror.ts";
import { nodeName } from "../model/mill.ts";

export interface ExploderOptions {
  /** The mill: its meshes, its batches and the baked copies. */
  root: Object3D;
  /** Where the pieces are drawn (a node with no transform). */
  scene: Object3D;
  parts: ReadonlyMap<string, Object3D>;
  /** The nodes the drive and the hinges turn. */
  movers: Iterable<Object3D>;
  /** Loose objects that ride with a group while it is away (the tub's charge, drawn outside the mill's graph). */
  riders?: () => { object: Object3D; group: string }[];
  /** Called before the mill is cut or opened: whatever is laid over its parts as they stand closed comes off. */
  beforeOpen?: () => void;
}

interface Bound { group: string; anchor: Object3D | null; node: Object3D }
interface Piece {
  mesh: SkinnedMesh;
  bones: Bound[];
  /** Its triangles by mesh cut from and fade, in FADES' order. */
  runs: (Run & { source: Mesh })[];
  /** The material of what is solid, then a see-through copy for each fade in it. */
  materials: Material[];
}
/** One mesh's share of a piece: its groups that fade alike. */
interface Share { source: Mesh; fade: (typeof FADES)[number]; list: [string, Tri[]][]; skinned: SkinnedMesh | null; mover: Object3D | null; whole: boolean; to: Matrix4 | null; showsWith: string }

export class Exploder {
  private amount = 0;
  private open = false;
  private built: { signature: string; pieces: Piece[]; sources: Mesh[]; fades: { key: string; from: Material; to: Material }[] } | null = null;
  private readonly holder = new Group();
  private readonly masks = new Map<Mesh, number>();
  private readonly rode = new Map<Object3D, Vector3>();
  private readonly movers: Set<Object3D>;
  private shaftSign = 0;
  private readonly o: ExploderOptions;
  /** Triangles and draws of the pieces (the perf check reads them). */
  readonly stats = { pieces: 0, triangles: 0, buildMs: 0, applyMs: 0, groups: [] as string[] };

  constructor(options: ExploderOptions) {
    this.o = options;
    this.movers = new Set(options.movers);
    this.holder.name = "exploded";
    this.holder.visible = false;
    options.scene.add(this.holder);
  }

  /** How far the mill is opened, 0..1. Takes effect at the next apply(). */
  set(a: number): void {
    this.amount = Number.isFinite(a) ? Math.min(1, Math.max(0, a)) : 0;
  }

  get(): number {
    return this.amount;
  }

  /** Which way the windshaft points now (out through the nose), in the model's frame. */
  windshaft(): [number, number, number] {
    return this.pose().windshaft;
  }

  /** Is the mill drawn opened now? */
  get active(): boolean {
    return this.open;
  }

  /**
   * Cut the pieces and compile their programs ahead of the first opening, so it plays without a stall. The mill stays
   * drawn closed. Resolves when the programs are ready.
   */
  async prepare(renderer: Pick<WebGLRenderer, "compileAsync">, camera: Camera, scene: Scene): Promise<void> {
    if (this.open) return;
    this.openUp();
    const compiled = renderer.compileAsync(this.holder, camera, scene); // collects the materials now, then waits
    this.close();
    await compiled;
  }

  /** Before a render (after the machine has been posed): everything where the amount says. */
  apply(): boolean {
    const a = this.amount;
    if (a <= 0) {
      if (this.open) this.close();
      return false;
    }
    if (!this.open) this.openUp();
    const t0 = performance.now();
    this.o.root.updateMatrixWorld();
    const pose = this.pose();
    const places = new Map<string, Matrix4>();
    const place = (group: string): Matrix4 => {
      let m = places.get(group);
      if (!m) places.set(group, (m = placeOf(group, a, pose)));
      return m;
    };
    for (const f of this.built!.fades) {
      f.to.blendAlpha = opacityOf(f.key, a);
      const from = f.from as Material & { lightMap?: Texture | null }, to = f.to as Material & { lightMap?: Texture | null };
      if (to.lightMap !== from.lightMap) to.lightMap = from.lightMap;
    }
    for (const p of this.built!.pieces) {
      const draws = drawsOf(p.runs, a, p.materials[0].transparent, (i) => inGraph(p.runs[i].source));
      p.mesh.visible = draws.length > 0;
      if (!p.mesh.visible) continue;
      const geometry = p.mesh.geometry;
      if (draws.length === 1) {
        p.mesh.material = p.materials[draws[0].materialIndex];
        geometry.clearGroups();
        geometry.setDrawRange(draws[0].start, draws[0].count);
      } else {
        p.mesh.material = p.materials;
        geometry.groups = draws;
        geometry.setDrawRange(0, Infinity);
      }
      for (const b of p.bones) {
        if (b.anchor) b.node.matrixWorld.multiplyMatrices(place(b.group), b.anchor.matrixWorld);
        else b.node.matrixWorld.copy(place(b.group));
      }
    }
    for (const r of this.o.riders?.() ?? []) {
      let rest = this.rode.get(r.object);
      if (!rest) this.rode.set(r.object, (rest = r.object.position.clone()));
      const e = place(r.group).elements;
      r.object.position.set(rest.x + e[12], rest.y + e[13], rest.z + e[14]);
    }
    libraryExplode.light.value = lightFade(a);
    libraryExplode.on.value = 1;
    this.stats.applyMs = performance.now() - t0;
    return true;
  }

  private openUp(): void {
    this.o.beforeOpen?.();
    this.o.root.updateMatrixWorld(true);
    const sources = this.drawnMeshes();
    const signature = sources.map((m) => m.id).join(",");
    if (this.built?.signature !== signature) {
      this.dispose();
      this.built = this.build(sources, signature);
    }
    for (const m of this.built.sources) {
      this.masks.set(m, m.layers.mask);
      m.layers.set(HIDDEN_LAYER);
    }
    this.holder.visible = true;
    this.open = true;
  }

  private close(): void {
    for (const [m, mask] of this.masks) m.layers.mask = mask;
    this.masks.clear();
    for (const [o, at] of this.rode) o.position.copy(at);
    this.rode.clear();
    this.holder.visible = false;
    libraryExplode.light.value = 0;
    libraryExplode.on.value = 0;
    this.open = false;
  }

  /** What the main camera draws of the mill now (a sail's other cloth settings too: they swap while it is open). */
  private drawnMeshes(): Mesh[] {
    const out: Mesh[] = [];
    this.o.root.traverse((o) => {
      const m = o as Mesh;
      if (!m.isMesh || (m as { isInstancedMesh?: boolean }).isInstancedMesh || !m.layers.isEnabled(0) || m.name === "light-shafts") return;
      for (let p: Object3D | null = m; p; p = p.parent) if (!p.visible && !nodeName(p).startsWith("cloth:")) return;
      out.push(m);
    });
    return out;
  }

  private build(sources: Mesh[], signature: string): NonNullable<Exploder["built"]> {
    const t0 = performance.now();
    const pieces: Piece[] = [], used: Mesh[] = [];
    const fades: NonNullable<Exploder["built"]>["fades"] = [];
    const fadeMaterial = (from: Material, key: string): Material => {
      let f = fades.find((x) => x.from === from && x.key === key);
      if (!f) {
        const to = from.clone();
        to.blending = CustomBlending;
        to.blendSrc = ConstantAlphaFactor;
        to.blendDst = OneMinusConstantAlphaFactor;
        to.transparent = true;
        to.depthWrite = true;
        fades.push((f = { key, from, to }));
      }
      return f.to;
    };
    const groups = new Set<string>();
    let triangles = 0;
    const shaft = this.pose().windshaft, heading = Math.atan2(shaft[1], shaft[0]);
    // Every mesh's shares, together where they can be one draw: the same material, vertex layout and way of being drawn.
    // Some materials are laid by the vertices' own coordinates, which therefore stay put: those share a frame too.
    const alike = new Map<string, Share[]>();
    for (const source of sources) {
      const shares = sharesOf(source, this.o.parts, heading);
      const named = [...shares.keys()];
      if (!named.length || named.every((g) => g === "stay")) continue;
      for (const g of named) groups.add(g);
      used.push(source);
      const skinned = (source as SkinnedMesh).isSkinnedMesh ? (source as SkinnedMesh) : null;
      const mover = skinned ? null : moverOf(source, this.movers, this.o.root);
      const bind = skinned ? skinned.bindMatrix : source.matrixWorld;
      const free = framesFree(source.material as Material, source.geometry);
      const key = [
        (source.material as Material).id, layoutOf(source.geometry), source.castShadow, source.receiveShadow, source.renderOrder, !!source.userData.noReflect,
        free ? "world" : `${source.matrixWorld.elements.join(",")}|${bind.elements.join(",")}`,
      ].join("|");
      // Into the world's frame. A mirrored mesh's triangles are turned over there (three does that by its matrix).
      const to = free ? bind.clone() : null;
      let into = alike.get(key);
      if (!into) alike.set(key, (into = []));
      const byFade = new Map<Share["fade"], [string, Tri[]][]>();
      for (const [group, tris] of shares) {
        const fade = fadeKey(group);
        if (!byFade.has(fade)) byFade.set(fade, []);
        byFade.get(fade)!.push([group, tris]);
      }
      // A mesh that goes whole with a turning node follows its own matrix, whatever turns it.
      for (const [fade, list] of byFade) into.push({ source, fade, list, skinned, mover, whole: !skinned && !!mover && named.length === 1, to, showsWith: showsWith(source) });
    }
    for (const shares of alike.values()) {
      // By fade, and within one the meshes that are shown together (a sail setting's four cloths) side by side.
      shares.sort((x, y) => FADES.indexOf(x.fade) - FADES.indexOf(y.fade) || x.showsWith.localeCompare(y.showsWith));
      const first = shares[0].source, base = first.material as Material;
      const fadesHere = [...new Set(shares.map((s) => s.fade).filter(Boolean))];
      const bones: Bound[] = [], inverses: Matrix4[] = [];
      const ids = new Map<string, number>();
      const writer = new PieceWriter(first.geometry);
      const runs: Piece["runs"] = [];
      for (const { source, fade, list, skinned, mover, whole, to } of shares) {
        const boneFor = (group: string, joint: number): number => {
          const anchor: Object3D | null = skinned ? skinned.skeleton.bones[joint] : whole ? source : mover;
          const inverse = skinned ? skinned.skeleton.boneInverses[joint] : anchor ? anchor.matrixWorld.clone().invert() : new Matrix4();
          const id = `${group}|${anchor?.id ?? 0}|${inverse.elements.join(",")}`;
          let b = ids.get(id);
          if (b === undefined) {
            ids.set(id, (b = bones.length));
            const node = new Group();
            node.name = group; // (the phone check reads which of a piece's vertices move)
            bones.push({ group, anchor, node });
            inverses.push(inverse.clone());
          }
          return b;
        };
        const start = writer.count;
        writer.add(source.geometry, list, boneFor, skinned, to, !!to && source.matrixWorld.determinant() < 0);
        runs.push({ source, fade, slot: fadesHere.indexOf(fade) + 1, start, count: writer.count - start });
      }
      triangles += writer.count / 3;
      const materials = [base, ...fadesHere.map((fade) => fadeMaterial(base, fade))];
      const mesh = new SkinnedMesh(writer.geometry(), materials); // all of them, so that prepare() compiles every one
      const { skinned, to } = shares[0];
      const frame = to ? new Matrix4() : first.matrixWorld;
      mesh.matrixAutoUpdate = false;
      mesh.matrix.copy(frame);
      mesh.matrixWorld.copy(frame);
      mesh.frustumCulled = false;
      mesh.bind(new Skeleton(bones.map((b) => b.node) as Bone[], inverses), to ? frame : skinned ? skinned.bindMatrix : first.matrixWorld);
      dress(mesh, first);
      pieces.push({ mesh, bones, runs, materials });
      this.holder.add(mesh);
    }
    Object.assign(this.stats, { pieces: pieces.length, triangles, buildMs: Math.round(performance.now() - t0), groups: [...groups].sort() });
    return { signature, pieces, sources: used, fades };
  }

  private dispose(): void {
    for (const p of this.built?.pieces ?? []) {
      p.mesh.geometry.dispose();
      p.mesh.skeleton.dispose();
      this.holder.remove(p.mesh);
    }
    for (const f of this.built?.fades ?? []) f.to.dispose();
    this.built = null;
  }

  /** Where the windshaft points now (out through the nose), in the model's frame. */
  private pose(): Pose {
    const shaft = this.o.parts.get("windshaft"), sails = this.o.parts.get("sails");
    if (!shaft) return { windshaft: [0, -1, 0] };
    const axis = new Vector3(0, 1, 0).applyQuaternion(shaft.getWorldQuaternion(new Quaternion()));
    if (!this.shaftSign) {
      // Which way along its axis the sails hang (the same at every angle and yaw).
      const centre = new Vector3(), box = [new Vector3(Infinity, Infinity, Infinity), new Vector3(-Infinity, -Infinity, -Infinity)];
      sails?.traverse((o) => {
        const m = o as Mesh;
        if (!m.isMesh || m.userData.batch) return;
        m.geometry.computeBoundingBox();
        const b = m.geometry.boundingBox!.clone().applyMatrix4(m.matrixWorld);
        box[0].min(b.min);
        box[1].max(b.max);
      });
      if (Number.isFinite(box[0].x)) centre.addVectors(box[0], box[1]).multiplyScalar(0.5);
      this.shaftSign = centre.sub(shaft.getWorldPosition(new Vector3())).dot(axis) < 0 ? -1 : 1;
    }
    axis.multiplyScalar(this.shaftSign).normalize();
    return { windshaft: [axis.x, -axis.z, axis.y] as Vec3 };
  }
}

/** Is it and every ancestor visible? */
function inGraph(o: Object3D): boolean {
  for (let p: Object3D | null = o; p; p = p.parent) if (!p.visible) return false;
  return true;
}

function moverOf(o: Object3D, movers: Set<Object3D>, root: Object3D): Object3D | null {
  for (let p: Object3D | null = o; p && p !== root; p = p.parent) if (movers.has(p)) return p;
  return null;
}

/** A piece drawn as its source is: shadows, order, in the water's reflection; never picked, probed or counted as a part. */
function dress(mesh: Mesh, source: Mesh): Mesh {
  mesh.name = `exploded:${source.name}`;
  mesh.castShadow = source.castShadow;
  mesh.receiveShadow = source.receiveShadow;
  mesh.renderOrder = source.renderOrder;
  mesh.userData.batch = true;
  if (!source.userData.noReflect) mesh.layers.enable(REFLECT_LAYER);
  mesh.raycast = () => {};
  return mesh;
}

/** The part ids a mesh of the mill belongs to, its own first (a baked copy says its unit; others, their ancestors). */
export function partsOf(m: Object3D, parts: ReadonlyMap<string, Object3D>): string[] {
  const unit = (m.userData.unit as string | undefined)?.split("|")[0];
  const ids: string[] = [];
  for (let p: Object3D | null = unit ? parts.get(unit) ?? null : m; p; p = p.parent) {
    const n = nodeName(p);
    if (n.startsWith("part:")) ids.push(n.slice(5));
  }
  if (unit && !ids.length) ids.push(unit);
  return ids;
}

/**
 * A drawn mesh's triangles by group. A batch is its members laid end to end (batch.ts), each shared out by its own parts;
 * vertex numbers are the drawn mesh's own.
 */
function sharesOf(source: Mesh, parts: ReadonlyMap<string, Object3D>, heading: number): Map<string, Tri[]> {
  const geo = source.geometry, P = geo.attributes.position, index = geo.index;
  if (!P) return new Map();
  const skinned = (source as SkinnedMesh).isSkinnedMesh ? (source as SkinnedMesh) : null;
  const joints = skinned?.skeleton.bones.map((b, i) => new Matrix4().multiplyMatrices(b.matrixWorld, skinned.skeleton.boneInverses[i]).multiply(skinned.bindMatrix));
  const v = new Vector3();
  const members = source.userData.batch && Array.isArray(source.userData.members) ? (source.userData.members as Mesh[]) : [source];
  const total = index ? index.count : P.count;
  const out = new Map<string, Tri[]>();
  let at = 0;
  for (const member of members) {
    const count = members.length === 1 ? total : member.geometry.index ? member.geometry.index.count : member.geometry.attributes.position.count;
    const local = new Map<number, number>(), global: number[] = [], position: number[] = [], tris: number[] = [];
    for (let i = at; i < at + count; i++) {
      const g = index ? index.getX(i) : i;
      let l = local.get(g);
      if (l === undefined) {
        local.set(g, (l = global.length));
        global.push(g);
        v.fromBufferAttribute(P, g);
        v.applyMatrix4(skinned ? joints![geo.attributes.skinIndex.getX(g)] : source.matrixWorld);
        position.push(v.x, -v.z, v.y); // three's frame into the model's
      }
      tris.push(l);
    }
    at += count;
    const ids = partsOf(member, parts);
    if (ids.includes("cap")) intoCapFrame(position, heading);
    for (const [group, list] of partition(position, tris, ids)) {
      let into = out.get(group);
      if (!into) out.set(group, (into = []));
      for (const t of list) into.push(t.map((c) => ({ v: c.v.map((l) => global[l]), w: c.w })) as Tri);
    }
  }
  return out;
}

/**
 * May this mesh's vertices be moved into another frame without changing how it looks? Where the library lays the material
 * by its UVs (batch.ts re-frames the same ones): not triplanar, not the reeds (their own offsets), not a projected one
 * whose grain is still laid by the vertices' coordinates.
 */
function framesFree(material: Material, geometry: BufferGeometry): boolean {
  const defines = (material as Material & { defines?: Record<string, unknown> }).defines ?? {};
  return material.name.startsWith("lib:") && "LIB_UV" in defines && !("LIB_REED" in defines) && !("LIB_PROJECTED" in defines && !("LIB_GRAIN_UV" in defines))
    && layoutNames(geometry).every((n) => /^(position|normal|tangent|color|uv\d?)$/.test(n));
}

/** What a mesh is shown with: the sail setting it belongs to, if any. */
function showsWith(o: Object3D): string {
  for (let p: Object3D | null = o; p; p = p.parent) if (nodeName(p).startsWith("cloth:")) return nodeName(p);
  return "";
}

const layoutNames = (g: BufferGeometry) => Object.keys(g.attributes).filter((n) => n !== "skinIndex" && n !== "skinWeight").sort();
const layoutOf = (g: BufferGeometry) => layoutNames(g).map((n) => `${n}${g.attributes[n].itemSize}`).join("+");

/** The geometry of one piece: its triangles' vertices (cut corners blended), each bound whole to its group's bone. */
class PieceWriter {
  private readonly names: string[];
  private readonly sizes: number[];
  private readonly data: number[][];
  private readonly bone: number[] = [];
  private readonly index: number[] = [];

  /** `like`: any of the geometries to be added (they share its attributes). */
  constructor(like: BufferGeometry) {
    this.names = layoutNames(like);
    this.sizes = this.names.map((n) => like.attributes[n].itemSize);
    this.data = this.names.map(() => []);
  }

  /** Indices so far. */
  get count(): number {
    return this.index.length;
  }

  /** `to`: the frame the vertices are brought into (null: left as they are); `turnOver`: reverse the triangles. */
  add(source: BufferGeometry, list: [string, Tri[]][], boneFor: (group: string, joint: number) => number, skinned: SkinnedMesh | null, to: Matrix4 | null, turnOver: boolean): void {
    const attrs = this.names.map((n) => source.attributes[n]);
    const normals = to ? new Matrix3().getNormalMatrix(to) : null, directions = to ? new Matrix3().setFromMatrix4(to) : null;
    const hand = to && to.determinant() < 0 ? -1 : 1;
    const v = new Vector3();
    const known = new Map<string, number>();
    const joint = (g: number) => (skinned ? source.attributes.skinIndex.getX(g) : 0);
    const vertex = (c: Corner, group: string): number => {
      const whole = c.w[0] === 1 ? c.v[0] : c.w[1] === 1 ? c.v[1] : c.w[2] === 1 ? c.v[2] : -1;
      const key = whole >= 0 ? `${group}:${whole}` : "";
      const had = key ? known.get(key) : undefined;
      if (had !== undefined) return had;
      const id = this.bone.length;
      attrs.forEach((a, k) => {
        const value: number[] = [];
        for (let i = 0; i < a.itemSize; i++) value.push(c.w[0] * a.getComponent(c.v[0], i) + c.w[1] * a.getComponent(c.v[1], i) + c.w[2] * a.getComponent(c.v[2], i));
        const name = this.names[k];
        if (to && (name === "position" || name === "normal" || name === "tangent")) {
          v.fromArray(value);
          if (name === "position") v.applyMatrix4(to);
          else v.applyMatrix3(name === "normal" ? normals! : directions!).normalize();
          v.toArray(value);
          if (name === "tangent") value[3] *= hand;
        }
        this.data[k].push(...value);
      });
      this.bone.push(boneFor(group, joint(c.v[0])));
      if (key) known.set(key, id);
      return id;
    };
    for (const [group, tris] of list) {
      for (const t of tris) this.index.push(vertex(t[0], group), vertex(t[turnOver ? 2 : 1], group), vertex(t[turnOver ? 1 : 2], group));
    }
  }

  geometry(): BufferGeometry {
    const geo = new BufferGeometry(), n = this.bone.length;
    this.names.forEach((name, k) => geo.setAttribute(name, new BufferAttribute(new Float32Array(this.data[k]), this.sizes[k])));
    const skinIndex = new Uint16Array(n * 4), skinWeight = new Float32Array(n * 4);
    this.bone.forEach((b, i) => { skinIndex[i * 4] = b; skinWeight[i * 4] = 1; });
    geo.setAttribute("skinIndex", new Uint16BufferAttribute(skinIndex, 4));
    geo.setAttribute("skinWeight", new BufferAttribute(skinWeight, 4));
    geo.setIndex(new BufferAttribute(n > 65535 ? new Uint32Array(this.index) : new Uint16Array(this.index), 1));
    geo.computeBoundingSphere();
    return geo;
  }
}

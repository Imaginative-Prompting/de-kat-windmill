// Overview Mode 3D scene layer (release 13):
//   - Lazy initialization (zero allocations / zero bytes on initial page load).
//   - 3-way shell mode: "ghost" (18% translucent architectural glass), "cutaway" (live vertical clipping plane),
//     or "solid" (original materials), partitioned accurately at part:/obj: level so yard props, interior display
//     cases, and all cap/internal machinery stay opaque.
//   - Glowing Okabe–Ito 3D track ribbons along every track's real Catmull-Rom spline, live-synced to the cap frame,
//     with forgiving raycast hit proxies (r = 0.50 m) for effortless mobile tapping.

import {
  Box3,
  CatmullRomCurve3,
  Color,
  DoubleSide,
  Group,
  Matrix4,
  Mesh,
  MeshBasicMaterial,
  Plane,
  Raycaster,
  SphereGeometry,
  TubeGeometry,
  Vector2,
  Vector3,
} from "three";
import type { Material, Object3D, PerspectiveCamera, Scene } from "three";
import { nodeName } from "../model/mill.ts";
import type { Mill } from "../model/mill.ts";
import type { Section, Track } from "../tour/types.ts";
import { radiusM as sailTipM } from "../sim/sails.ts";

export type OverviewShellMode = "ghost" | "cutaway" | "solid";

/** Colour-blind-safe Okabe–Ito palette for Overview track ribbons & legend dots. */
export const OVERVIEW_SECTION_COLORS: Record<Section, number> = {
  outside: 0x56b4e9,        // sky blue
  air: 0xf0e442,            // yellow (the air orbit stood apart in this colour before it had its own section)
  stage: 0xe69f00,          // amber
  "ground-floor": 0x009e73, // bluish green
  "drive-floor": 0xd55e00,  // vermilion
  special: 0xcc79a7,        // reddish purple
};

/** Highlight colour for the must-have aerial orbit track so it stands apart from interior special tracks. */
export const OVERVIEW_AIR_COLOR = 0xf0e442; // Okabe–Ito yellow

export function overviewTrackColor(track: Pick<Track, "id" | "section">): number {
  if (track.id === "cap-air-orbit") return OVERVIEW_AIR_COLOR;
  return OVERVIEW_SECTION_COLORS[track.section] ?? 0xe69f00;
}

export function overviewTrackHex(track: Pick<Track, "id" | "section">): string {
  return `#${overviewTrackColor(track).toString(16).padStart(6, "0")}`;
}

const WEEG_YARD_PREFIXES = [
  "obj:ext-drying-shed-",
  "obj:ext-east-entry-",
  "obj:ext-east-flagpole",
  "obj:ext-east-yard-",
  "obj:ext-north-",
  "obj:ext-nw-third-",
  "obj:ext-south-quay-",
  "obj:ext-yard-millstones",
];

const SHED_INTERIOR_KEEP = [
  "obj:aframe-open",
  "obj:bench-gf-",
  "obj:cabinet-gf-",
  "obj:display-case-gf-",
  "obj:fence-gf-",
];

function startsWithAny(name: string, prefixes: readonly string[]): boolean {
  return prefixes.some((p) => name.startsWith(p));
}

function ownMeshesOf(node: Object3D | undefined): Mesh[] {
  if (!node) return [];
  const out: Mesh[] = [];
  if ((node as Mesh).isMesh) out.push(node as Mesh);
  for (const c of node.children) {
    const nm = nodeName(c);
    if (!nm.startsWith("part:") && !nm.startsWith("obj:") && !nm.startsWith("anchor:")) {
      c.traverse((x) => {
        if ((x as Mesh).isMesh) out.push(x as Mesh);
      });
    }
  }
  return out;
}

function allMeshesOf(node: Object3D | undefined): Mesh[] {
  if (!node) return [];
  const out: Mesh[] = [];
  node.traverse((x) => {
    if ((x as Mesh).isMesh) out.push(x as Mesh);
  });
  return out;
}

interface ShellEntry {
  mesh: Mesh;
  orig: Material | Material[];
  ghostScale: number; // multiplier on base ghost opacity (e.g. stage slightly firmer)
  cloned: Material | Material[] | null;
}

interface RibbonEntry {
  track: Track;
  color: number;
  core: Mesh;
  coreMat: MeshBasicMaterial;
  halo: Mesh;
  haloMat: MeshBasicMaterial;
  marker: Mesh;
  markerMat: MeshBasicMaterial;
  hitProxy: Mesh;
  markerPosLocal: Vector3;
}

export interface OverviewStageHooks {
  /** Called when Overview needs unbatched original meshes (ghost/cutaway) or can restore baked/batched draws (solid/exit). */
  setUnbatched?(unbatched: boolean): void;
  /** Called to ensure WebGLRenderer.localClippingEnabled is on during cutaway. */
  setLocalClipping?(enabled: boolean): void;
}

export class OverviewStage {
  readonly root = new Group();
  private readonly worldTracks = new Group();
  private readonly capTracks = new Group();
  private readonly mill: Mill;
  private readonly tracks: readonly Track[];
  private readonly hooks: OverviewStageHooks;

  private built = false;
  private active = false;
  private shellMode: OverviewShellMode = "ghost";
  private selectedId: string | null = null;
  private shellEntries: ShellEntry[] = [];
  private ribbons = new Map<string, RibbonEntry>();
  private hitMeshes: Mesh[] = [];
  private readonly cutPlane = new Plane(new Vector3(0.82, 0, 0.57).normalize(), -0.2);
  private readonly ray = new Raycaster();
  private readonly tmpNdc = new Vector2();
  private readonly tmpVec = new Vector3();

  constructor(scene: Scene, mill: Mill, tracks: readonly Track[], hooks: OverviewStageHooks = {}) {
    this.mill = mill;
    this.tracks = tracks;
    this.hooks = hooks;
    this.root.name = "__overview_stage";
    this.root.visible = false;
    this.capTracks.matrixAutoUpdate = false;
    this.root.add(this.worldTracks, this.capTracks);
    scene.add(this.root);
  }

  get isActive(): boolean {
    return this.active;
  }

  get shell(): OverviewShellMode {
    return this.shellMode;
  }

  get selected(): string | null {
    return this.selectedId;
  }

  /** Activate Overview visuals (lazy-builds ribbons & shell list on first call). */
  enter(shell: OverviewShellMode = this.shellMode): void {
    if (!this.built) this.build();
    this.active = true;
    this.root.visible = true;
    this.setShell(shell);
    this.updateRibbonStyles();
  }

  /** Deactivate Overview cleanly, restoring all original materials, batches, and lightmaps. */
  exit(): void {
    if (!this.active) return;
    this.active = false;
    this.selectedId = null;
    this.root.visible = false;
    this.restoreShellMaterials();
    this.hooks.setLocalClipping?.(false);
    this.hooks.setUnbatched?.(false);
  }

  /** Switch shell presentation ("ghost" | "cutaway" | "solid"). */
  setShell(mode: OverviewShellMode): void {
    this.shellMode = mode;
    if (!this.active) return;
    if (!this.built) this.build();

    if (mode === "solid") {
      this.restoreShellMaterials();
      this.hooks.setLocalClipping?.(false);
      this.hooks.setUnbatched?.(false);
      return;
    }

    this.hooks.setUnbatched?.(true);
    if (mode === "ghost") {
      this.hooks.setLocalClipping?.(false);
      const tint = new Color(0xdbe6f2);
      for (const e of this.shellEntries) {
        const mats = this.ensureCloned(e);
        const origs = Array.isArray(e.orig) ? e.orig : [e.orig];
        mats.forEach((mat, i) => {
          const o = origs[i] ?? origs[0];
          copyBaseMaterialState(mat, o);
          mat.transparent = true;
          mat.opacity = Math.min(0.45, 0.18 * e.ghostScale);
          mat.depthWrite = false;
          mat.clippingPlanes = [];
          const mc = (mat as { color?: Color }).color;
          if (mc) mc.lerp(tint, 0.32);
          mat.needsUpdate = true;
        });
      }
      return;
    }

    // "cutaway": solid opaque architectural slice via live vertical Three.js clipping plane
    this.hooks.setLocalClipping?.(true);
    for (const e of this.shellEntries) {
      const mats = this.ensureCloned(e);
      const origs = Array.isArray(e.orig) ? e.orig : [e.orig];
      mats.forEach((mat, i) => {
        const o = origs[i] ?? origs[0];
        copyBaseMaterialState(mat, o);
        mat.clippingPlanes = [this.cutPlane];
        mat.side = DoubleSide;
        mat.needsUpdate = true;
      });
    }
  }

  /** Highlight a selected track ribbon in 3D (null clears highlight). */
  select(trackId: string | null): void {
    this.selectedId = trackId && this.ribbons.has(trackId) ? trackId : null;
    if (this.built) this.updateRibbonStyles();
  }

  /** Sync cap-framed 3D track ribbons with the cap's current rotation matrix each frame. */
  syncCap(capMatrix: Matrix4): void {
    if (!this.active) return;
    this.capTracks.matrix.copy(capMatrix);
    this.capTracks.matrixWorldNeedsUpdate = true;
  }

  /** Raycast forgiving invisible hit tubes (r = 0.50 m) at screen CSS coordinates (x, y). */
  pickTrack(camera: PerspectiveCamera, canvas: HTMLCanvasElement, clientX: number, clientY: number): string | null {
    if (!this.active || !this.hitMeshes.length) return null;
    const r = canvas.getBoundingClientRect();
    if (r.width <= 0 || r.height <= 0) return null;
    this.root.updateMatrixWorld(true);
    this.tmpNdc.set(((clientX - r.left) / r.width) * 2 - 1, -((clientY - r.top) / r.height) * 2 + 1);
    this.ray.setFromCamera(this.tmpNdc, camera);
    const hits = this.ray.intersectObjects(this.hitMeshes, false);
    const id = hits[0]?.object?.userData?.overviewTrackId;
    return typeof id === "string" ? id : null;
  }

  /** Project a visible on-screen point of a track's 3D ribbon into canvas CSS pixels (or null if off-screen). */
  screenOfTrack(trackId: string, camera: PerspectiveCamera, canvas: HTMLCanvasElement): { x: number; y: number } | null {
    const entry = this.ribbons.get(trackId);
    if (!entry) return null;
    this.root.updateMatrixWorld(true);
    const r = canvas.getBoundingClientRect();
    const project = (worldPos: Vector3) => {
      this.tmpVec.copy(worldPos).project(camera);
      if (this.tmpVec.z > 1 || this.tmpVec.z < -1) return null;
      const x = r.left + ((this.tmpVec.x + 1) / 2) * r.width;
      const y = r.top + ((1 - this.tmpVec.y) / 2) * r.height;
      if (x < r.left + 12 || x > r.right - 12 || y < r.top + 64 || y > r.bottom - 90) return null;
      return { x, y };
    };
    const mWorld = entry.marker.getWorldPosition(new Vector3());
    const hitMarker = project(mWorld);
    if (hitMarker) return hitMarker;
    // Fallback: sample along the track's core vertices for the point closest to screen center
    const pos = entry.core.geometry.attributes.position;
    let best: { x: number; y: number; d: number } | null = null;
    const cx = r.left + r.width / 2, cy = r.top + r.height / 2;
    const v = new Vector3();
    for (let i = 0; i < pos.count; i += 8) {
      v.fromBufferAttribute(pos, i).applyMatrix4(entry.core.matrixWorld);
      const p = project(v);
      if (!p) continue;
      const d = Math.hypot(p.x - cx, p.y - cy);
      if (!best || d < best.d) best = { ...p, d };
    }
    return best ? { x: best.x, y: best.y } : null;
  }

  dispose(): void {
    this.exit();
    for (const e of this.shellEntries) {
      if (e.cloned) {
        if (Array.isArray(e.cloned)) e.cloned.forEach((m) => m.dispose());
        else e.cloned.dispose();
        e.cloned = null;
      }
    }
    for (const r of this.ribbons.values()) {
      r.core.geometry.dispose();
      r.coreMat.dispose();
      r.halo.geometry.dispose();
      r.haloMat.dispose();
      r.marker.geometry.dispose();
      r.markerMat.dispose();
      r.hitProxy.geometry.dispose();
      (r.hitProxy.material as Material).dispose();
    }
    this.ribbons.clear();
    this.hitMeshes = [];
    this.worldTracks.clear();
    this.capTracks.clear();
    this.built = false;
  }

  // ── Internal build ──────────────────────────────────────────────────────────────────────────────

  private build(): void {
    this.built = true;
    this.collectShellMeshes();
    this.buildTrackRibbons();
  }

  private collectShellMeshes(): void {
    this.shellEntries = [];
    const seen = new Set<Mesh>();
    const add = (meshes: Mesh[], ghostScale = 1.0) => {
      for (const m of meshes) {
        if (seen.has(m) || m.userData?.batch || !m.material) continue;
        seen.add(m);
        this.shellEntries.push({ mesh: m, orig: m.material, ghostScale, cloned: null });
      }
    };

    // 1. Cap: own mesh ONLY (keeps windshaft, brake-wheel, and sails 100% opaque!)
    add(ownMeshesOf(this.mill.parts.get("cap")), 1.2);

    // 2. Weeg: own mesh + stage-level children (never ground-yard obj:ext-* props!)
    const weeg = this.mill.parts.get("weeg");
    if (weeg) {
      add(ownMeshesOf(weeg), 1.0);
      for (const c of weeg.children) {
        const nm = nodeName(c);
        if (nm.startsWith("obj:") && !startsWithAny(nm, WEEG_YARD_PREFIXES)) {
          add(allMeshesOf(c), 0.9);
        }
      }
    }

    // 3. Shed: own mesh + walls/doors/windows (never interior ground-floor cabinets/benches!)
    const shed = this.mill.parts.get("shed");
    if (shed) {
      add(ownMeshesOf(shed), 0.85);
      for (const c of shed.children) {
        const nm = nodeName(c);
        if (nm.startsWith("obj:") && !startsWithAny(nm, SHED_INTERIOR_KEEP)) {
          add(allMeshesOf(c), 0.8);
        }
      }
    }

    // 4. Core architectural shell parts + dynamic upper floors (floor-1..floor-N; adapts to R11 height re-stack!)
    add(allMeshesOf(this.mill.parts.get("base")), 1.0);
    add(allMeshesOf(this.mill.parts.get("thatch")), 1.15);
    add(allMeshesOf(this.mill.parts.get("red-room")), 1.1);
    add(allMeshesOf(this.mill.parts.get("stage")), 2.0);
    for (const [id, node] of this.mill.parts) {
      if (/^floor-[1-9]\d*$/.test(id)) add(allMeshesOf(node), 1.35);
    }
  }

  private buildTrackRibbons(): void {
    this.ribbons.clear();
    this.hitMeshes = [];
    this.worldTracks.clear();
    this.capTracks.clear();

    for (const track of this.tracks) {
      const pts = ribbonPointsFor(track);
      if (pts.length < 2) continue;
      const closed = track.kind === "loop";
      const curve = new CatmullRomCurve3(pts, closed, "centripetal");
      const segs = Math.max(32, pts.length * 4);
      const color = overviewTrackColor(track);

      const coreR = track.id === "cap-air-orbit" ? 0.14 : 0.11;
      const coreMat = new MeshBasicMaterial({
        color,
        transparent: true,
        opacity: 0.92,
        toneMapped: false,
      });
      const core = new Mesh(new TubeGeometry(curve, segs, coreR, 10, closed), coreMat);
      core.renderOrder = 8;

      const haloMat = new MeshBasicMaterial({
        color,
        transparent: true,
        opacity: 0.22,
        toneMapped: false,
        depthWrite: false,
      });
      const halo = new Mesh(new TubeGeometry(curve, segs, coreR * 1.9, 10, closed), haloMat);
      halo.renderOrder = 7;

      const markerU = closed ? ((track.start % 1) + 1) % 1 : Math.min(0.95, Math.max(0.05, track.start));
      const markerPosLocal = curve.getPointAt(markerU);
      const markerMat = new MeshBasicMaterial({
        color,
        transparent: true,
        opacity: 1.0,
        toneMapped: false,
      });
      const marker = new Mesh(new SphereGeometry(0.28, 14, 10), markerMat);
      marker.position.copy(markerPosLocal);
      marker.renderOrder = 10;

      // Invisible raycast-only hit proxy (colorWrite: false draws zero pixels while keeping Raycaster hits active!)
      const hitMat = new MeshBasicMaterial({
        transparent: true,
        opacity: 0,
        depthWrite: false,
        colorWrite: false,
      });
      const hitProxy = new Mesh(new TubeGeometry(curve, Math.max(24, pts.length * 2), 0.5, 6, closed), hitMat);
      hitProxy.userData.overviewTrackId = track.id;

      const parent = track.frame === "cap" ? this.capTracks : this.worldTracks;
      parent.add(core, halo, marker, hitProxy);
      this.hitMeshes.push(hitProxy);
      this.ribbons.set(track.id, {
        track,
        color,
        core,
        coreMat,
        halo,
        haloMat,
        marker,
        markerMat,
        hitProxy,
        markerPosLocal,
      });
    }
  }

  private updateRibbonStyles(): void {
    const hasSel = this.selectedId !== null;
    for (const [id, r] of this.ribbons) {
      const sel = id === this.selectedId;
      const dim = hasSel && !sel;
      r.coreMat.color.setHex(sel ? 0xffffff : r.color);
      r.coreMat.opacity = dim ? 0.30 : sel ? 1.0 : 0.92;
      r.core.renderOrder = sel ? 15 : 8;

      r.haloMat.opacity = sel ? 0.50 : dim ? 0.08 : 0.22;
      r.halo.scale.setScalar(1);
      r.halo.renderOrder = sel ? 14 : 7;

      r.markerMat.color.setHex(sel ? 0xffffff : r.color);
      r.markerMat.opacity = dim ? 0.35 : 1.0;
      r.marker.scale.setScalar(sel ? 1.45 : 1.0);
      r.marker.renderOrder = sel ? 16 : 10;
    }
  }

  private ensureCloned(e: ShellEntry): Material[] {
    if (!e.cloned) {
      e.cloned = Array.isArray(e.orig) ? e.orig.map((m) => m.clone()) : e.orig.clone();
    }
    e.mesh.material = e.cloned;
    return Array.isArray(e.cloned) ? e.cloned : [e.cloned];
  }

  private restoreShellMaterials(): void {
    for (const e of this.shellEntries) {
      e.mesh.material = e.orig;
    }
  }
}

function copyBaseMaterialState(dst: Material, src: Material): void {
  dst.transparent = src.transparent;
  dst.opacity = src.opacity;
  dst.depthWrite = src.depthWrite;
  dst.side = src.side;
  dst.clippingPlanes = [];
  const dc = (dst as { color?: Color }).color;
  const sc = (src as { color?: Color }).color;
  if (dc && sc) dc.copy(sc);
}

/**
 * What the overview's hero framing keeps in frame (overview-camera.ts fitOverview): every track's ribbon as the overview
 * draws it, the sail tips wherever the sails and the cap have turned (the hub circles the tower's axis as the cap winds,
 * and the tips sweep a circle of the sails' radius about it), and the base building's box.
 */
export function overviewFitPoints(mill: Mill, tracks: readonly Pick<Track, "id" | "points">[]): Vector3[] {
  const pts: Vector3[] = [];
  for (const t of tracks) pts.push(...ribbonPointsFor(t));
  const sails = mill.parts.get("sails");
  if (sails) {
    const axis = mill.anchors.get("cap-centre")?.getWorldPosition(new Vector3()) ?? new Vector3();
    const hub = sails.getWorldPosition(new Vector3());
    const off = Math.hypot(hub.x - axis.x, hub.z - axis.z), at = Math.atan2(hub.x - axis.x, hub.z - axis.z);
    for (let k = 0; k < 16; k++) {
      const yaw = at + (k / 16) * Math.PI * 2, nx = Math.sin(yaw), nz = Math.cos(yaw);
      const hx = axis.x + off * nx, hz = axis.z + off * nz;
      for (let j = 0; j < 24; j++) {
        const th = (j / 24) * Math.PI * 2, c = Math.cos(th) * sailTipM;
        pts.push(new Vector3(hx - nz * c, hub.y + Math.sin(th) * sailTipM, hz + nx * c));
      }
    }
  }
  const base = mill.parts.get("base");
  if (base) {
    const b = new Box3().setFromObject(base);
    if (!b.isEmpty()) for (let i = 0; i < 8; i++) pts.push(new Vector3(i & 1 ? b.max.x : b.min.x, i & 2 ? b.max.y : b.min.y, i & 4 ? b.max.z : b.min.z));
  }
  return pts;
}

/**
 * Convert a track's points into Overview-scale 3D spline vertices. Very distant exterior tracks (like "water" at 75 m
 * or "dyke" at 48 m) are projected inward onto a clean 14.5 m perimeter arc along their true bearings so they remain
 * legible and tappable inside the dollhouse orbit framing.
 */
export function ribbonPointsFor(track: Pick<Track, "id" | "points">): Vector3[] {
  if (track.points.length < 2) return [];
  const raw = track.points.map((p) => new Vector3(p[0], p[1], p[2]));
  const avgR = raw.reduce((s, p) => s + Math.hypot(p.x, p.z), 0) / raw.length;
  if (avgR <= 24) return raw;
  const targetR = 14.5;
  return raw.map((p) => {
    const r = Math.hypot(p.x, p.z);
    const k = r > 1e-3 ? targetR / r : 1;
    return new Vector3(p.x * k, Math.max(2.0, p.y), p.z * k);
  });
}

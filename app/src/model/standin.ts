// A stand-in De Kat generated in code, for building the app before the model build's first export lands. Same node names,
// pivots, axes and extras as docs/contract.md asks of the GLB, so swapping models changes no other code.
//
// EVERY dimension here is a placeholder (see layout.ts); only the tooth counts, stage height, span, bed and spindle
// lengths come from the records. All geometry is authored in world coordinates at rest and baked into each node's
// local frame, so a node's local +Y is exactly its spin axis.

import {
  BoxGeometry, BufferGeometry, CircleGeometry, CylinderGeometry, ExtrudeGeometry, Group, InstancedMesh, Material, Matrix4,
  Mesh, Object3D, Path, PlaneGeometry, Quaternion, Shape, Vector3,
} from "three";
import { M } from "../render/materials.ts";
import { L, chiselLayout as CH, derived as D, teeth } from "./layout.ts";

const UP = new Vector3(0, 1, 0);
const X = new Vector3(1, 0, 0);
const Z = new Vector3(0, 0, 1);
const TAU = Math.PI * 2;
const DEG = Math.PI / 180;
const v = (x: number, y: number, z: number) => new Vector3(x, y, z);

/** Compass-style direction for an angle measured counter-clockwise from +X seen from above (rotation about +Y). */
const dirCCW = (phi: number) => v(Math.cos(phi), 0, -Math.sin(phi));

class Builder {
  readonly root = new Group();

  constructor() {
    this.root.name = "mill-standin";
  }

  /** A named node at a world position whose local +Y points along `axis` (world), attached to `parent`. */
  node(name: string, parent: Object3D, pos: Vector3, axis: Vector3 = UP, extras: Record<string, unknown> = {}): Object3D {
    const o = new Object3D();
    o.name = name;
    o.userData = { name, ...extras };
    o.position.copy(pos);
    o.quaternion.setFromUnitVectors(UP, axis.clone().normalize());
    parent.updateWorldMatrix(true, false);
    parent.attach(o);
    o.updateWorldMatrix(true, false);
    return o;
  }

  /** Adds geometry given in world coordinates (at rest) to a node. */
  mesh(node: Object3D, geom: BufferGeometry, mat: Material, name = ""): Mesh {
    node.updateWorldMatrix(true, false);
    geom.applyMatrix4(node.matrixWorld.clone().invert());
    const m = new Mesh(geom, mat);
    m.name = name;
    node.add(m);
    return m;
  }

  /** Instanced copies of `geom` at world matrices (cogs, staves, sail bars). */
  instances(node: Object3D, geom: BufferGeometry, mat: Material, worlds: Matrix4[], name = ""): InstancedMesh {
    node.updateWorldMatrix(true, false);
    const inv = node.matrixWorld.clone().invert();
    const im = new InstancedMesh(geom, mat, worlds.length);
    worlds.forEach((w, i) => im.setMatrixAt(i, inv.clone().multiply(w)));
    im.instanceMatrix.needsUpdate = true;
    im.computeBoundingSphere();
    im.name = name;
    node.add(im);
    return im;
  }
}

// ── World-space primitives ─────────────────────────────────────────────────────────────────────────

/** A cylinder from a to b. */
function cyl(a: Vector3, b: Vector3, r: number, segs = 16, rB = r): BufferGeometry {
  const d = b.clone().sub(a);
  const g = new CylinderGeometry(r, rB, d.length(), segs);
  g.applyMatrix4(new Matrix4().compose(a.clone().add(b).multiplyScalar(0.5), new Quaternion().setFromUnitVectors(UP, d.normalize()), new Vector3(1, 1, 1)));
  return g;
}

/** A box with its local x/y/z along the given world axes (unit, orthogonal), centred at c. */
function box(c: Vector3, size: [number, number, number], ax = X, ay = UP, az = Z): BufferGeometry {
  const g = new BoxGeometry(...size);
  g.applyMatrix4(new Matrix4().makeBasis(ax, ay, az).setPosition(c));
  return g;
}

function boxMatrix(c: Vector3, size: [number, number, number], ax: Vector3, ay: Vector3, az: Vector3): Matrix4 {
  return new Matrix4().makeBasis(ax.clone().multiplyScalar(size[0]), ay.clone().multiplyScalar(size[1]), az.clone().multiplyScalar(size[2])).setPosition(c);
}

/** A flat ring (annulus) of thickness t centred at c, perpendicular to `axis`. */
function annulus(c: Vector3, axis: Vector3, rIn: number, rOut: number, t: number, segs = 48): BufferGeometry {
  const s = new Shape().absarc(0, 0, rOut, 0, TAU, false);
  if (rIn > 0) s.holes.push(new Path().absarc(0, 0, rIn, 0, TAU, true));
  const g = new ExtrudeGeometry(s, { depth: t, bevelEnabled: false, curveSegments: segs });
  g.translate(0, 0, -t / 2);
  // Shape lies in XY with depth along Z: turn Z onto the axis.
  g.applyMatrix4(new Matrix4().compose(c, new Quaternion().setFromUnitVectors(Z, axis.clone().normalize()), new Vector3(1, 1, 1)));
  return g;
}

/** An octagonal slab between y0 and y1 with circular holes (world x, z, r). */
function floorSlab(R: number, y0: number, y1: number, holes: [number, number, number][], rects: [number, number, number, number][] = []): BufferGeometry {
  const s = new Shape();
  for (let i = 0; i <= 8; i++) {
    const a = (i / 8) * TAU + TAU / 16;
    const x = R * Math.cos(a), y = R * Math.sin(a);
    if (i === 0) s.moveTo(x, y);
    else s.lineTo(x, y);
  }
  // Shape y = −world z (after turning the slab flat).
  for (const [x, z, r] of holes) s.holes.push(new Path().absarc(x, -z, r, 0, TAU, true));
  for (const [x0, z0, x1, z1] of rects) {
    const p = new Path();
    p.moveTo(x0, -z0); p.lineTo(x0, -z1); p.lineTo(x1, -z1); p.lineTo(x1, -z0); p.lineTo(x0, -z0);
    s.holes.push(p);
  }
  const g = new ExtrudeGeometry(s, { depth: y1 - y0, bevelEnabled: false, curveSegments: 24 });
  g.rotateX(-Math.PI / 2); // (x, y, z) → (x, z, −y)
  g.translate(0, y0, 0);
  return g;
}

/** A tapered octagon shell from y0 (radius r0) to y1 (radius r1), seen from both sides. */
function octShell(y0: number, y1: number, r0: number, r1: number): BufferGeometry {
  const g = new CylinderGeometry(r1, r0, y1 - y0, 8, 1, true, TAU / 16);
  g.translate(0, (y0 + y1) / 2, 0);
  return g;
}

/** Cog boxes round a wheel. `place(phi)` returns the world position and the cog's x/y/z axes for the cog at angle phi. */
function cogMatrices(count: number, phase: number, size: [number, number, number], place: (phi: number) => [Vector3, Vector3, Vector3, Vector3]): Matrix4[] {
  const out: Matrix4[] = [];
  for (let k = 0; k < count; k++) {
    const phi = phase + (k * TAU) / count;
    const [c, ax, ay, az] = place(phi);
    out.push(boxMatrix(c, size, ax, ay, az));
  }
  return out;
}

const unitBox = new BoxGeometry(1, 1, 1);

// ── The mill ───────────────────────────────────────────────────────────────────────────────────────

export function buildStandin(): Group {
  const b = new Builder();
  const root = b.root;
  const world = b.node("part:site", root, v(0, 0, 0));
  buildSite(b, world);
  buildBuilding(b, world);
  const upright = buildUpright(b, root);
  buildCap(b, root);
  buildStoneTrain(b, root, upright);
  buildKapperij(b, root);
  buildAnchors(b, root);
  root.updateMatrixWorld(true);
  return root;
}

function buildSite(b: Builder, site: Object3D): void {
  // Ground with the Zaan side to the west (contract, 30 Nov): a 10 m strip of water from x −14 to −24 for the stand-in.
  const ground = new PlaneGeometry(400, 400);
  ground.rotateX(-Math.PI / 2);
  b.mesh(b.node("part:ground", site, v(0, 0, 0)), ground, M.ground);
  const water = new PlaneGeometry(10, 400);
  water.rotateX(-Math.PI / 2);
  water.translate(-19, 0.02, 0);
  b.mesh(b.node("part:water", site, v(-19, 0, 0)), water, M.water);
  // The shed under the stage (south-west) and the drying shed (south), boxes with pitched roofs.
  const shed = b.node("part:shed", site, v(-7, 0, 7));
  b.mesh(shed, box(v(-7.5, 1.8, 7.5), [6, 3.6, 7]), M.boards);
  b.mesh(shed, roofPrism(v(-7.5, 3.6, 7.5), 6.4, 7.4, 1.6), M.roof);
  const dry = b.node("part:drying-shed", site, v(-3, 0, 19));
  b.mesh(dry, box(v(-3, 2.2, 19), [12, 4.4, 5]), M.boards);
  b.mesh(dry, roofPrism(v(-3, 4.4, 19), 12.4, 5.4, 1.8, true), M.roof);
}

/** A gable roof: ridge along z (or x if `alongX`). */
function roofPrism(base: Vector3, w: number, d: number, h: number, alongX = false): BufferGeometry {
  const s = new Shape();
  s.moveTo(-w / 2, 0); s.lineTo(w / 2, 0); s.lineTo(0, h); s.lineTo(-w / 2, 0);
  const g = new ExtrudeGeometry(s, { depth: d, bevelEnabled: false });
  g.translate(0, 0, -d / 2);
  if (alongX) g.rotateY(Math.PI / 2);
  g.translate(base.x, base.y, base.z);
  return g;
}

function buildBuilding(b: Builder, site: Object3D): void {
  // Base (onderbouw) to the stage, then the thatched octagon to the curb.
  const base = b.node("part:base", site, v(0, 0, 0));
  b.mesh(base, octShell(0, L.stageY, L.octBaseR, L.octBaseR - 0.3), M.boards);
  const body = b.node("part:body", site, v(0, L.stageY, 0));
  b.mesh(body, octShell(L.stageY, L.curbY, L.octBaseR - 0.5, L.octTopR), M.thatch);
  // Floors. floor-0 ground; floor-1 the drive floor; floor-2 at the stage; floor-3 above.
  const Dz = D.stoneCentreDist;
  b.mesh(b.node("part:floor-0", site, v(0, 0, 0)), floorSlab(L.octBaseR - 0.32, -0.02, 0.0, [[0, -Dz, L.bedR + 0.16], [0, Dz, L.bedR + 0.16]]), M.floor);
  b.mesh(b.node("part:floor-1", site, v(0, L.driveFloorY, 0)),
    floorSlab(L.octBaseR - 0.32, L.driveFloorY - 0.18, L.driveFloorY, [[0, -Dz, 0.3], [0, Dz, 0.3], [3.4, -2.2, 0.7]],
      [[L.tubX - 0.62, CH.offsetZ - 0.2, L.tubX + 0.62, CH.offsetZ + 0.16]]), M.floor);
  b.mesh(b.node("part:floor-2", site, v(0, L.stageY, 0)), floorSlab(L.octBaseR - 0.52, L.stageY - 0.18, L.stageY, [[0, 0, 1.75], [0, -Dz, 0.3], [0, Dz, 0.3]]), M.floor);
  b.mesh(b.node("part:floor-3", site, v(0, L.upperFloorY, 0)), floorSlab(4.6, L.upperFloorY - 0.16, L.upperFloorY, [[0, 0, 1.75]]), M.floor);
  // The stage: an octagonal deck ring outside the body, posts to the ground, a railing.
  const stage = b.node("part:stage", site, v(0, L.stageY, 0));
  const deck = new Shape();
  const ring = (r: number, p: Shape | Path) => { for (let i = 0; i <= 8; i++) { const a = (i / 8) * TAU + TAU / 16; const x = r * Math.cos(a), y = r * Math.sin(a); if (i === 0) p.moveTo(x, y); else p.lineTo(x, y); } };
  ring(L.stageR, deck);
  const hole = new Path();
  ring(L.octBaseR - 0.5, hole);
  deck.holes.push(hole);
  const dg = new ExtrudeGeometry(deck, { depth: 0.16, bevelEnabled: false });
  dg.rotateX(-Math.PI / 2);
  dg.translate(0, L.stageY - 0.16, 0);
  b.mesh(stage, dg, M.timber);
  const posts: BufferGeometry[] = [];
  for (let i = 0; i < 8; i++) {
    const a = (i / 8) * TAU + TAU / 16;
    const p = v(Math.cos(a) * (L.stageR - 0.3), 0, -Math.sin(a) * (L.stageR - 0.3));
    posts.push(cyl(p, p.clone().setY(L.stageY - 0.16), 0.12, 6));
    // Railing: top rail and mid rail along each side.
    const a2 = ((i + 1) / 8) * TAU + TAU / 16;
    const q0 = v(Math.cos(a) * (L.stageR - 0.08), 0, -Math.sin(a) * (L.stageR - 0.08));
    const q1 = v(Math.cos(a2) * (L.stageR - 0.08), 0, -Math.sin(a2) * (L.stageR - 0.08));
    for (const h of [0.55, 1.05]) posts.push(cyl(q0.clone().setY(L.stageY + h), q1.clone().setY(L.stageY + h), 0.035, 5));
    posts.push(cyl(q0.clone().setY(L.stageY), q0.clone().setY(L.stageY + 1.05), 0.04, 5));
  }
  for (const g of posts) b.mesh(stage, g, M.rail);
  // The Red Room: a wall across the ground floor south of the open pair, with a window and a door (stand-in layout).
  const rr = b.node("part:red-room", site, v(0, 0, L.redRoomWallZ));
  const z = L.redRoomWallZ, H = L.driveFloorY - 0.18, xw = L.octBaseR - 0.45;
  const seg = (x0: number, x1: number, y0: number, y1: number) => b.mesh(rr, box(v((x0 + x1) / 2, (y0 + y1) / 2, z), [x1 - x0, y1 - y0, 0.12]), M.boards);
  seg(-xw, -3.2, 0, H); // west of the door
  seg(-3.2, -2.2, 2.2, H); // over the door
  seg(-2.2, -1.2, 0, H);
  seg(-1.2, 1.6, 0, 0.9); // under the window
  seg(-1.2, 1.6, 2.1, H); // over the window
  seg(1.6, xw, 0, H);
  b.mesh(rr, box(v(0.2, 1.5, z), [2.8, 1.2, 0.02]), M.glass);
}

function buildUpright(b: Builder, root: Object3D): Object3D {
  const top = D.wallowerY + 0.35;
  const upright = b.node("part:upright-shaft", root, v(0, L.driveFloorY, 0), UP, extras("koningsspil", "upright shaft", "Carries the drive from the cap down to the stone wheels and the chopping tub"));
  b.mesh(upright, cyl(v(0, L.driveFloorY, 0), v(0, top, 0), 0.27, 8), M.timber);
  // Wallower (32 cogs) at the top.
  const wallower = b.node("part:wallower", upright, v(0, D.wallowerY, 0), UP, { ...extras("bovenbonkelaar", "wallower", "Driven by the brake wheel; turns the upright shaft"), teeth: teeth.wallower });
  b.mesh(wallower, cyl(v(0, D.wallowerY - 0.11, 0), v(0, D.wallowerY + 0.11, 0), D.rWallower - 0.1, 32), M.timberDark);
  b.instances(wallower, unitBox, M.cog, cogMatrices(teeth.wallower, 0, [0.2, 0.12, 0.075], (phi) => {
    const r = dirCCW(phi);
    return [r.clone().multiplyScalar(D.rWallower).setY(D.wallowerY), r, UP, r.clone().cross(UP).normalize()];
  }), "cogs");
  // Lantern (15 iron staves), a stave at the north mesh, a gap at the south.
  const ly = D.lanternY;
  const lantern = b.node("part:lantern", upright, v(0, ly, 0), UP, { ...extras("steenschijfloop", "stone lantern pinion", "Its iron staves drive both stone wheels"), teeth: teeth.lantern });
  for (const dy of [-0.21, 0.21]) b.mesh(lantern, cyl(v(0, ly + dy - 0.04, 0), v(0, ly + dy + 0.04, 0), D.rLantern + 0.09, 24), M.iron);
  b.instances(lantern, new CylinderGeometry(0.5, 0.5, 1, 8), M.iron, cogMatrices(teeth.lantern, -6 * DEG, [0.07, 0.42, 0.07], (phi) => {
    const r = dirCCW(phi);
    return [r.clone().multiplyScalar(D.rLantern).setY(ly), r, UP, r.clone().cross(UP).normalize()];
  }), "staves");
  // Lower wallower (21 cogs): a gap at its west point, where the cam wheel's top cog meshes.
  const lw = b.node("part:lower-wallower", upright, v(0, D.lowerY, 0), UP, { ...extras("onderbonkelaar", "lower wallower", "Drives the cam wheel of the chopping tub"), teeth: teeth.lowerWallower });
  b.mesh(lw, cyl(v(0, D.lowerY - 0.09, 0), v(0, D.lowerY + 0.09, 0), D.rLower - 0.09, 24), M.timberDark);
  b.instances(lw, unitBox, M.cog, cogMatrices(teeth.lowerWallower, 0, [0.18, 0.11, 0.065], (phi) => {
    const r = dirCCW(phi);
    return [r.clone().multiplyScalar(D.rLower).setY(D.lowerY), r, UP, r.clone().cross(UP).normalize()];
  }), "cogs");
  return upright;
}

function buildCap(b: Builder, root: Object3D): void {
  const cap = b.node("part:cap", root, v(0, L.curbY, 0), UP, extras("kap", "cap", "Turns the sails into the wind; carries the windshaft, brake wheel and brake"));
  // Roof: a half cylinder along x, both gables; a sill frame on the curb.
  const R = 3.0, x0 = -3.3, x1 = 3.4, yc = L.curbY + 0.8;
  const roof = new CylinderGeometry(R, R, x1 - x0, 20, 1, true, -Math.PI / 2, Math.PI);
  roof.applyMatrix4(new Matrix4().makeBasis(v(0, 0, 1), v(1, 0, 0), v(0, 1, 0)).setPosition((x0 + x1) / 2, yc, 0));
  b.mesh(cap, roof, M.thatch, "roof");
  for (const x of [x0, x1]) {
    const g = new CircleGeometry(R, 20, 0, Math.PI);
    g.applyMatrix4(new Matrix4().makeBasis(v(0, 0, 1), v(0, 1, 0), v(-1, 0, 0)).setPosition(x, yc, 0));
    b.mesh(cap, g, M.boards, "gable");
  }
  // Skirt boards from the curb up to the roof's springing, all round.
  for (const z of [-R, R]) b.mesh(cap, box(v((x0 + x1) / 2, (L.curbY + yc) / 2, z), [x1 - x0, yc - L.curbY, 0.05]), M.boards, "skirt");
  for (const x of [x0, x1]) b.mesh(cap, box(v(x, (L.curbY + yc) / 2, 0), [0.05, yc - L.curbY, 2 * R]), M.boards, "skirt");
  for (const z of [-2.6, 2.6]) b.mesh(cap, box(v((x0 + x1) / 2, L.curbY + 0.15, z), [x1 - x0, 0.3, 0.3]), M.timberDark, "sill");
  for (const x of [x0 + 0.3, x1 - 0.3]) b.mesh(cap, box(v(x, L.curbY + 0.15, 0), [0.3, 0.3, 5.5]), M.timberDark, "sill");

  // Windshaft, tilted up at the front (east), turning counter-clockwise seen from the front: positive about +axis.
  const a = v(Math.cos(D.tilt), Math.sin(D.tilt), 0);
  const C = v(...D.brakeCentre);
  const ws = b.node("part:windshaft", cap, C, a, extras("bovenas", "windshaft", "Carries the sails and the brake wheel"));
  const sPoll = (L.sailPlaneX - C.x) / Math.cos(D.tilt);
  b.mesh(ws, cyl(C.clone().addScaledVector(a, -3.4), C.clone().addScaledVector(a, sPoll + 0.5), 0.21, 12), M.iron);
  b.mesh(ws, box(C.clone().addScaledVector(a, sPoll), [0.9, 0.75, 0.75], a, v(-Math.sin(D.tilt), Math.cos(D.tilt), 0), Z), M.iron, "poll");

  // Brake wheel (65 face cogs reaching back, west, from its face; a gap at the bottom where the wallower's cog sits).
  const bw = b.node("part:brake-wheel", ws, C, a, { ...extras("bovenwiel", "brake wheel", "Carries the brake on its rim and drives the wallower with its face cogs"), teeth: teeth.brake });
  b.mesh(bw, annulus(C.clone().addScaledVector(a, 0.1), a, D.rBrake - 0.2, D.rBrake + 0.17, 0.2), M.timber);
  const down = v(Math.sin(D.tilt), -Math.cos(D.tilt), 0); // in the wheel plane, towards the mesh
  for (const ang of [0, Math.PI / 2]) {
    const arm = down.clone().applyAxisAngle(a, ang);
    b.mesh(bw, box(C.clone().addScaledVector(a, 0.1), [0.18, 2 * (D.rBrake - 0.15), 0.14], a, arm, a.clone().cross(arm)), M.timberDark, "arm");
  }
  b.instances(bw, unitBox, M.cog, cogMatrices(teeth.brake, Math.PI / teeth.brake, [0.22, 0.12, 0.075], (phi) => {
    const r = down.clone().applyAxisAngle(a, phi);
    const c = C.clone().addScaledVector(r, D.rBrake).addScaledVector(a, -0.11);
    return [c, a, r, a.clone().cross(r)];
  }), "cogs");
  // Brake blocks round the rim (static in the cap), and the brake lever above.
  const blocks = b.node("part:brake-blocks", cap, C, UP, extras("vangstukken", "brake blocks", "Three wooden blocks that clamp the brake wheel's rim"));
  for (const ang of [-100, 0, 100]) {
    const r = v(-Math.sin(D.tilt), Math.cos(D.tilt), 0).applyAxisAngle(a, ang * DEG);
    b.mesh(blocks, box(C.clone().addScaledVector(r, D.rBrake + 0.3).addScaledVector(a, 0.1), [0.3, 0.2, 0.9], a, r, a.clone().cross(r)), M.timberDark);
  }
  const lever = b.node("part:brake-lever", cap, v(-2.6, C.y + 1.0, -1.7), UP, extras("vangbalk", "brake lever", "Its weight holds the brake on; the rope lifts it"));
  b.mesh(lever, box(v(0.2, C.y + 1.0, -1.7), [5.8, 0.24, 0.24]), M.timberDark);

  // Sails: two stocks through the poll make four sails; lattice on the trailing side, boards on the leading side.
  const P = C.clone().addScaledVector(a, sPoll);
  const sails = b.node("part:sails", ws, P, a, extras("gevlucht", "sails", "Four cloth sails on lattices, 21.8 m tip to tip"));
  const u1 = v(-Math.sin(D.tilt), Math.cos(D.tilt), 0), u2 = Z.clone();
  for (let k = 0; k < 4; k++) {
    const alpha = (k * Math.PI) / 2 + Math.PI / 4;
    const r = u1.clone().multiplyScalar(Math.cos(alpha)).addScaledVector(u2, Math.sin(alpha)).normalize();
    const lead = a.clone().cross(r).normalize(); // direction the sail moves
    const sail = b.node(`part:sail-${k + 1}`, sails, P, a, extras("wiek", `sail ${k + 1}`, "One sail: stock, lattice, cloth and leading boards"));
    const along = (d: number) => P.clone().addScaledVector(r, d);
    b.mesh(sail, box(along(L.sailRadius / 2 - 0.3), [0.3, L.sailRadius + 0.6, 0.3], lead, r, a), M.iron, "stock");
    const bars: Matrix4[] = [];
    const r0 = 2.2, r1 = L.sailRadius - 0.1, w = 2.0, off = 0.65; // lattice width, its centre behind the stock
    for (let d = r0; d <= r1 + 1e-6; d += 0.42) bars.push(boxMatrix(along(d).addScaledVector(lead, -off).addScaledVector(a, -0.2), [w, 0.06, 0.08], lead, r, a));
    for (const s of [-off - w / 2 + 0.05, -off + w / 2 - 0.05]) bars.push(boxMatrix(along((r0 + r1) / 2).addScaledVector(lead, s).addScaledVector(a, -0.2), [0.08, r1 - r0, 0.1], lead, r, a));
    b.instances(sail, unitBox, M.timber, bars, "lattice");
    const cloth = new PlaneGeometry(w - 0.1, r1 - r0);
    cloth.applyMatrix4(new Matrix4().makeBasis(lead, r, a).setPosition(along((r0 + r1) / 2).addScaledVector(lead, -off).addScaledVector(a, -0.28)));
    b.mesh(sail, cloth, M.cloth, "cloth");
    const boards = new PlaneGeometry(0.42, r1 - r0);
    boards.applyMatrix4(new Matrix4().makeBasis(lead, r, a).setPosition(along((r0 + r1) / 2).addScaledVector(lead, 0.36).addScaledVector(a, -0.1)));
    b.mesh(sail, boards, M.boards, "boards");
  }

  // Tail: beam from the cap's rear down to the stage, two struts, the winding wheel at its foot.
  const foot = v(-(L.stageR - 0.4), L.stageY + 0.95, 0);
  const tail = b.node("part:tail", cap, foot, UP, extras("staartbalk", "tail", "Lever for winding the cap; the struts brace it"));
  const capRear = v(-3.1, L.curbY + 0.4, 0);
  b.mesh(tail, cyl(capRear, foot, 0.17, 8), M.timberDark, "beam");
  const strutFoot = foot.clone().lerp(capRear, 0.32);
  for (const z of [-2.5, 2.5]) b.mesh(tail, cyl(v(-2.4, L.curbY + 0.2, z), strutFoot, 0.11, 6), M.timberDark, "strut");
  const ax = capRear.clone().sub(foot).setY(0).normalize();
  const wwPos = foot.clone().addScaledVector(ax, -0.05).setY(L.stageY + 1.0);
  const ww = b.node("part:winding-wheel", cap, wwPos, ax, extras("kruirad", "winding wheel", "Winds the rope that pulls the tail round"));
  b.mesh(ww, annulus(wwPos, ax, 0.82, 0.92, 0.08, 32), M.timberDark);
  for (let k = 0; k < 4; k++) {
    const sp = Z.clone().applyAxisAngle(ax, (k * Math.PI) / 4);
    b.mesh(ww, box(wwPos, [1.75, 0.06, 0.06], sp, ax, sp.clone().cross(ax)), M.timberDark, "spoke");
  }
}

function buildStoneTrain(b: Builder, root: Object3D, _upright: Object3D): void {
  const Dz = D.stoneCentreDist;
  for (const side of ["n", "s"] as const) {
    const z = side === "n" ? -Dz : Dz;
    const DOWN = v(0, -1, 0); // spindle axes point down: the stone wheels turn clockwise seen from above
    const spindle = b.node(`part:spindle-${side}`, root, v(0, L.bedTopY, z), DOWN, extras("steenspil", `stone spindle (${side === "n" ? "north" : "south"})`, "Turns the runners round their bed; 7.5 m"));
    b.mesh(spindle, cyl(v(0, -0.2, z), v(0, L.spindleLen - 0.2, z), 0.11, 12), M.iron);
    // Stone wheel (80 cogs) meshing outside the lantern: N has a gap at its mesh point, S a cog.
    const sw = b.node(`part:stone-wheel-${side}`, spindle, v(0, D.lanternY, z), DOWN, { ...extras("steenwiel", `stone wheel (${side === "n" ? "north" : "south"} pair)`, "Driven by the lantern; turns the spindle"), teeth: teeth.stone });
    const C = v(0, D.lanternY, z);
    b.mesh(sw, annulus(C, UP, D.rStone - 0.38, D.rStone - 0.09, 0.16), M.timber);
    for (const ang of [0, Math.PI / 2]) {
      const arm = dirCCW(ang);
      b.mesh(sw, box(C, [2 * (D.rStone - 0.2), 0.14, 0.16], arm, UP, arm.clone().cross(UP)), M.timberDark, "arm");
    }
    const meshPhi = side === "n" ? -Math.PI / 2 : Math.PI / 2;
    const phase = side === "n" ? meshPhi + Math.PI / teeth.stone : meshPhi;
    b.instances(sw, unitBox, M.cog, cogMatrices(teeth.stone, phase, [0.18, 0.13, 0.065], (phi) => {
      const r = dirCCW(phi);
      return [C.clone().addScaledVector(r, D.rStone), r, UP, r.clone().cross(UP).normalize()];
    }), "cogs");
    // Runner frame: the axle beam through the spindle; two runners rolling at different radii, axles pointing outward.
    const hy = L.bedTopY + L.runnerR;
    const frame = b.node(`part:runner-frame-${side}`, spindle, v(0, hy, z), DOWN, extras("loopwerk", "runner frame", "Carries the runners round the bed"));
    b.mesh(frame, box(v(0, hy, z), [2.1, 0.2, 0.22]), M.timberDark);
    b.mesh(frame, cyl(v(0, hy - 0.4, z), v(0, hy + 0.5, z), 0.22, 8), M.timberDark, "hub");
    L.runnerTrack.forEach((tr, i) => {
      const out = i === 0 ? X.clone() : X.clone().negate();
      const c = v(out.x * tr, hy, z);
      const id = `part:runner-${side}-${i + 1}`;
      const runner = b.node(id, frame, c, out, { ...extras("kantsteen", `edge runner ${i + 1}`, "Rolls round the bed, crushing and shearing the charge"), track_radius_m: tr, runner_radius_m: L.runnerR, confidence: "estimated" });
      b.mesh(runner, cyl(c.clone().addScaledVector(out, -L.runnerW / 2), c.clone().addScaledVector(out, L.runnerW / 2), L.runnerR, 36), M.stone);
      // A visible mark so the rolling reads: a band across the face.
      b.mesh(runner, box(c.clone().addScaledVector(UP, L.runnerR * 0.55), [L.runnerW + 0.02, 0.12, 0.2], out, UP, out.clone().cross(UP)), M.stoneDark, "mark");
    });
    const sweeps = b.node(`part:sweeps-${side}`, frame, v(0, L.bedTopY + 0.08, z), DOWN, extras("strijkers", "sweeps", "Turn the charge back under the runners"));
    for (const s of [1, -1]) {
      const d = v(0.35 * s, 0, 0.55 * s).normalize();
      b.mesh(sweeps, box(v(0.25 * s, L.bedTopY + 0.08, z + 0.75 * s), [0.95, 0.14, 0.03], d, UP, d.clone().cross(UP)), M.timberDark);
    }
    // The bed (static) and its raised wooden curb.
    const bed = b.node(`part:bed-${side}`, root, v(0, L.bedTopY, z), UP, extras("legger", "bed stone", "The runners roll on it"));
    b.mesh(bed, cyl(v(0, L.bedTopY - L.bedH, z), v(0, L.bedTopY, z), L.bedR, 40), M.stoneDark);
    b.mesh(bed, annulus(v(0, L.bedTopY + 0.15, z), UP, L.bedR, L.bedR + 0.14, 0.3, 40), M.timber, "curb");
  }
}

function buildKapperij(b: Builder, root: Object3D): void {
  // Camshaft along +x (east), positive the real way: the cam wheel's top cogs are driven by the lower wallower.
  const C = v(D.camWheelX, D.camAxisY, 0);
  const cs = b.node("part:camshaft", root, C, X, extras("wentelas", "camshaft", "Its cams lift the chisels of the chopping tub"));
  const west = -(L.octBaseR - 0.6);
  b.mesh(cs, cyl(v(D.camWheelX + 0.05, D.camAxisY, 0), v(west, D.camAxisY, 0), 0.2, 8), M.timber);
  const cw = b.node("part:cam-wheel", cs, C, X, { ...extras("kamwiel", "cam wheel", "Driven by the lower wallower; turns the camshaft"), teeth: teeth.cam });
  b.mesh(cw, annulus(C.clone().add(v(-0.09, 0, 0)), X, D.rCam - 0.26, D.rCam - 0.08, 0.18), M.timber);
  b.mesh(cw, box(C.clone().add(v(-0.09, 0, 0)), [0.14, 2 * (D.rCam - 0.12), 0.12]), M.timberDark, "arm");
  b.mesh(cw, box(C.clone().add(v(-0.09, 0, 0)), [0.14, 0.12, 2 * (D.rCam - 0.12)]), M.timberDark, "arm");
  b.instances(cw, unitBox, M.cog, cogMatrices(teeth.cam, 0, [0.2, 0.11, 0.065], (phi) => {
    const r = UP.clone().applyAxisAngle(X, phi);
    return [C.clone().addScaledVector(r, D.rCam).add(v(0.1, 0, 0)), X, r, X.clone().cross(r)];
  }), "cogs");
  // Cams and chisels. Chisel i's lift starts at camshaft angle phase_i (+ k × period); its cam then points just below
  // the tappet on the chisel's south face.
  const tub = b.node("part:tub", root, v(L.tubX, 0, CH.offsetZ), UP, extras("kapbak", "chopping tub", "The chisels chop dyewood in it"));
  b.mesh(tub, cyl(v(L.tubX, 0, CH.offsetZ), v(L.tubX, 0.85, CH.offsetZ), 0.78, 24), M.timberDark);
  const period = TAU / CH.camsPerRev;
  const camRest: Matrix4[] = [];
  for (let i = 0; i < CH.count; i++) {
    const x = CH.firstX - i * CH.spacing;
    const phase = (i * period) / CH.count;
    for (let k = 0; k < CH.camsPerRev; k++) {
      const ang = CH.camStartDeg * DEG - phase - k * period;
      const d = v(0, 0, -1).applyAxisAngle(X, ang);
      camRest.push(boxMatrix(v(x, D.camAxisY, 0).addScaledVector(d, 0.24), [0.1, 0.16, 0.1], X, d, X.clone().cross(d)));
    }
    const restY = 0.35;
    const id = `part:chisel-${i + 1}`;
    const ch = b.node(id, root, v(x, restY, CH.offsetZ), UP, {
      ...extras("stampermes", `chisel ${i + 1}`, "Lifted by a cam and dropped, it chops the dyewood"),
      cams_per_rev: CH.camsPerRev, lift_m: CH.liftM, cam_phase_deg: (phase * 180) / Math.PI, lift_share: CH.liftShare, confidence: "estimated",
    });
    const stemTop = D.camAxisY + 0.75;
    b.mesh(ch, box(v(x, (restY + stemTop) / 2 + 0.15, CH.offsetZ), [0.16, stemTop - restY - 0.3, 0.16]), M.timber, "stem");
    b.mesh(ch, box(v(x, restY + 0.15, CH.offsetZ), [0.1, 0.3, 0.34]), M.iron, "blade");
    // The tappet's underside rests on the cam's tip (0.32 m out) at the start of a lift.
    const tipY = D.camAxisY + 0.32 * Math.sin(CH.camStartDeg * DEG);
    b.mesh(ch, box(v(x, tipY + 0.06, CH.offsetZ + 0.12), [0.12, 0.12, 0.12]), M.timberDark, "tappet");
  }
  b.instances(cs, unitBox, M.timberDark, camRest, "cams");
}

function buildAnchors(b: Builder, root: Object3D): void {
  const cap = root.getObjectByName("part:cap")!;
  const Dz = D.stoneCentreDist;
  const A = (name: string, parent: Object3D, p: Vector3) => b.node(`anchor:${name}`, parent, p);
  A("ground-floor", root, v(0, 0, 0));
  A("drive-floor", root, v(0, L.driveFloorY, 0));
  A("stage-floor", root, v(0, L.stageY, 0));
  const door = dirCCW(-110 * DEG).multiplyScalar(L.octBaseR - 0.55).setY(L.stageY);
  A("stage-door", root, door);
  A("cap-centre", cap, v(0, L.curbY + 1.4, 0));
  A("runners-n", root, v(0, L.bedTopY, -Dz));
  A("runners-s", root, v(0, L.bedTopY, Dz));
  A("kapperij", root, v(L.tubX, 0.85, CH.offsetZ));
  A("winding-wheel", cap, v(-(L.stageR - 0.45), L.stageY + 1.0, 0));
  A("mesh-brake-wallower", cap, v(D.meshX, D.wallowerY, 0));
  A("mesh-lantern-stone", root, v(0, D.lanternY, -D.rLantern));
  // Outside eye-height views: across the water to the west-south-west, and from the dyke to the east.
  A("view-water", root, v(-29, 1.7, 22));
  A("view-dyke", root, v(33, 1.7, -8));
}

function extras(nl: string, en: string, what: string): Record<string, unknown> {
  return { nl, en, what, confidence: "estimated", standin: true };
}

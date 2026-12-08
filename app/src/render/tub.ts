// The chopping tub's charge (WP-32): the dyewood the visitor puts in, as the simulation holds it (sim/grind/chop.ts:
// the tub's mass per size class), and the chips each chisel strike throws (visual.ts chipSpray: sizes, colours and
// launch velocities at the cutting edge). Anchored to part:tub, never to coordinates (the kapperij's place in the model
// was being corrected, 30 Nov): its interior is the part's own bounds. Pieces bigger than a chip lie on the tub's floor
// at their size (new ones drop in); the chips are a layer as deep as their bulk; a strike's chips fly from the chisel's
// edge under gravity and land. Three draws at most, only while there's something to show.

import { Box3, BoxGeometry, CircleGeometry, Color, InstancedMesh, Matrix4, Mesh, Quaternion, SRGBColorSpace, Vector3 } from "three";
import type { Object3D } from "three";
import { materialContent } from "../content/materials.ts";
import { tubDiametersM } from "../sim/grind/chop.ts";
import { classCount } from "../sim/grind/distribution.ts";
import { materials } from "../sim/grind/materials.ts";
import type { Frame } from "../bridge/protocol.ts";
import type { ChipBurst } from "../simview/worker-visuals.ts";
import { litLikeLibrary, swatchTexture } from "./library.ts";

const MAX_PIECES = 64, MAX_CHIPS = 96, G = 9.81;
/** Estimated: the tub's staves are this thick inside its bounds; the floor is found by casting down (constructor). */
const WALL_M = 0.06, FLOOR_M = 0.06;
/** Estimated bulk packing of loose chips. */
const CHIP_PACKING = 0.45;

type Tub = Frame["tub"];

export class TubCharge {
  private pieces: InstancedMesh;
  private chipLayer: Mesh;
  private spray: InstancedMesh;
  private centre = new Vector3();
  private innerR = 0.4;
  /** The interior's radius at the floor (the chips' layer and the pieces stay inside it). */
  private floorR = 0.4;
  /** The tub's interior floor (world y). */
  floorY = 0;
  private parts: ReadonlyMap<string, Object3D>;
  private shown = 0;
  private bornAt: number[] = [];
  private rest: Matrix4[] = [];
  private flying: { p: Vector3; v: Vector3; q: Quaternion; s: Vector3; c: Color; born: number; landed: boolean }[] = [];
  private layerY = 0;
  private chipColour;

  /** `hit(p, dir, far)`: distance to the first surface (the camera probe), for the tub's interior floor and wall. */
  constructor(parts: ReadonlyMap<string, Object3D>, parent: Object3D, hit?: (p: Vector3, dir: Vector3, far: number) => number) {
    this.parts = parts;
    const tub = parts.get("tub");
    if (tub) {
      const box = new Box3().setFromObject(tub);
      box.getCenter(this.centre);
      const size = box.getSize(new Vector3());
      this.innerR = Math.max(0.1, Math.min(size.x, size.z) / 2 - WALL_M);
      this.floorY = box.min.y + FLOOR_M;
      // The interior floor sits above the tub's stand: down from over the rim at four points (a hanging chisel can stop
      // one), the median.
      const fromY = box.max.y + 0.3, down = new Vector3(0, -1, 0);
      const ys = hit ? [0, 1, 2, 3].map((i) => fromY - hit(new Vector3(this.centre.x + Math.cos(i * 1.571 + 0.4) * this.innerR * 0.5, fromY, this.centre.z + Math.sin(i * 1.571 + 0.4) * this.innerR * 0.5), down, 4))
        .filter((y) => Number.isFinite(y) && y > box.min.y && y < box.max.y).sort((a, b) => a - b) : [];
      if (ys.length) this.floorY = ys[Math.floor(ys.length / 2)] + 0.002;
      // The staves lean: the radius at the floor is the nearest wall, out from the axis in eight directions, a little in.
      if (hit) {
        const at = new Vector3(this.centre.x, this.floorY + 0.03, this.centre.z);
        const walls = Array.from({ length: 8 }, (_, i) => hit(at, new Vector3(Math.cos(i * 0.785), 0, Math.sin(i * 0.785)), this.innerR + 0.2)).filter(Number.isFinite);
        if (walls.length) this.floorR = Math.min(this.innerR, Math.min(...walls) - 0.01);
      }
    }
    this.layerY = this.floorY;
    // Lit as the library's surfaces are (library.ts litLikeLibrary): the kapperij's baked light, not the outdoor sky too.
    const white = () => litLikeLibrary(swatchTexture([255, 255, 255]), { roughness: 0.9 });
    this.chipColour = swatchTexture([120, 70, 60]);
    this.pieces = new InstancedMesh(new BoxGeometry(1, 1, 1), white(), MAX_PIECES);
    this.spray = new InstancedMesh(new BoxGeometry(1, 1, 1), white(), MAX_CHIPS);
    this.chipLayer = new Mesh(new CircleGeometry(1, 32).rotateX(-Math.PI / 2), litLikeLibrary(this.chipColour, { roughness: 0.9 }));
    this.floorR = Math.min(this.floorR, this.innerR);
    this.chipLayer.scale.setScalar(this.floorR);
    for (const [m, name] of [[this.pieces, "tub-pieces"], [this.spray, "tub-chips-flying"], [this.chipLayer, "tub-chips"]] as const) {
      m.name = name; m.visible = false; m.frustumCulled = false; m.raycast = () => {}; m.userData.noReflect = true;
      parent.add(m);
    }
    this.pieces.count = 0; this.spray.count = 0;
  }

  /** The tub's state from the frame, and any strike's chips due now. */
  update(tub: Tub | undefined, bursts: ChipBurst[], dt: number, now: number): void {
    if (tub) this.fill(tub, now);
    for (const b of bursts) this.launch(b, now);
    this.fly(dt, now);
  }

  private fill(tub: Tub & { wood?: string }, now: number): void {
    const wood = (tub as { wood: keyof typeof materials }).wood;
    const density = materials[wood]?.densityKgM3 ?? 900;
    const swatch = materialContent[wood as keyof typeof materialContent]?.colour.samples ?? [];
    // The chips: a layer as deep as their bulk over the tub's floor.
    const depth = tub.chipKg / (density * CHIP_PACKING * Math.PI * this.floorR ** 2);
    this.layerY = this.floorY + depth;
    this.chipLayer.position.set(this.centre.x, this.layerY, this.centre.z);
    this.chipLayer.visible = tub.chipKg > 0.001;
    const mid = swatch[1]?.rgb ?? [120, 70, 60];
    const px = (this.chipColour.image as { data: Uint8Array }).data;
    if (px[0] !== mid[0] || px[1] !== mid[1] || px[2] !== mid[2]) { px.set([mid[0], mid[1], mid[2], 255]); this.chipColour.needsUpdate = true; }
    // The pieces bigger than a chip, by size class: as many as their mass makes (a block d × d × 2.5d), capped.
    const list: number[] = [];
    for (let i = classCount; i < tubDiametersM.length; i++) {
      const d = tubDiametersM[i], each = density * 2.5 * d ** 3, n = Math.round((tub.bins[i] ?? 0) / each);
      for (let k = 0; k < n && list.length < MAX_PIECES; k++) list.push(d);
    }
    const raw = swatch[0]?.rgb ?? [90, 50, 40];
    const c = new Color().setRGB(raw[0] / 255, raw[1] / 255, raw[2] / 255, SRGBColorSpace);
    const m = new Matrix4(), q = new Quaternion(), p = new Vector3(), s = new Vector3();
    if (list.length > this.shown) for (let k = this.shown; k < list.length; k++) this.bornAt[k] = now; // newly put in: they drop
    this.shown = list.length;
    this.rest = [];
    for (let k = 0; k < list.length; k++) {
      const d = list[k], a = k * 2.39996, r = Math.max(0, this.floorR - 1.3 * d) * Math.sqrt(((k * 0.618) % 1));
      const layer = Math.floor(k / 12);
      p.set(this.centre.x + Math.cos(a) * r, this.layerY + d * (0.5 + layer), this.centre.z + Math.sin(a) * r);
      q.setFromAxisAngle(UP, a * 1.7);
      s.set(d, d, 2.5 * d);
      m.compose(p, q, s);
      this.rest.push(m.clone());
      this.pieces.setMatrixAt(k, m);
      this.pieces.setColorAt(k, c);
    }
    this.pieces.count = list.length;
    this.pieces.visible = list.length > 0;
    this.pieces.instanceMatrix.needsUpdate = true;
    if (this.pieces.instanceColor) this.pieces.instanceColor.needsUpdate = true;
  }

  /** A strike's chips leave the chisel's lowest point (its cutting edge) with the sim's velocities. */
  private launch(b: ChipBurst, now: number): void {
    const chisel = this.parts.get(b.chiselId);
    if (!chisel) return;
    const box = new Box3().setFromObject(chisel), at = box.getCenter(new Vector3()).setY(box.min.y);
    for (const chip of b.chips) {
      if (this.flying.length >= MAX_CHIPS) this.flying.shift();
      this.flying.push({ p: at.clone(), v: new Vector3(...chip.velocityMS), q: new Quaternion().setFromAxisAngle(UP, chip.yawRad), s: new Vector3(chip.widthM, chip.thicknessM, chip.lengthM),
        c: new Color().setRGB(chip.colour[0] / 255, chip.colour[1] / 255, chip.colour[2] / 255, SRGBColorSpace), born: now, landed: false });
    }
  }

  private fly(dt: number, now: number): void {
    const m = new Matrix4();
    // Dropped-in pieces: y = rest + h − g t²/2 until they land.
    let dropping = false;
    for (let k = 0; k < this.rest.length; k++) {
      const t = (now - (this.bornAt[k] ?? -1e9)) / 1000, h = 0.5;
      if (t > Math.sqrt((2 * h) / G) + 0.05) continue;
      m.copy(this.rest[k]); m.elements[13] += Math.max(0, h - 0.5 * G * t * t);
      this.pieces.setMatrixAt(k, m); dropping = true;
    }
    if (dropping) this.pieces.instanceMatrix.needsUpdate = true;
    // Chips in flight: ballistic, landing on the chips' layer inside the tub (or the floor outside it), then lying 2 s.
    this.flying = this.flying.filter((c) => now - c.born < 2500);
    let k = 0;
    for (const c of this.flying) {
      if (!c.landed) {
        c.v.y -= G * dt;
        c.p.addScaledVector(c.v, dt);
        const inside = Math.hypot(c.p.x - this.centre.x, c.p.z - this.centre.z) < this.floorR;
        const ground = inside ? this.layerY : this.floorY - FLOOR_M;
        if (c.p.y <= ground + c.s.y / 2) { c.p.y = ground + c.s.y / 2; c.landed = true; }
      }
      this.spray.setMatrixAt(k, m.compose(c.p, c.q, c.s));
      this.spray.setColorAt(k, c.c);
      k++;
    }
    this.spray.count = k;
    this.spray.visible = k > 0;
    if (k) { this.spray.instanceMatrix.needsUpdate = true; if (this.spray.instanceColor) this.spray.instanceColor.needsUpdate = true; }
  }
}

const UP = new Vector3(0, 1, 0);

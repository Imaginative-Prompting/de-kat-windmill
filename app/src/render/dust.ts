// Chalk dust at the runners (WP-23): the simulation's runnerDust (src/sim/grind/visual.ts, published by the sim view)
// says how much fine dust each runner lifts from the bed (kg/s) and its colour (chalk white, the Red Room's ochre); here it
// becomes puffs at each runner's contact with the bed, where the runner really is in the scene, rising a little, carried
// along by the runner, slowing in the air and settling over a few seconds. One draw for all of it (a Points cloud with
// soft round sprites); a fixed pool, so a phone's cost is bounded. No simulation, no dust: nothing is invented.

import { BufferAttribute, BufferGeometry, CanvasTexture, Color, NormalBlending, Points, PointsMaterial, SRGBColorSpace, Vector3 } from "three";
import type { Object3D } from "three";
import type { RunnerDust } from "../sim/grind/visual.ts";
import { withWhiteBalance } from "./white-balance.ts";

/**
 * How many puffs a kilogram of lifted fines makes. Visual, calibrated to the filmed haze: at IMG_2036 (11:47, the open
 * pair at ~3.3 rpm) the sim lifts ~3–5 mg/s at each contact (the simulation work's measurement), and this rate gives the
 * pair's steady cloud: some 90 puffs a second in all, several hundred hanging at once.
 */
const PUFFS_PER_KG = 1.5e7;
/**
 * A puff's life (s), size (m) and peak opacity, calibrated to IMG_2036 f57: no plumes, a milky veil that hangs round the
 * open pair and over the bed, seen against the dark wall and frame behind (against the pale bed it hardly shows).
 */
const LIFE_S: [number, number] = [4, 9];
const PUFF_SIZE_M = 0.6;
const PUFF_ALPHA = 0.28;

interface Contact { runner: Object3D; spindle: Object3D }

export class RunnerDustCloud {
  readonly points: Points;
  private pos: Float32Array;
  private vel: Float32Array;
  private col: Float32Array;
  private age: Float32Array;
  private life: Float32Array;
  private next = 0;
  private owed = new Map<string, number>();
  private contacts: Record<"n" | "s", Contact[]>;
  private seed = 1;

  constructor(parts: ReadonlyMap<string, Object3D>, capacity: number) {
    const geo = new BufferGeometry();
    this.pos = new Float32Array(capacity * 3);
    this.vel = new Float32Array(capacity * 3);
    this.col = new Float32Array(capacity * 4);
    this.age = new Float32Array(capacity).fill(1e9);
    this.life = new Float32Array(capacity).fill(1);
    geo.setAttribute("position", new BufferAttribute(this.pos, 3));
    geo.setAttribute("color", new BufferAttribute(this.col, 4));
    // In the scene's light, so the eye's white balance too (white-balance.ts).
    const material = withWhiteBalance(new PointsMaterial({
      // Soft, wide puffs: a haze is a veil over the bed and the runners' feet, not specks.
      size: PUFF_SIZE_M, sizeAttenuation: true, vertexColors: true, transparent: true, depthWrite: false,
      map: puffTexture(), blending: NormalBlending,
    }));
    this.points = new Points(geo, material);
    this.points.frustumCulled = false;
    this.points.name = "runner-dust";
    const pair = (p: "n" | "s") => [1, 2].map((i) => ({ runner: parts.get(`runner-${p}-${i}`)!, spindle: parts.get(`spindle-${p}`)! })).filter((c) => c.runner && c.spindle);
    this.contacts = { n: pair("n"), s: pair("s") };
  }

  private rand(): number {
    this.seed = (Math.imul(this.seed, 1664525) + 1013904223) >>> 0;
    return this.seed / 4294967296;
  }

  /** Emits from the simulation's dust for this step and moves every puff on. */
  update(dt: number, dust: Record<"n" | "s", RunnerDust[]> | undefined): void {
    const n = this.age.length;
    if (dust) for (const pair of ["n", "s"] as const) for (const d of dust[pair] ?? []) {
      const c = this.contacts[pair][d.runner - 1];
      if (!c || !d.colour || d.kgPerSecond <= 0) continue;
      const key = `${pair}${d.runner}`;
      let owed = (this.owed.get(key) ?? 0) + d.kgPerSecond * dt * PUFFS_PER_KG;
      const contact = this.contactOf(c);
      const tangent = this.tangentOf(c);
      // The runner's axle runs out from the spindle: chalk leaves from both faces of the stone, not from under it (born
      // under its centre, every puff rose through the stone and hid inside it: 16 pixels changed at f57).
      const axle = new Vector3(-tangent.z, 0, tangent.x);
      // The simulation's colour is 8-bit sRGB [r, g, b] (materials.ts): into the renderer's linear working space.
      const colour = new Color().setRGB(d.colour[0] / 255, d.colour[1] / 255, d.colour[2] / 255, SRGBColorSpace);
      while (owed >= 1) {
        owed -= 1;
        const i = this.next; this.next = (this.next + 1) % n;
        const r = () => this.rand() - 0.5;
        const side = (this.next % 2 ? 1 : -1) * (0.2 + this.rand() * 0.15);
        this.pos.set([contact.x + axle.x * side + tangent.x * r() * 0.3, contact.y + 0.03 + this.rand() * 0.06, contact.z + axle.z * side + tangent.z * r() * 0.3], i * 3);
        // Thrown up by the rolling stone and carried along its track, with a scatter: it clears the curb (the runners
        // roll in a trough ~0.35 m below its rim) and hangs in the air as in the IMG_2036.
        this.vel.set([tangent.x * 0.25 + r() * 0.15, 0.4 + this.rand() * 0.35, tangent.z * 0.25 + r() * 0.15], i * 3);
        this.col.set([colour.r, colour.g, colour.b, 0], i * 4);
        this.age[i] = 0;
        this.life[i] = LIFE_S[0] + this.rand() * (LIFE_S[1] - LIFE_S[0]);
      }
      this.owed.set(key, owed);
    }
    const drag = Math.exp(-1.6 * dt);
    for (let i = 0; i < n; i++) {
      if (this.age[i] >= this.life[i]) { if (this.col[i * 4 + 3] !== 0) this.col[i * 4 + 3] = 0; continue; }
      this.age[i] += dt;
      const o = i * 3;
      this.vel[o] *= drag; this.vel[o + 2] *= drag;
      // Fine chalk hangs (the air holds it up more than it slows it sideways), then settles at a few cm/s.
      const lift = Math.exp(-0.8 * dt);
      this.vel[o + 1] = this.vel[o + 1] * lift - 0.03 * (1 - lift);
      this.pos[o] += this.vel[o] * dt; this.pos[o + 1] += this.vel[o + 1] * dt; this.pos[o + 2] += this.vel[o + 2] * dt;
      const t = this.age[i] / this.life[i];
      this.col[i * 4 + 3] = PUFF_ALPHA * Math.min(1, t * 6) * (1 - t) * (1 - t);
    }
    this.points.geometry.attributes.position.needsUpdate = true;
    this.points.geometry.attributes.color.needsUpdate = true;
  }

  /**
   * Where the runner meets the bed (world): under its centre, at its lowest point (the rolling stone's contact; its
   * world bounds' bottom, so the hub and axle above don't count: half the node's height put the puffs 15–20 cm inside
   * the bed, where the depth test hid every one, the simulation work 30 Nov).
   */
  private contactOf(c: Contact): Vector3 {
    const p = c.runner.getWorldPosition(new Vector3());
    return p.setY(lowestOf(c.runner));
  }

  /** The direction the runner rolls (world, horizontal). */
  private tangentOf(c: Contact): Vector3 {
    const p = c.runner.getWorldPosition(new Vector3()), s = c.spindle.getWorldPosition(new Vector3());
    return new Vector3(-(p.z - s.z), 0, p.x - s.x).normalize();
  }
}

/** The lowest point of a part's own meshes (world y). */
function lowestOf(o: Object3D): number {
  let lo = Infinity;
  o.updateWorldMatrix(true, true);
  o.traverse((x) => {
    const m = x as Object3D & { geometry?: BufferGeometry; isMesh?: boolean; userData: Record<string, unknown> };
    if (!m.isMesh || !m.geometry || m.userData.batch) return;
    if (!m.geometry.boundingBox) m.geometry.computeBoundingBox();
    lo = Math.min(lo, m.geometry.boundingBox!.clone().applyMatrix4(m.matrixWorld).min.y);
  });
  return Number.isFinite(lo) ? lo : o.getWorldPosition(new Vector3()).y;
}

/** A soft round puff (64 px, radial falloff). */
function puffTexture(): CanvasTexture {
  const c = document.createElement("canvas");
  c.width = c.height = 64;
  const g = c.getContext("2d")!;
  const grad = g.createRadialGradient(32, 32, 0, 32, 32, 32);
  grad.addColorStop(0, "rgba(255,255,255,1)");
  grad.addColorStop(0.45, "rgba(255,255,255,0.55)");
  grad.addColorStop(1, "rgba(255,255,255,0)");
  g.fillStyle = grad;
  g.fillRect(0, 0, 64, 64);
  return new CanvasTexture(c);
}

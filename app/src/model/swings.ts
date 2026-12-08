// The hinged parts the drive doesn't turn (WP-30): the brake lever, lifted by the rope, and the two engaging beams
// (wervelbalken) that swing a stone wheel out of mesh; and the stage's safety gate (release 7, gate.ts), which the cap's
// yaw opens (its swing in extras.gate.open_deg, rest closed). Each turns about its own local +Y (its hinge, at its origin) by up
// to its `swing_deg` extra; the model says the brake lever's positive angle lifts it, and the beams' positive angle
// takes the wheel out.

import { Quaternion, Vector3 } from "three";
import type { Object3D } from "three";
import type { Mill } from "./mill.ts";
import { gateIds, gateOpenDegOf } from "./gate.ts";

const Y = new Vector3(0, 1, 0);

interface Hinge { node: Object3D; rest: Quaternion; maxDeg: number }

export class Swings {
  private hinges = new Map<string, Hinge>();
  private q = new Quaternion();

  constructor(mill: Mill) {
    for (const id of ["brake-lever", "wervelbalk-n", "wervelbalk-s"]) {
      const node = mill.parts.get(id), maxDeg = Number(node?.userData?.swing_deg);
      if (node && Number.isFinite(maxDeg)) this.hinges.set(id, { node, rest: node.quaternion.clone(), maxDeg });
    }
    // Every stage gate (each part carrying extras.gate): its swing is open_deg.
    for (const id of gateIds(mill.parts)) {
      const node = mill.parts.get(id)!;
      this.hinges.set(id, { node, rest: node.quaternion.clone(), maxDeg: gateOpenDegOf(node) });
    }
  }

  /** The hinged nodes (they move: batch.ts keeps what's under each together). */
  nodes(): Object3D[] {
    return [...this.hinges.values()].map((h) => h.node);
  }

  has(id: string): boolean {
    return this.hinges.has(id);
  }

  /** Sets a hinge to a fraction of its swing (0 = rest, 1 = full), clamped. */
  set(id: string, fraction: number): void {
    const h = this.hinges.get(id);
    if (!h) return;
    const f = Math.min(1, Math.max(0, fraction));
    h.node.quaternion.copy(h.rest).multiply(this.q.setFromAxisAngle(Y, (f * h.maxDeg * Math.PI) / 180));
  }

  /** Sets a hinge by degrees (the clash gate and its stills), unclamped. */
  setDeg(id: string, deg: number): void {
    const h = this.hinges.get(id);
    if (!h) return;
    h.node.quaternion.copy(h.rest).multiply(this.q.setFromAxisAngle(Y, (deg * Math.PI) / 180));
  }

  /** From the simulation: the rope's lift (0–1) lifts the brake lever; a pair out of work swings its beam fully. */
  fromSim(brakeLift: number, engaged: { n: boolean; s: boolean }): void {
    this.set("brake-lever", brakeLift);
    this.set("wervelbalk-n", engaged.n ? 0 : 1);
    this.set("wervelbalk-s", engaged.s ? 0 : 1);
  }
}

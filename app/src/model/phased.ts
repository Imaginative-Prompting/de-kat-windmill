// Room round a point at every phase of the machine's motion, not just at rest: the runner frames, sweeps, wheels' arms
// and chisels sweep through space, and a camera track must clear them wherever they are. Used to fit (and bake) the
// tracks and by the browser check. Points far from anything that moves are tested once, at rest.

import { Box3, Sphere, Vector3 } from "three";
import type { Object3D } from "three";
import { camLift } from "../drive/drive.ts";
import type { Probe } from "./probe.ts";
import type { Rig } from "./rig.ts";

/** Phases per spindle turn the tracks are fitted and checked at: 8 let a runner frame's arm slip between samples (30 Nov:
 * 0.206 m found by the check, the fit's own samples saw 0.25), since the cap's heading shifts where the samples fall. */
export const PHASES = 24;

/** Runs `fn` with the machine posed at `phases` evenly spread spindle angles (and the matching cams), then restores it. */
export function eachPhase(rig: Rig, phases: number, fn: (k: number) => boolean | void): boolean {
  const d = rig.drive;
  const saved = { sail: d.sailAngle, heights: [...d.chiselState.entries()].map(([id, s]) => [id, s.height] as const) };
  const spindle = d.ratios.get("spindle-n") ?? 1;
  let ok = true;
  try {
    for (let k = 0; k < phases; k++) {
      d.sailAngle = (k / phases) * ((Math.PI * 2) / spindle);
      const cam = d.shaftAngle("camshaft");
      for (const c of d.chisels) d.chiselState.get(c.id)!.height = camLift(c, cam);
      rig.apply();
      rig.mill.root.updateMatrixWorld(true);
      if (fn(k) === false) { ok = false; break; }
    }
  } finally {
    d.sailAngle = saved.sail;
    for (const [id, h] of saved.heights) d.chiselState.get(id)!.height = h;
    rig.apply();
    rig.mill.root.updateMatrixWorld(true);
  }
  return ok;
}

/** The space each moving part can reach: a sphere round its axis that holds it at every angle. */
function sweptSpheres(rig: Rig): Sphere[] {
  const out: Sphere[] = [];
  const P = rig.mill.parts;
  const movers: Object3D[] = [];
  for (const id of ["upright-shaft", "spindle-n", "spindle-s", "camshaft", "windshaft"]) { const n = P.get(id); if (n) movers.push(n); }
  for (const [id, n] of P) if (/^chisel-\d+$/.test(id)) movers.push(n);
  for (const n of movers) {
    const box = new Box3().setFromObject(n);
    if (box.isEmpty()) continue;
    const s = box.getBoundingSphere(new Sphere());
    const axisPoint = n.getWorldPosition(new Vector3());
    // Turning about an axis through `axisPoint` can carry the sphere's centre anywhere within that distance of it.
    out.push(new Sphere(s.center, s.radius + 0.6 + Math.min(4, s.center.distanceTo(axisPoint) * 0.2)));
  }
  return out;
}

/** room(p, need) that holds at every phase. */
export function phasedRoom(rig: Rig, probe: Probe, phases = 8): (p: Vector3, need: number) => boolean {
  const spheres = sweptSpheres(rig);
  return (p, need) => {
    if (!probe.room(p, need)) return false;
    if (!spheres.some((s) => s.distanceToPoint(p) < need)) return true;
    return eachPhase(rig, phases, () => probe.room(p, need));
  };
}

/** Clearance (to `max`) at the worst phase. */
export function phasedClearance(rig: Rig, probe: Probe, p: Vector3, max = 3, phases = 8): number {
  let best = probe.clearance(p, max);
  eachPhase(rig, phases, () => { best = Math.min(best, probe.clearance(p, best)); });
  return best;
}

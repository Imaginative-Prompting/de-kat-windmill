// Ray tests against the mill: is a line blocked (fly or fade between tracks, hotspot visibility), how much room is
// round a point (keeping tracks clear of walls, the clearance check), where the floors are (free camera).
// BVH-accelerated (three-mesh-bvh), so they stay cheap on the full GLB.

import { BufferGeometry, InstancedMesh, Matrix4, Mesh, Raycaster, Sphere, Vector3 } from "three";
import type { Object3D } from "three";
import { acceleratedRaycast, computeBoundsTree, disposeBoundsTree } from "three-mesh-bvh";
import type { MeshBVH } from "three-mesh-bvh";
import type { Mill } from "./mill.ts";
import { ownIndex } from "./bvh.ts";

BufferGeometry.prototype.computeBoundsTree = computeBoundsTree;
BufferGeometry.prototype.disposeBoundsTree = disposeBoundsTree;
Mesh.prototype.raycast = acceleratedRaycast;


export interface SolidHit {
  /** Exact distance from query point to nearest solid surface, metres. */
  distance: number;
  /** Closest point on the solid surface, world coordinates. */
  point: Vector3;
  /** Unit normal pointing from the surface toward the query point (push-out direction). */
  normal: Vector3;
}

export interface Probe {
  blocked(a: Vector3, b: Vector3): boolean;
  /**
   * Can an eye at `eye` see the thing at `at`? Targets sit on or inside parts (a runner's hub, the octagon's axis), so
   * the first surface the ray meets only has to be near the target: within max(0.8 m, 20% of the distance).
   */
  sees(eye: Vector3, at: Vector3, subjectRadius?: number): boolean;
  /** Distance from p to the first surface hit along a, or Infinity. With `sight`, through glass (what the eye sees). */
  hit(p: Vector3, dir: Vector3, far: number, sight?: boolean): number;
  /** The first solid hit along dir and how far it is, or null (the checks: which part a ray lands on); with `sight`,
   * through glass. */
  hitObject(p: Vector3, dir: Vector3, far: number, sight?: boolean): { distance: number; object: Object3D } | null;
  /** Distance to the nearest solid surface (exact), capped at `max`. */
  clearance(p: Vector3, max?: number): number;
  /** Nearest solid surface point and outward push-out normal within `max` m, or null if clear past `max`. */
  nearestSolid(p: Vector3, max: number): SolidHit | null;
  /** Is there `need` metres of room round p (no solid surface closer)? */
  room(p: Vector3, need: number): boolean;
  floors(p: Vector3): { below: number | null; above: number | null };
}

export function makeProbe(mill: Mill): Probe {
  const seen = new Set<BufferGeometry>();
  for (const m of [...mill.solids, ...mill.floors]) {
    if (!seen.has(m.geometry)) {
      seen.add(m.geometry);
      ownIndex(m.geometry).computeBoundsTree();
    }
  }
  mill.root.updateMatrixWorld(true);
  const ray = new Raycaster();
  ray.firstHitOnly = true;
  ray.layers.enableAll(); // batched originals sit on a hidden layer (render/batch.ts); they're the solid parts
  // What the eye meets: every solid but glass (mill.glass). Room, clearance and a camera's path keep glass solid.
  const glassSet = new Set(mill.glass);
  const opaque = mill.solids.filter((m) => !glassSet.has(m));
  const hit = (p: Vector3, dir: Vector3, far: number, objs = mill.solids) => {
    ray.set(p, dir);
    ray.near = 0;
    ray.far = far;
    const h = ray.intersectObjects(objs, false)[0];
    return h ? h.distance : Infinity;
  };
  // Exact distance & closest world point on the nearest solid surface (BVH closest point), up to `max`. Uniform scale assumed per mesh.
  const inv = new Matrix4(), inst = new Matrix4(), world = new Matrix4(), local = new Vector3(), sph = new Sphere();
  const target = { point: new Vector3(), distance: 0, faceIndex: 0 };
  const bestWorld = new Vector3();
  for (const m of mill.solids) if (!m.geometry.boundsTree) ownIndex(m.geometry).computeBoundsTree();
  const nearestSolid = (p: Vector3, max: number): SolidHit | null => {
    let best = max;
    let found = false;
    for (const m of mill.solids) {
      const g = m.geometry;
      if (!g.boundingSphere) g.computeBoundingSphere();
      const im = m as unknown as InstancedMesh;
      const count = im.isInstancedMesh ? im.count : 1;
      if (im.isInstancedMesh) {
        if (!im.boundingSphere) im.computeBoundingSphere();
        sph.copy(im.boundingSphere!).applyMatrix4(m.matrixWorld);
        if (sph.distanceToPoint(p) > best) continue;
      }
      for (let i = 0; i < count; i++) {
        if (im.isInstancedMesh) { im.getMatrixAt(i, inst); world.multiplyMatrices(m.matrixWorld, inst); } else world.copy(m.matrixWorld);
        sph.copy(g.boundingSphere!).applyMatrix4(world);
        if (sph.distanceToPoint(p) > best) continue;
        const scale = world.getMaxScaleOnAxis();
        local.copy(p).applyMatrix4(inv.copy(world).invert());
        const r = (g.boundsTree as unknown as MeshBVH).closestPointToPoint(local, target, 0, best / scale);
        if (r) {
          const d = r.distance * scale;
          if (d < best) {
            best = d;
            bestWorld.copy(target.point).applyMatrix4(world);
            found = true;
          }
        }
      }
    }
    if (!found) return null;
    const point = bestWorld.clone();
    const normal = p.clone().sub(point);
    const len = normal.length();
    if (len > 1e-6) normal.divideScalar(len);
    else normal.set(0, 1, 0);
    return { distance: best, point, normal };
  };
  const distance = (p: Vector3, max: number): number => nearestSolid(p, max)?.distance ?? max;
  return {
    hit: (p, dir, far, sight = false) => hit(p, dir, far, sight ? opaque : mill.solids),
    hitObject(p, dir, far, sight = false) {
      ray.set(p, dir);
      ray.near = 0;
      ray.far = far;
      const h = ray.intersectObjects(sight ? opaque : mill.solids, false)[0];
      return h ? { distance: h.distance, object: h.object } : null;
    },
    blocked(a, b) {
      const d = b.clone().sub(a);
      const len = d.length();
      if (len < 0.1) return false;
      ray.set(a, d.divideScalar(len));
      ray.near = 0.05;
      ray.far = len - 0.05;
      return ray.intersectObjects(mill.solids, false).length > 0;
    },
    sees(eye, at, subjectRadius = 0) {
      const d = at.clone().sub(eye);
      const len = d.length();
      if (len < 0.1) return true;
      const first = hit(eye, d.divideScalar(len), len, opaque);
      return !Number.isFinite(first) || len - first <= Math.max(0.8, subjectRadius, 0.2 * len);
    },
    room: (p, need) => distance(p, need) >= need,
    clearance: (p, max = 3) => distance(p, max),
    nearestSolid,
    floors(p) {
      const down = hit(p.clone().setY(p.y + 0.3), new Vector3(0, -1, 0), 60, mill.floors);
      const up = hit(p, new Vector3(0, 1, 0), 60, mill.floors);
      return { below: Number.isFinite(down) ? p.y + 0.3 - down : null, above: Number.isFinite(up) ? p.y + up : null };
    },
  };
}

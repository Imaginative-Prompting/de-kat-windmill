// Cut reed ends breaking the silhouette at the stage and on the cap. All anchors
// come from the exported exterior material triangles: openings remain openings,
// the ridge follows the cap, and the eave retains its modeled undercut.
import {
  BufferGeometry,
  Color,
  CylinderGeometry,
  DynamicDrawUsage,
  Float32BufferAttribute,
  InstancedMesh,
  Matrix4,
  MeshStandardMaterial,
  Vector3,
} from "three";
import type { Mesh, Object3D } from "three";
import { hasRolledEave } from "./reed-courses.ts";
import { withWhiteBalance } from "./white-balance.ts";
import type { Mill } from "../model/mill.ts";

const up = new Vector3(0, 1, 0);
const point = new Vector3();
function hash(a: number, b: number, seed: number): number {
  let n = Math.imul(a, 1597334677) ^ Math.imul(b, 3812015801) ^ seed;
  n = Math.imul(n ^ (n >>> 16), 2246822519);
  return ((n ^ (n >>> 13)) >>> 0) / 4294967296;
}

// One exposed handful. The stalks disappear into the packed roof at their high
// ends. Each lower end has a straw rim surrounding a recessed, dark opening.
function reedBundle(): BufferGeometry {
  const positions: number[] = [],
    colors: number[] = [],
    indices: number[] = [];
  const vertex = (x: number, y: number, z: number, c: Color, shade: number) => {
    positions.push(x, y, z);
    colors.push(c.r * shade, c.g * shade, c.b * shade);
  };
  for (let j = 0; j < 5; j++) {
    const x = (j - 2) * 0.0052,
      y = hash(j, 3, 8) * 0.0016;
    const r = 0.0019 + 0.0016 * hash(j, 5, 7),
      length = 0.001 + 0.003 * hash(j, 8, 8);
    const color = new Color().lerpColors(new Color("#29291f"), new Color("#514a39"), hash(j, 19, 7));
    const first = positions.length / 3,
      sides = 5;
    for (let k = 0; k < sides; k++) {
      const a = (k * 2 * Math.PI) / sides,
        u = Math.cos(a) * r,
        v = Math.sin(a) * r;
      vertex(x + u, y - v * 0.65, 0.001 + v, color, 1.12);
      vertex(x + u * 0.56, y + 0.001, 0.001 + v * 0.56, color, 0.24);
    }
    const tip = positions.length / 3;
    vertex(x, y + length, -0.003, color, 0.8);
    vertex(x, y + 0.002, 0.001, color, 0.13);
    for (let k = 0; k < sides; k++) {
      const a = first + 2 * k,
        b = first + 2 * ((k + 1) % sides);
      indices.push(a, tip, b, a, b, b + 1, a, b + 1, a + 1, a + 1, b + 1, tip + 1);
    }
  }
  const g = new BufferGeometry();
  g.setAttribute("position", new Float32BufferAttribute(positions, 3));
  g.setAttribute("color", new Float32BufferAttribute(colors, 3));
  g.setIndex(indices);
  g.computeVertexNormals();
  return g;
}

interface Patch {
  centre: Vector3;
  outward: Vector3;
  matrices: Matrix4[];
}
function newPatch(map: Map<string, Patch>, p: Vector3, outward: Vector3) {
  const xyz = [p.x, p.y, p.z].map(Math.floor);
  const key = xyz.join(",");
  let patch = map.get(key);
  if (!patch) {
    patch = {
      centre: new Vector3(xyz[0] + 0.5, xyz[1] + 0.5, xyz[2] + 0.5),
      outward: outward.clone(),
      matrices: [],
    };
    map.set(key, patch);
  }
  return patch;
}

// Horizontal courses are staggered with correlated variations within a row.
// Test in the receiver triangle's own plane to preserve the door and hatch cuts.
function cover(
  a: Vector3,
  b: Vector3,
  c: Vector3,
  cap: boolean,
  rolled: boolean,
  reeds: Map<string, Patch>,
  hem: Map<string, Patch>,
) {
  const ab = b.clone().sub(a),
    ac = c.clone().sub(a),
    n = ab.clone().cross(ac).normalize();
  if (Math.abs(n.y) > 0.98 && !cap) return;
  if (n.dot(point.set(a.x, 0, a.z)) < -0.05) return;
  // No cut ends under the rolled eave: seen from just above its lip they stick out below it as dark specks.
  if (rolled && n.y < -0.5) return;
  const right = up.clone().cross(n);
  if (right.lengthSq() < 0.001) right.set(1, 0, 0);
  right.normalize();
  const along = n.clone().cross(right).normalize();
  const x = [a.dot(right), b.dot(right), c.dot(right)],
    y = [a.dot(along), b.dot(along), c.dot(along)];
  const det = (x[1] - x[0]) * (y[2] - y[0]) - (x[2] - x[0]) * (y[1] - y[0]);
  if (Math.abs(det) < 1e-8) return;
  const minX = Math.min(...x),
    maxX = Math.max(...x),
    minY = Math.min(...y),
    maxY = Math.max(...y);
  for (let row = Math.floor(minY / 0.068) - 1; row <= Math.ceil(maxY / 0.068); row++) {
    for (let col = Math.floor(minX / 0.042) - 1; col <= Math.ceil(maxX / 0.042); col++) {
      const u = (col + hash(row, 3, 95) + 0.52 * hash(row, col, 474)) * 0.042;
      const v = (row + 0.81 * hash(row, col, 268) + 0.19 * Math.sin(u * 3.6 + row)) * 0.068;
      const s = ((u - x[0]) * (y[2] - y[0]) - (v - y[0]) * (x[2] - x[0])) / det;
      const t = ((x[1] - x[0]) * (v - y[0]) - (y[1] - y[0]) * (u - x[0])) / det;
      if (s < 0 || t < 0 || s + t >= 1) continue;
      const p = a.clone().addScaledVector(ab, s).addScaledVector(ac, t);
      // Most of the lower belt is held tight behind its fine mesh. Only a
      // few cut ends break it. At the edge the butts are fully exposed.
      // The net holds the wall tight. Only the dressed, bare edges show
      // ends in silhouette; the broad surface is the continuous coursed mesh.
      if (cap ? p.y > 0.39 : p.y > 8.31 || p.y < 8.2) continue;
      p.addScaledVector(n, cap ? 0.021 : rolled ? 0.003 : 0.026);
      const matrix = new Matrix4()
        .makeBasis(right, along, n)
        .multiply(new Matrix4().makeRotationZ((hash(row, col, 456) - 0.5) * 0.54));
      matrix.scale(point.setScalar(0.76 + 0.44 * hash(row, col, 626))).setPosition(p);
      newPatch(reeds, p, n).matrices.push(matrix);
    }
  }
  if (cap) return;
  // The bound green top edge at 9.60 m on the solved IMG_2051. Intersections
  // with the actual surface stop the binding precisely at a break in the roof.
  const hits: Vector3[] = [];
  for (const [p, q] of [
    [a, b],
    [b, c],
    [c, a],
  ]) {
    if (p.y < 9.6 !== q.y < 9.6)
      hits.push(
        p
          .clone()
          .lerp(q, (9.6 - p.y) / (q.y - p.y))
          .addScaledVector(n, 0.012),
      );
  }
  if (hits.length === 2) {
    const axis = hits[1].clone().sub(hits[0]),
      len = axis.length();
    if (len < 0.001) return;
    const mid = hits[0].lerp(hits[1], 0.5);
    const matrix = new Matrix4().makeBasis(
      n.clone().cross(axis).normalize(),
      axis.normalize(),
      n.clone().negate(),
    );
    matrix.scale(point.set(0.003, len, 0.003)).setPosition(mid);
    newPatch(hem, mid, n).matrices.push(matrix);
  }
}

const NEAR_M = 4.7;
class ReedLayer {
  private readonly last = new Vector3(Infinity, Infinity, Infinity);
  readonly mesh: InstancedMesh;
  private readonly parent: Object3D;
  private readonly patches: Patch[];
  constructor(
    parent: Object3D,
    patches: Patch[],
    geometry: BufferGeometry,
    material: MeshStandardMaterial,
    max: number,
  ) {
    this.parent = parent;
    this.patches = patches;
    this.mesh = new InstancedMesh(
      geometry,
      material,
      Math.min(
        max,
        patches.reduce((sum, p) => sum + p.matrices.length, 0),
      ),
    );
    this.mesh.name = material.name;
    this.mesh.count = 0;
    this.mesh.instanceMatrix.setUsage(DynamicDrawUsage);
    this.mesh.frustumCulled = false;
    this.mesh.userData.noReflect = true;
    this.mesh.raycast = () => {};
    parent.add(this.mesh);
  }
  update(worldEye: Vector3) {
    const eye = this.parent.worldToLocal(point.copy(worldEye));
    if (this.last.distanceToSquared(eye) < 0.09) return;
    this.last.copy(eye);
    let count = 0;
    const nearby = this.patches.filter(
      (p) =>
        p.centre.distanceToSquared(eye) <= NEAR_M * NEAR_M && p.outward.dot(eye) >= p.outward.dot(p.centre) - 0.35,
    );
    nearby.sort((a, b) => a.centre.distanceToSquared(eye) - b.centre.distanceToSquared(eye));
    for (const patch of nearby) {
      for (const matrix of patch.matrices) {
        if (count >= this.mesh.instanceMatrix.count) break;
        this.mesh.setMatrixAt(count++, matrix);
      }
    }
    this.mesh.count = count;
    this.mesh.visible = count > 0;
    this.mesh.instanceMatrix.clearUpdateRanges();
    if (count) this.mesh.instanceMatrix.addUpdateRange(0, count * 16);
    this.mesh.instanceMatrix.needsUpdate = true;
  }
}

export function modelThatch(mill: Mill, openingSurfaces?: ReadonlyMap<string, Mesh[]>) {
  const layers: ReedLayer[] = [];
  const bundle = reedBundle(),
    material = new MeshStandardMaterial({ vertexColors: true, roughness: 0.95 });
  material.name = "cut reed bundles";
  material.onBeforeCompile = (shader) => {
    // Shrink each clump into its registered surface point before its LOD
    // cell is retired. The resolved height field takes over at this scale.
    shader.vertexShader = shader.vertexShader.replace(
      "#include <begin_vertex>",
      `
      #include <begin_vertex>
      vec3 anchor = (modelMatrix * instanceMatrix[3]).xyz;
      transformed *= 1.0 - smoothstep(2.8, 3.6, distance(cameraPosition,anchor));`,
    );
  };
  // The white balance (engine, R12) chains after the bundles' own hook, so it is applied last.
  withWhiteBalance(material);
  const cord = withWhiteBalance(new MeshStandardMaterial({ color: 0x425944, roughness: 0.85 }));
  cord.name = "green net binding";
  for (const id of ["thatch", "cap"]) {
    const part = mill.parts.get(id);
    if (!part) continue;
    part.updateWorldMatrix(true, true);
    const inverse = part.matrixWorld.clone().invert(),
      reeds = new Map<string, Patch>(),
      hem = new Map<string, Patch>();
    const collect = (o: Object3D) => {
      const m = o as Mesh;
      if (!m.isMesh || m.userData.batch || Array.isArray(m.material)) return;
      const pick = m.material.userData.library;
      if (
        !(id === "cap"
          ? pick?.material === "ext-reed-thatch"
          : pick?.material === "exterior-projected" && pick.variant === "thatch-body")
      )
        return;
      const g = m.geometry,
        p = g.attributes.position,
        idx = g.index;
      const rolled = id === "thatch" && hasRolledEave(g);
      const matrix = new Matrix4().multiplyMatrices(inverse, m.matrixWorld);
      const v = (i: number) => new Vector3().fromBufferAttribute(p, idx ? idx.getX(i) : i).applyMatrix4(matrix);
      for (let i = 0; i < (idx?.count ?? p.count); i += 3)
        cover(v(i), v(i + 1), v(i + 2), id === "cap", rolled, reeds, hem);
    };
    if (openingSurfaces) openingSurfaces.get(id)?.forEach(collect);
    else part.traverse(collect);
    if (reeds.size) layers.push(new ReedLayer(part, [...reeds.values()], bundle, material, 3500));
    if (hem.size) layers.push(new ReedLayer(part, [...hem.values()], new CylinderGeometry(1, 1, 1, 5), cord, 200));
  }
  return (eye: Vector3, enabled: boolean) => {
    for (const layer of layers) {
      if (enabled) layer.update(eye);
      layer.mesh.visible = enabled && layer.mesh.count > 0;
    }
  };
}

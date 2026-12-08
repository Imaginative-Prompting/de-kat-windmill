// Light shafts (WP-23): the daylight coming in at the windows, seen in the chalk-dusty air. The filming day was overcast,
// so there are no hard sun beams: each window (the bake's bake portals, blender/bake/areas.json: where, which
// way, how big, its sky's colour) gets a soft shaft angled down into the room, made of three crossed cards with soft
// edges, fading along the beam, added to what's behind. All of them in one draw. Windows in the cap turn with it.
// Seen only from inside (1 Dec, IMG_2058's proof: from outside the cards showed through the glass, and an edge of each
// tilted card poked through the wall as a faint X beside the window): each beam starts just inside its wall, and the
// shafts fade out while the eye isn't enclosed (setIndoors).

import { AddEquation, BufferAttribute, BufferGeometry, Color, CustomBlending, DoubleSide, Matrix3, Matrix4, Mesh, OneFactor, OneMinusSrcColorFactor, ShaderMaterial, Vector3 } from "three";
import type { Object3D } from "three";
import areas from "../../../blender/bake/areas.json" with { type: "json" };
import model from "../../../blender/dimensions.json" with { type: "json" };
import { withWhiteBalance } from "./white-balance.ts";

interface Portal { id: string; above?: string; position_b: number[]; target_b: number[]; size_x: number; size_y: number; sky_color: number[] }

/** Blender (Z up) → glTF (Y up). */
const toG = (v: number[]) => new Vector3(v[0], v[2], -v[1]);

/** A portal marked `above` a floor holds heights above it (blender/bake/areas_io.py): back into model metres. */
const floors: Record<string, number> = model.dims["floors.z"].value;
const lift = (v: number[], above?: string) => (above ? [v[0], v[1], v[2] + floors[above]] : v);

/** Every window portal of the bake, with the area it belongs to. */
export function portals(): (Portal & { area: string })[] {
  const out: (Portal & { area: string })[] = [];
  for (const [area, a] of Object.entries((areas as { areas: Record<string, { window_portals?: Portal[] }> }).areas)) {
    for (const p of a.window_portals ?? []) out.push({ ...p, area, position_b: lift(p.position_b, p.above), target_b: lift(p.target_b, p.above) });
  }
  return out;
}

/** One shaft per window: three cards round the beam's axis (u across 0..1, v along 0..1), as triangle lists. */
export function shaftGeometry(list: (Portal & { area: string })[], length: number): { pos: number[]; uv: number[]; col: number[]; nrm: number[]; cap: boolean[] } {
  const pos: number[] = [], uv: number[] = [], col: number[] = [], nrm: number[] = [], cap: boolean[] = [];
  for (const p of list) {
    const at = toG(p.position_b), to = toG(p.target_b);
    // Overcast light falls in and down: the window's inward direction, tipped down.
    const inward = to.clone().sub(at).setY(0).normalize();
    const dir = inward.clone().add(new Vector3(0, -0.55, 0)).normalize();
    const width = Math.max(p.size_x, p.size_y);
    const c = new Color().setRGB(p.sky_color[0], p.sky_color[1], p.sky_color[2]);
    // Three cards at 0°, 60°, 120° round the axis, widening a little along the beam.
    const side0 = new Vector3().crossVectors(dir, new Vector3(0, 1, 0)).normalize();
    const up0 = new Vector3().crossVectors(side0, dir).normalize();
    // The tilted cards lean across the wall's plane at the window: start the beam inside by as much as their half-width
    // reaches back out (the first 8% of a beam is faded in anyway), plus 2 cm.
    let reach = 0;
    for (let k = 0; k < 3; k++) reach = Math.max(reach, Math.abs(side0.clone().multiplyScalar(Math.cos((k * Math.PI) / 3)).addScaledVector(up0, Math.sin((k * Math.PI) / 3)).dot(inward)));
    at.addScaledVector(dir, ((width / 2) * reach) / dir.dot(inward) + 0.02);
    for (let k = 0; k < 3; k++) {
      const a = (k * Math.PI) / 3;
      const across = side0.clone().multiplyScalar(Math.cos(a)).addScaledVector(up0, Math.sin(a));
      const normal = new Vector3().crossVectors(dir, across).normalize();
      const q = (s: number, t: number) => at.clone().addScaledVector(dir, t * length).addScaledVector(across, s * (width / 2) * (1 + 0.35 * t));
      const quad = [[-1, 0], [1, 0], [1, 1], [-1, 0], [1, 1], [-1, 1]];
      for (const [s, t] of quad) {
        const v = q(s, t);
        pos.push(v.x, v.y, v.z);
        uv.push((s + 1) / 2, t);
        col.push(c.r, c.g, c.b);
        nrm.push(normal.x, normal.y, normal.z);
      }
      cap.push(p.area === "upper-cap");
    }
  }
  return { pos, uv, col, nrm, cap };
}

export class LightShafts {
  readonly mesh: Mesh;
  readonly capMesh: Mesh | null;
  private readonly strength: number;
  private readonly uStrength: { value: number };
  private indoors = true;

  /** `cap`: the cap's node (its windows' shafts turn with it); `strength`: how bright the shafts are at the window. */
  constructor(cap: Object3D | null, strength = 0.06, length = 2.6) {
    const all = portals();
    this.strength = strength;
    this.uStrength = { value: strength };
    // Light in the air, so the eye's white balance too (white-balance.ts), before its tone mapping like every draw.
    const material = withWhiteBalance(new ShaderMaterial({
      uniforms: { uStrength: this.uStrength },
      vertexShader: /* glsl */ `
        attribute vec3 color;
        attribute vec3 cardNormal;
        varying vec2 vUv; varying vec3 vColor; varying vec3 vView; varying vec3 vCardNormal;
        void main() {
          vUv = uv; vColor = color;
          vec4 world = modelMatrix * vec4(position, 1.0);
          vView = cameraPosition - world.xyz;
          vCardNormal = mat3(modelMatrix) * cardNormal;
          gl_Position = projectionMatrix * viewMatrix * world;
        }`,
      fragmentShader: /* glsl */ `
        uniform float uStrength;
        varying vec2 vUv; varying vec3 vColor; varying vec3 vView; varying vec3 vCardNormal;
        void main() {
          float edge = smoothstep(0.0, 0.35, vUv.x) * smoothstep(1.0, 0.65, vUv.x);   // soft sides
          float along = smoothstep(0.0, 0.08, vUv.y) * pow(1.0 - vUv.y, 1.6);        // from the window, fading in the room
          // A card seen edge-on is a hard line (looking down the beam, the three made a star at IMG_2037 and 2053):
          // each fades as it turns edge-on to the eye.
          float facing = smoothstep(0.2, 0.6, abs(dot(normalize(vView), normalize(vCardNormal))));
          gl_FragColor = vec4(vColor * uStrength * edge * along * facing, 1.0);
          #include <tonemapping_fragment>
          #include <colorspace_fragment>
        }`,
      // Screen, not add: src + dst (1 - src) is the same over the dark room, but can't push a near-white window (the room's
      // exposure lifts its view to ~245) past white (1 Dec: added, 2-26% of 2053's window pixels clipped at gains 4-8).
      transparent: true, depthWrite: false, side: DoubleSide, toneMapped: true,
      blending: CustomBlending, blendEquation: AddEquation, blendSrc: OneFactor, blendDst: OneMinusSrcColorFactor,
    }));
    const make = (list: typeof all, parent: Object3D | null) => {
      if (!list.length) return null;
      const g = shaftGeometry(list, length);
      const geo = new BufferGeometry();
      geo.setAttribute("position", new BufferAttribute(new Float32Array(g.pos), 3));
      geo.setAttribute("uv", new BufferAttribute(new Float32Array(g.uv), 2));
      geo.setAttribute("color", new BufferAttribute(new Float32Array(g.col), 3));
      geo.setAttribute("cardNormal", new BufferAttribute(new Float32Array(g.nrm), 3));
      const mesh = new Mesh(geo, material);
      mesh.name = "light-shafts";
      mesh.renderOrder = 2;
      // Light, not a thing: never picked, never an occluder, never in the water's reflection.
      mesh.raycast = () => {};
      mesh.userData.noReflect = true;
      if (parent) {
        // Into the cap's frame (the portals are given at the cap's rest pose), so the shafts turn with it.
        parent.updateWorldMatrix(true, false);
        const inv = new Matrix4().copy(parent.matrixWorld).invert();
        geo.applyMatrix4(inv);
        (geo.getAttribute("cardNormal") as BufferAttribute).applyNormalMatrix(new Matrix3().getNormalMatrix(inv)); // its own attribute: applyMatrix4 leaves it

      }
      return mesh;
    };
    this.mesh = make(all.filter((p) => p.area !== "upper-cap"), null)!;
    this.capMesh = cap ? make(all.filter((p) => p.area === "upper-cap"), cap) : null;
    if (this.capMesh && cap) cap.add(this.capMesh);
  }

  /** Is the eye enclosed (inside a room)? The shafts fade in or out over 0.4 s (update). */
  setIndoors(on: boolean): void { this.indoors = on; }

  /** Eases the shafts toward indoors or out; hidden (no draw) once faded out. */
  update(dt: number): void {
    const target = this.indoors ? this.strength : 0;
    const step = (this.strength * dt) / 0.4;
    const u = this.uStrength;
    u.value = target > u.value ? Math.min(target, u.value + step) : Math.max(target, u.value - step);
    const on = u.value > 1e-4;
    this.mesh.visible = on;
    if (this.capMesh) this.capMesh.visible = on;
  }

  /** Jumps straight to indoors or out (a track change's cut, a check's still). */
  snap(): void { this.uStrength.value = this.indoors ? this.strength : 0; this.update(0); }
}

/**
 * Is `eye` enclosed: of eight level rays round it, do at least seven meet a surface within `within` metres? Inside the
 * base, a shed or the cap's floors, the walls are all round (an open door lets one out); on the stage, the dyke or the
 * water, most rays fly off.
 */
export function enclosed(eye: Vector3, hit: (p: Vector3, dir: Vector3, far: number) => number, within = 10): boolean {
  let n = 0;
  const d = new Vector3();
  for (let k = 0; k < 8; k++) {
    const a = (k * Math.PI) / 4;
    if (Number.isFinite(hit(eye, d.set(Math.cos(a), 0, Math.sin(a)), within))) n++;
  }
  return n >= 7;
}

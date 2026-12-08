// The Zaan's reflection (the water track is the first view): a planar mirror rendered into a small sRGB target from the
// camera reflected in the water's plane (three's Reflector maths, oblique near plane at the water), drawing only what the
// water can show: the sky and the outside of the mill (REFLECT_LAYER, retagged as batches and baked copies come and go).
// The water material (library.ts, LIB_WATER) mixes it in by fresnel, bent by its own ripples. Phone budget: the pass
// runs only while the water is in view, at a quarter of the screen's resolution on phones (half on desktops), and draws
// the exterior's batches only.

import { Box3, Frustum, Matrix4, PerspectiveCamera, Plane, SRGBColorSpace, Vector2, Vector3, Vector4, WebGLRenderTarget } from "three";
import type { Mesh, Object3D, Scene, WebGLRenderer } from "three";

/** The layer the mirror camera draws. */
export const REFLECT_LAYER = 2;

/** The mill's interior for the reflection: the base's axis, the old centre rule's radius, the whole-box rule's radius
 * (the base's half-width less 0.3 m, as the visible set's), and the height it stays under (the stage). */
export interface Interior { centre: Vector3; radius: number; boxRadius: number; topY: number }

export class Mirror {
  readonly target: WebGLRenderTarget;
  readonly textureMatrix = new Matrix4();
  readonly camera = new PerspectiveCamera();
  /** Water's top (world y) and extent (frustum test). */
  readonly bounds = new Box3();
  private scale: number;
  private frustum = new Frustum();
  private m = new Matrix4();

  constructor(water: Mesh[], scale: number) {
    this.scale = scale;
    for (const w of water) this.bounds.expandByObject(w);
    this.target = new WebGLRenderTarget(1, 1, { colorSpace: SRGBColorSpace });
    this.target.texture.generateMipmaps = false;
    this.camera.layers.set(REFLECT_LAYER);
  }

  get planeY(): number {
    return this.bounds.max.y;
  }

  /** Is the water worth mirroring from this camera: above it, and some of it in view? */
  wanted(camera: PerspectiveCamera): boolean {
    if (camera.position.y <= this.planeY + 0.02) return false;
    this.frustum.setFromProjectionMatrix(this.m.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse));
    return this.frustum.intersectsBox(this.bounds);
  }

  /** Renders the reflection for this camera (the caller checked `wanted`). */
  render(renderer: WebGLRenderer, scene: Scene, camera: PerspectiveCamera): void {
    const size = renderer.getDrawingBufferSize(new Vector2());
    const w = Math.max(64, Math.round(size.x * this.scale)), h = Math.max(64, Math.round(size.y * this.scale));
    if (this.target.width !== w || this.target.height !== h) this.target.setSize(w, h);

    // The virtual camera: the real one reflected in the plane y = planeY (position, look target and up).
    const y0 = this.planeY, N = new Vector3(0, 1, 0), P = new Vector3(0, y0, 0);
    const eye = camera.getWorldPosition(new Vector3());
    const rot = new Matrix4().extractRotation(camera.matrixWorld);
    const look = new Vector3(0, 0, -1).applyMatrix4(rot).add(eye);
    const reflect = (v: Vector3) => P.clone().sub(v).reflect(N).negate().add(P);
    const vc = this.camera;
    vc.position.copy(reflect(eye));
    vc.up.set(0, 1, 0).applyMatrix4(rot).reflect(N);
    vc.lookAt(reflect(look));
    vc.far = camera.far;
    vc.updateMatrixWorld();
    vc.projectionMatrix.copy(camera.projectionMatrix);

    // World position → the target's UV (projective).
    this.textureMatrix.set(0.5, 0, 0, 0.5, 0, 0.5, 0, 0.5, 0, 0, 0.5, 0.5, 0, 0, 0, 1)
      .multiply(vc.projectionMatrix).multiply(vc.matrixWorldInverse);

    // Oblique near plane at the water, so nothing below it shows in the reflection (Lengyel's method, as Reflector).
    const plane = new Plane().setFromNormalAndCoplanarPoint(N, P).applyMatrix4(vc.matrixWorldInverse);
    const clip = new Vector4(plane.normal.x, plane.normal.y, plane.normal.z, plane.constant);
    const pe = vc.projectionMatrix.elements;
    const q = new Vector4((Math.sign(clip.x) + pe[8]) / pe[0], (Math.sign(clip.y) + pe[9]) / pe[5], -1, (1 + pe[10]) / pe[14]);
    clip.multiplyScalar(2 / clip.dot(q));
    pe[2] = clip.x; pe[6] = clip.y; pe[10] = clip.z + 1 - 0.003; pe[14] = clip.w;
    vc.projectionMatrixInverse.copy(vc.projectionMatrix).invert();

    const before = renderer.getRenderTarget(), shadows = renderer.shadowMap.autoUpdate;
    renderer.shadowMap.autoUpdate = false; // the sun's shadow map is the same this frame
    renderer.setRenderTarget(this.target);
    renderer.clear();
    renderer.render(scene, vc);
    renderer.setRenderTarget(before);
    renderer.shadowMap.autoUpdate = shadows;
  }

  /**
   * Is a world box the mill's interior: inside the base and below the stage? Release 10 (the review, 2 Dec): the WHOLE
   * box, every corner within `radius` of the axis and its top under `topY`, as the visible set's rule (visible.ts). By
   * its centre, a stage strut or a piece of the stage's underside drawn alone read as interior and dropped out of the
   * water's reflection, while the same piece merged into a batch reaching outward was reflected: the reflection depended
   * on how things batched. `rule: "centre"` is the old test (?mirrorRule=centre), for the two-load proof.
   */
  static interior(box: Box3, interior: Interior, rule: "box" | "centre" = Mirror.rule): boolean {
    if (rule === "centre") {
      const c = box.getCenter(new Vector3());
      return Math.hypot(c.x - interior.centre.x, c.z - interior.centre.z) < interior.radius && box.max.y < interior.topY;
    }
    if (box.max.y >= interior.topY) return false;
    for (const x of [box.min.x, box.max.x]) for (const z of [box.min.z, box.max.z]) if (Math.hypot(x - interior.centre.x, z - interior.centre.z) > interior.boxRadius) return false;
    return true;
  }
  static rule: "box" | "centre" = "box";

  /**
   * Which drawn meshes the water can show: everything above it except the mill's interior (Mirror.interior: wholly
   * inside the base and below the stage), and never the water itself. Run again when batches or baked copies change what's
   * drawn.
   */
  static tag(root: Object3D, water: Set<Mesh>, interior: Interior, planeY: number): number {
    const box = new Box3();
    let n = 0;
    root.traverse((o) => {
      const m = o as Mesh;
      if (!m.isMesh) return;
      let show = !water.has(m) && m.layers.isEnabled(0) && !m.userData.noReflect;
      // A batch that says (batch.ts's zone, set by main.ts with this same rule per member): a skinned batch spans the
      // whole mill, so its bounds can't tell.
      if (show && typeof m.userData.reflects === "boolean") show = m.userData.reflects;
      else if (show) {
        box.setFromObject(m);
        show = box.max.y > planeY + 0.05 && !Mirror.interior(box, interior);
      }
      if (show) { m.layers.enable(REFLECT_LAYER); n++; } else m.layers.disable(REFLECT_LAYER);
    });
    return n;
  }
}

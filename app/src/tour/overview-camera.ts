// Whole-mill 3D Overview orbital camera mode (release 13).
//
// Registers on the camera UI work's CameraController as mode "overview". Orbits smoothly 360° around the ghosted windmill
// with SoftAxis momentum, clamped elevation/radius, smooth pull-out handoff from any Tour or FreeCamera pose, and
// immediate interruptibility on the first drag or pinch. Plain math, no DOM.

import { Matrix4, PerspectiveCamera, Quaternion, Vector3 } from "three";
import { SoftAxis } from "./soft.ts";
import type { CameraModeHandler, CameraPose } from "./camera-controller.ts";

const DEG = Math.PI / 180;
const TAU = Math.PI * 2;
const UP = new Vector3(0, 1, 0);

/** The overview's vertical field of view (degrees) for a viewport aspect: a little wider in portrait, narrower on wide screens. */
export function overviewFov(base: number, aspect: number): number {
  return aspect < 0.75 ? Math.min(54, base + 4) : aspect < 1 ? base : Math.max(36, base - 4);
}

/** Fractions of the viewport the hero framing keeps clear: the HUD's chips on top, the shell bar below, a rim at the sides. */
export interface SafeFrame { top: number; bottom: number; side: number }
export const OVERVIEW_SAFE: SafeFrame = { top: 0.09, bottom: 0.1, side: 0.04 };

export interface OverviewFit { radius: number; centreY: number }

/**
 * The hero framing that keeps every given point inside the safe frame from ANY azimuth at this elevation (release 13: at
 * 390×844 the fixed 42 m radius ran the air orbit's ring past both edges and cut the top sail tip; the pull-out enters at
 * the azimuth the camera came from, and the orbit turns freely, so one azimuth is not enough). For an orbit camera looking
 * at the centre, each point bounds the radius linearly: depth = q·fwd + r, so |q·right| ≤ tanH·(1−2·side)·depth gives
 * r ≥ |q·right| / (tanH·(1−2·side)) − q·fwd, and the same for the top and bottom. The radius is the largest bound over
 * points and azimuths. The centre's height sets the composition: the smallest radius alone pressed the content against
 * the bar in portrait (where the width decides the radius: top 0.13, bottom −0.78 of the frame), so the height is the one
 * whose content sits midway between the HUD and the bar, among heights that cost at most 10% more radius than the least.
 */
export function fitOverview(
  points: readonly Vector3[],
  o: { aspect: number; fovDeg: number; elevation: number; centreX: number; centreZ: number; safe?: SafeFrame; azimuths?: number; stepM?: number },
): OverviewFit | null {
  if (!points.length || !(o.aspect > 0)) return null;
  const safe = o.safe ?? OVERVIEW_SAFE;
  const tanV = Math.tan((o.fovDeg * DEG) / 2), tanH = tanV * o.aspect;
  const kx = tanH * (1 - 2 * safe.side), kTop = tanV * (1 - 2 * safe.top), kBot = tanV * (1 - 2 * safe.bottom);
  const nAz = o.azimuths ?? 48, step = o.stepM ?? 0.5;
  const ce = Math.cos(o.elevation), se = Math.sin(o.elevation);
  let lo = Infinity, hi = -Infinity;
  for (const p of points) { lo = Math.min(lo, p.y); hi = Math.max(hi, p.y); }
  // Each azimuth's camera basis. Out from the centre to the camera: d = (ce·sa, se, ce·ca); fwd = −d; right = fwd × up
  // normalised = (ca, 0, −sa); up' = right × fwd = (−se·sa, ce, −se·ca).
  const basis = (n: number) => Array.from({ length: n }, (_, k) => {
    const az = (k / n) * TAU, sa = Math.sin(az), ca = Math.cos(az);
    return [-ce * sa, -se, -ce * ca, ca, -sa, -se * sa, ce, -se * ca] as const;
  });
  const coarse = basis(nAz), fine = basis(nAz * 4);
  // The radius that fits at centre height cy, and the frame's highest and lowest point (NDC y) at that radius.
  const frameAt = (cy: number, bases: typeof coarse) => {
    let r = 0;
    for (const [fx, fy, fz, rx, rz, ux, uy, uz] of bases) {
      for (const p of points) {
        const qx = p.x - o.centreX, qy = p.y - cy, qz = p.z - o.centreZ;
        const qf = qx * fx + qy * fy + qz * fz, qr = qx * rx + qz * rz, qu = qx * ux + qy * uy + qz * uz;
        const need = Math.max(Math.abs(qr) / kx, qu > 0 ? qu / kTop : -qu / kBot, 1) - qf;
        if (need > r) r = need;
      }
    }
    let top = -Infinity, bottom = Infinity;
    for (const [fx, fy, fz, , , ux, uy, uz] of bases) {
      for (const p of points) {
        const qx = p.x - o.centreX, qy = p.y - cy, qz = p.z - o.centreZ;
        const v = (qx * ux + qy * uy + qz * uz) / ((qx * fx + qy * fy + qz * fz + r) * tanV);
        if (v > top) top = v;
        if (v < bottom) bottom = v;
      }
    }
    // Room left above the content (to the HUD) minus room left below it (to the bar): 0 when it sits midway.
    return { r, tilt: (1 - 2 * safe.top - top) - (bottom + 1 - 2 * safe.bottom) };
  };
  const rows: { cy: number; r: number; tilt: number }[] = [];
  for (let cy = lo; cy <= hi + 1e-9; cy += step) rows.push({ cy, ...frameAt(cy, coarse) });
  const best = Math.min(...rows.map((x) => x.r));
  const pick = rows.filter((x) => x.r <= best * 1.1).reduce((a, b) => (Math.abs(b.tilt) < Math.abs(a.tilt) ? b : a));
  return { radius: frameAt(pick.cy, fine).r, centreY: pick.cy };
}

export interface OverviewOptions {
  /** Orbit centre in world glTF coordinates (defaults to octagon mid-height). */
  centre?: Vector3;
  /** Default hero azimuth (rad, 0 = +Z south, -pi/4 = SW). */
  heroAzimuth?: number;
  /** Default hero elevation (rad). */
  heroElevation?: number;
  /** Default orbit radius (m). */
  heroRadius?: number;
  minRadius?: number;
  maxRadius?: number;
  /** Base vertical FOV in degrees (portrait-safe "height" framing). */
  fov?: number;
  /** Seconds of idle before gentle attract-mode orbit begins (0 disables). */
  idleSeconds?: number;
  /** The viewport's aspect now, for the fitted hero framing (setFitPoints); without it, the last one apply() saw. */
  aspect?: () => number;
}

interface EntryTween {
  fromPos: Vector3;
  fromQuat: Quaternion;
  fromFov: number;
  t: number;
  duration: number;
}

export class OverviewCamera {
  readonly centre: Vector3;
  readonly heroAzimuth: number;
  readonly heroElevation: number;
  readonly heroRadius: number;
  readonly azimuth: SoftAxis;
  readonly elevation: SoftAxis;
  readonly radius: SoftAxis;
  readonly fov: number;
  idleSeconds: number;
  idle = 0;
  private tween: EntryTween | null = null;
  private recentering = false;
  // Scratch objects (zero per-frame allocations)
  private tmpPos = new Vector3();
  private tmpQuat = new Quaternion();
  private tmpMat = new Matrix4();
  private readonly maxRadius: number;
  private readonly aspectNow: () => number;
  private lastAspect = 0.75;
  private fitPoints: readonly Vector3[] = [];
  private fitCache: (OverviewFit & { aspect: number }) | null = null;
  private tmpTargetPos = new Vector3();
  private tmpTargetQuat = new Quaternion();

  constructor(opts: OverviewOptions = {}) {
    this.centre = opts.centre ? opts.centre.clone() : new Vector3(0, 10.6, 0);
    this.heroAzimuth = opts.heroAzimuth ?? -0.74; // SW 3/4 view across the Zaan & sails
    this.heroElevation = opts.heroElevation ?? 0.24; // ~13.8° above horizontal
    this.heroRadius = opts.heroRadius ?? 42;
    this.maxRadius = opts.maxRadius ?? 65;
    this.aspectNow = opts.aspect ?? (() => this.lastAspect);
    this.fov = opts.fov ?? 48;
    this.idleSeconds = opts.idleSeconds ?? 6;

    this.azimuth = new SoftAxis({ decay: 0.28, stiffness: 90 });
    this.elevation = new SoftAxis({ min: 6 * DEG, max: 68 * DEG, decay: 0.24, stiffness: 110, band: 6 * DEG });
    this.radius = new SoftAxis({
      min: opts.minRadius ?? 14,
      max: opts.maxRadius ?? 65,
      decay: 0.22,
      stiffness: 110,
      band: 3,
    });
    this.azimuth.set(this.heroAzimuth);
    this.elevation.set(this.heroElevation);
    this.radius.set(this.heroRadius);
  }

  /** Whether the initial pull-out transition is still playing. */
  get transitioning(): boolean {
    return this.tween !== null;
  }

  /**
   * What the hero framing keeps in frame (overview-stage.ts overviewFitPoints: every track's ribbon, the sail tips, the
   * base). Without points the framing is the fixed heroRadius about the given centre.
   */
  setFitPoints(points: readonly Vector3[]): void {
    this.fitPoints = points;
    this.fitCache = null;
  }

  /** The hero radius and centre height for the viewport's aspect now (fitted when there are fit points). */
  heroFrame(): OverviewFit {
    const aspect = this.aspectNow();
    if (!this.fitPoints.length || !(aspect > 0)) return { radius: this.heroRadius, centreY: this.centre.y };
    if (!this.fitCache || Math.abs(this.fitCache.aspect - aspect) > 0.005) {
      const fit = fitOverview(this.fitPoints, {
        aspect, fovDeg: overviewFov(this.fov, aspect), elevation: this.heroElevation, centreX: this.centre.x, centreZ: this.centre.z,
      });
      this.fitCache = fit ? { ...fit, aspect } : { radius: this.heroRadius, centreY: this.centre.y, aspect };
    }
    return this.fitCache;
  }

  /** Puts the orbit on the hero frame's centre and lets the zoom reach a little past its radius; returns the frame. */
  private takeHeroFrame(): OverviewFit {
    const hero = this.heroFrame();
    this.centre.y = hero.centreY;
    this.radius.max = Math.max(this.maxRadius, hero.radius * 1.3);
    return hero;
  }

  /** Enter Overview from another camera mode's pose with a smooth pull-out to the nearest natural azimuth. */
  enter(from: CameraPose | null, instant = false): void {
    const hero = this.takeHeroFrame();
    this.idle = 0;
    this.recentering = false;
    this.clearHomes();
    this.azimuth.cruise = null;

    let az = this.heroAzimuth;
    if (from) {
      const dx = from.position.x - this.centre.x;
      const dz = from.position.z - this.centre.z;
      if (Math.hypot(dx, dz) >= 2.0) {
        az = Math.atan2(dx, dz);
      } else {
        // Inside the octagon: pull out opposite the camera's forward look direction.
        const back = new Vector3(0, 0, 1).applyQuaternion(from.quaternion);
        if (Math.hypot(back.x, back.z) > 0.1) az = Math.atan2(back.x, back.z);
      }
    }

    this.azimuth.set(az);
    this.elevation.set(this.heroElevation);
    this.radius.set(hero.radius);

    if (from && !instant) {
      this.tween = {
        fromPos: from.position.clone(),
        fromQuat: from.quaternion.clone(),
        fromFov: from.fov,
        t: 0,
        duration: 0.7,
      };
    } else {
      this.tween = null;
    }
  }

  exit(): void {
    this.tween = null;
    this.recentering = false;
    this.clearHomes();
    this.azimuth.cruise = null;
  }

  /** User drag orbit (dyaw > 0 drags pointer right -> rotates around the mill smoothly). */
  look(dyaw: number, dpitch: number): void {
    this.cancelAuto();
    this.azimuth.dragBy(-dyaw * 1.15);
    this.elevation.dragBy(dpitch * 0.9);
  }

  lookRelease(vyaw: number, vpitch: number): void {
    this.azimuth.release(-vyaw * 1.15);
    this.elevation.release(vpitch * 0.9);
  }

  /** Pinch / key zoom (factor < 1 zooms closer to the mill). */
  zoom(factor: number): void {
    if (!Number.isFinite(factor) || factor <= 0) return;
    this.cancelAuto();
    const target = this.radius.value * factor;
    this.radius.moveBy(target - this.radius.value);
  }

  /** Scroll wheel dolly (forward > 0 zooms closer). */
  push(forward: number): void {
    if (!Number.isFinite(forward)) return;
    this.cancelAuto();
    const factor = Math.exp(-forward * 0.35);
    this.radius.moveBy(this.radius.value * (factor - 1));
  }

  /** Smoothly ease back to the hero SW 3/4 framing. */
  recenter(): void {
    this.tween = null;
    this.idle = 0;
    this.azimuth.cruise = null;
    // Pick nearest congruent hero azimuth to avoid spinning 350° the wrong way.
    const diff = wrapAngle(this.heroAzimuth - this.azimuth.value);
    this.azimuth.home = this.azimuth.value + diff;
    this.elevation.home = this.heroElevation;
    this.radius.home = this.heroFrame().radius;
    this.azimuth.homeStiffness = 32;
    this.elevation.homeStiffness = 32;
    this.radius.homeStiffness = 32;
    this.recentering = true;
  }

  update(dt: number): void {
    if (!(dt > 0)) return;
    if (this.tween) {
      this.tween.t += dt;
      if (this.tween.t >= this.tween.duration) this.tween = null;
      return;
    }

    this.azimuth.update(dt);
    this.elevation.update(dt);
    this.radius.update(dt);

    if (this.recentering) {
      const done =
        Math.abs(this.azimuth.value - (this.azimuth.home ?? this.azimuth.value)) < 1e-3 &&
        Math.abs(this.elevation.value - (this.elevation.home ?? this.elevation.value)) < 1e-3 &&
        Math.abs(this.radius.value - (this.radius.home ?? this.radius.value)) < 0.05;
      if (done) {
        this.recentering = false;
        this.clearHomes();
      }
      return;
    }

    const busy =
      this.azimuth.held ||
      this.elevation.held ||
      Math.abs(this.azimuth.vel) > 0.01 ||
      Math.abs(this.elevation.vel) > 0.01 ||
      Math.abs(this.radius.vel) > 0.05;
    if (busy) {
      this.idle = 0;
      this.azimuth.cruise = null;
    } else if (this.idleSeconds > 0) {
      this.idle += dt;
      if (this.idle >= this.idleSeconds) {
        this.azimuth.cruise = 0.04;
      }
    }
  }

  /** Compute current spherical orbital pose (ignoring entry tween). */
  private orbitPose(posOut: Vector3, quatOut: Quaternion): void {
    const r = this.radius.value;
    const el = this.elevation.value;
    const az = this.azimuth.value;
    const horiz = r * Math.cos(el);
    posOut.set(
      this.centre.x + horiz * Math.sin(az),
      this.centre.y + r * Math.sin(el),
      this.centre.z + horiz * Math.cos(az),
    );
    this.tmpMat.lookAt(posOut, this.centre, UP);
    quatOut.setFromRotationMatrix(this.tmpMat);
  }

  pose(out?: CameraPose): CameraPose {
    const p = out ?? { position: new Vector3(), quaternion: new Quaternion(), fov: this.fov, near: 0.2 };
    this.orbitPose(this.tmpTargetPos, this.tmpTargetQuat);
    if (this.tween) {
      const u = Math.min(1, Math.max(0, this.tween.t / this.tween.duration));
      // Smooth cubic ease-out so the pull-out feels brisk at launch and settles gently
      const e = 1 - Math.pow(1 - u, 3);
      p.position.lerpVectors(this.tween.fromPos, this.tmpTargetPos, e);
      p.quaternion.slerpQuaternions(this.tween.fromQuat, this.tmpTargetQuat, e);
      p.fov = this.tween.fromFov + (this.fov - this.tween.fromFov) * e;
      p.near = 0.2;
      return p;
    }
    p.position.copy(this.tmpTargetPos);
    p.quaternion.copy(this.tmpTargetQuat);
    p.fov = this.fov;
    p.near = 0.2;
    return p;
  }

  apply(camera: PerspectiveCamera, aspect: number): void {
    const p = this.pose({ position: this.tmpPos, quaternion: this.tmpQuat, fov: this.fov });
    camera.position.copy(p.position);
    camera.quaternion.copy(p.quaternion);
    // A little wider in portrait, narrower on wide desktops; the hero radius is fitted with the same lens (heroFrame).
    camera.fov = overviewFov(p.fov, aspect);
    if (aspect > 0) this.lastAspect = aspect;
    camera.near = p.near ?? 0.2;
    camera.far = 800;
    camera.updateProjectionMatrix();
  }

  private cancelAuto(): void {
    this.idle = 0;
    this.azimuth.cruise = null;
    if (this.recentering) {
      this.recentering = false;
      this.clearHomes();
    }
    if (this.tween) {
      // Snap spherical axes to the current tween position so dragging mid-flight never jumps!
      const cur = this.pose();
      const rel = cur.position.clone().sub(this.centre);
      const r = Math.max(this.radius.min, Math.min(this.radius.max, rel.length()));
      const el = Math.asin(Math.max(-0.99, Math.min(0.99, rel.y / Math.max(1e-3, rel.length()))));
      const az = Math.atan2(rel.x, rel.z);
      this.azimuth.set(az);
      this.elevation.set(Math.max(this.elevation.min, Math.min(this.elevation.max, el)));
      this.radius.set(r);
      this.tween = null;
    }
  }

  private clearHomes(): void {
    this.azimuth.home = null;
    this.elevation.home = null;
    this.radius.home = null;
  }
}

function wrapAngle(rad: number): number {
  let a = ((rad + Math.PI) % TAU + TAU) % TAU - Math.PI;
  if (a < -Math.PI) a += TAU;
  return a;
}

/** Registerable CameraModeHandler wrapping OverviewCamera for CameraController.register(). */
export function makeOverviewMode(overview: OverviewCamera): CameraModeHandler {
  return {
    id: "overview",
    enter(from, opts) {
      overview.enter(from, Boolean(opts?.instant));
    },
    exit() {
      overview.exit();
    },
    update(dt) {
      overview.update(dt);
    },
    pose(out) {
      return overview.pose(out);
    },
    apply(camera, aspect) {
      overview.apply(camera, aspect);
    },
    look(dyaw, dpitch) {
      overview.look(dyaw, dpitch);
    },
    lookRelease(vyaw, vpitch) {
      overview.lookRelease(vyaw, vpitch);
    },
    zoom(factor) {
      overview.zoom(factor);
    },
    push(forward) {
      overview.push(forward);
    },
    recenter() {
      overview.recenter();
      return true;
    },
  };
}

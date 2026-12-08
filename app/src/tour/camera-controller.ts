// Extensible multi-mode camera controller (release 12).
//
// Coordinates camera modes ("tour", "free", and future modes such as "overview", "air-orbit", or an "explode" overlay
// registered by the views work) with clean zero-jump pose handoffs and a smooth vertical viewport offset (for bottom
// sheets or sliders) without coupling mode internals to main.ts. Plain math, no DOM.

import { PerspectiveCamera, Quaternion, Vector3 } from "three";
import type { Pose, TourCamera } from "./tour-camera.ts";
import type { FreeCamera } from "./free-camera.ts";

export type BuiltinCameraMode = "tour" | "free";
export type CameraMode = BuiltinCameraMode | (string & {});

export interface CameraPose extends Pose {
  near?: number;
}

export interface CameraModeHandler {
  readonly id: CameraMode;
  /** Called when activating this mode, handed the previous mode's world pose for seamless transitions. */
  enter?(from: CameraPose | null, opts?: Record<string, unknown>): void;
  /** Called when leaving this mode. */
  exit?(): void;
  /** Advance mode state by `dt` seconds. */
  update(dt: number): void;
  /** Current world pose. */
  pose(out?: CameraPose): CameraPose;
  /** Apply current pose + aspect/FOV/near rules to a three.js PerspectiveCamera. */
  apply(camera: PerspectiveCamera, aspect: number): void;
  /** Optional look delta (radians) & inertial release velocity. */
  look?(dyaw: number, dpitch: number): void;
  lookRelease?(vyaw: number, vpitch: number): void;
  /** Optional zoom factor (<1 zooms in). */
  zoom?(factor: number): void;
  /** Optional forward push (wheel/trackpad). */
  push?(forward: number): void;
  /** Optional smooth re-center (returns true if handled). */
  recenter?(): boolean;
  /** Optional fade amount 0..1 (e.g. blocked transition). */
  fade?(): number;
}

export type ModeChangeListener = (next: CameraMode, prev: CameraMode) => void;

/**
 * Multi-mode camera coordinator. Registers built-in "tour" and "free" modes and accepts additional mode handlers via
 * `register()` (e.g. overview / air-orbit / exploded-view modes). Also manages a smooth vertical viewport offset so a
 * bottom sheet or bottom slider can keep the framed subject visible in the unobstructed upper region.
 */
export class CameraController {
  private handlers = new Map<CameraMode, CameraModeHandler>();
  private current: CameraModeHandler;
  private listeners = new Set<ModeChangeListener>();
  /** Target vertical viewport shift in CSS pixels (+ shifts the rendered scene upward to clear a bottom sheet). */
  private offsetTargetPx = 0;
  private offsetPx = 0;
  /** Time constant (seconds) for smoothing vertical viewport offset transitions. */
  offsetTau = 0.085;

  constructor(initial: CameraModeHandler, ...extra: CameraModeHandler[]) {
    this.handlers.set(initial.id, initial);
    for (const h of extra) this.handlers.set(h.id, h);
    this.current = initial;
  }

  get mode(): CameraMode {
    return this.current.id;
  }

  get handler(): CameraModeHandler {
    return this.current;
  }

  has(id: CameraMode): boolean {
    return this.handlers.has(id);
  }

  get(id: CameraMode): CameraModeHandler | undefined {
    return this.handlers.get(id);
  }

  /** Register a new camera mode (or replace an existing handler) for extensibility (overview, air-orbit, etc.). */
  register(handler: CameraModeHandler): void {
    this.handlers.set(handler.id, handler);
  }

  onModeChange(fn: ModeChangeListener): () => void {
    this.listeners.add(fn);
    return () => this.listeners.delete(fn);
  }

  /** Switch to another registered mode, handing it the current world pose for a seamless handoff. */
  setMode(id: CameraMode, opts?: Record<string, unknown>): void {
    if (this.current.id === id) return;
    const next = this.handlers.get(id);
    if (!next) throw new Error(`unknown camera mode: ${id}`);
    const prevId = this.current.id;
    const from = this.current.pose({ position: new Vector3(), quaternion: new Quaternion(), fov: 60 });
    this.current.exit?.();
    this.current = next;
    next.enter?.(from, opts);
    for (const fn of this.listeners) fn(id, prevId);
  }

  /** Smoothly shift the projection center upward by `px` pixels (e.g. half of a bottom sheet's height). */
  setViewOffsetY(px: number, instant = false): void {
    this.offsetTargetPx = Math.max(0, px);
    if (instant) this.offsetPx = this.offsetTargetPx;
  }

  get viewOffsetY(): number {
    return this.offsetPx;
  }

  update(dt: number): void {
    dt = Math.min(Math.max(dt, 0), 0.1);
    this.current.update(dt);
    const gap = this.offsetTargetPx - this.offsetPx;
    if (Math.abs(gap) < 0.1) this.offsetPx = this.offsetTargetPx;
    else this.offsetPx += gap * (1 - Math.exp(-dt / Math.max(1e-3, this.offsetTau)));
  }

  pose(out?: CameraPose): CameraPose {
    return this.current.pose(out);
  }

  fade(): number {
    return this.current.fade?.() ?? 0;
  }

  /** Apply the active mode to `camera`, then apply any active vertical viewport offset (`viewHeightPx` in CSS px). */
  apply(camera: PerspectiveCamera, viewWidthPx: number, viewHeightPx: number): void {
    const aspect = viewWidthPx / Math.max(1, viewHeightPx);
    this.current.apply(camera, aspect);
    if (this.offsetPx > 0.25 && viewWidthPx > 0 && viewHeightPx > 0) {
      // Positive y-offset in Three.js setViewOffset shifts the rendered scene UPWARD on screen.
      camera.setViewOffset(viewWidthPx, viewHeightPx, 0, this.offsetPx, viewWidthPx, viewHeightPx);
    } else if (camera.view?.enabled) {
      camera.clearViewOffset();
    }
  }
}

/** Built-in handler wrapping TourCamera. */
export function makeTourMode(tour: TourCamera): CameraModeHandler {
  return {
    id: "tour",
    enter(from, opts) {
      if (!from) return;
      const trackId = typeof opts?.trackId === "string" ? opts.trackId : null;
      const startU = typeof opts?.startU === "number" ? opts.startU : undefined;
      const instant = Boolean(opts?.instant);
      if (trackId) {
        tour.setTrack(trackId, { instant, from, startU });
      } else {
        // Default: the design choice (2 Dec) — return to the NEAREST clear point on the nearest track.
        const near = tour.nearestTrack(from.position);
        tour.setTrack(near.id, { instant, from, startU: near.u });
      }
    },
    update(dt) {
      tour.update(dt);
    },
    pose(out) {
      return tour.pose(out);
    },
    apply(camera, aspect) {
      tour.aspect = aspect;
      tour.apply(camera);
    },
    look(dyaw, dpitch) {
      tour.look(dyaw, dpitch);
    },
    lookRelease(vyaw, vpitch) {
      tour.lookRelease(vyaw, vpitch);
    },
    zoom(factor) {
      tour.zoom(factor);
    },
    recenter() {
      tour.recenter();
      return true;
    },
    fade() {
      return tour.fade;
    },
  };
}

/** Built-in handler wrapping FreeCamera. */
export function makeFreeMode(free: FreeCamera, tour: TourCamera): CameraModeHandler {
  return {
    id: "free",
    enter(from) {
      if (from) free.placeAt(from.position, from.quaternion, from.fov);
    },
    exit() {
      free.move.set(0, 0, 0);
      free.velocity.set(0, 0, 0);
    },
    update(dt) {
      free.update(dt);
    },
    pose(out) {
      const p = out ?? { position: new Vector3(), quaternion: new Quaternion(), fov: 65 };
      p.position.copy(free.position);
      free.quaternion(p.quaternion);
      p.fov = free.fov.value;
      p.near = 0.05;
      return p;
    },
    apply(camera, aspect) {
      tour.aspect = aspect;
      camera.position.copy(free.position);
      free.quaternion(camera.quaternion);
      camera.fov = tour.effectiveFov(free.fov.value);
      camera.near = 0.05;
      camera.updateProjectionMatrix();
    },
    look(dyaw, dpitch) {
      free.look(dyaw, dpitch);
    },
    lookRelease(vyaw, vpitch) {
      free.lookRelease(vyaw, vpitch);
    },
    zoom(factor) {
      free.zoom(factor);
    },
    push(forward) {
      free.push(forward);
    },
  };
}

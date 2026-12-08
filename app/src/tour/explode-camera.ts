// The exploded view's camera (r13): the overview's orbit, momentum and pinch (overview-camera.ts), framing the mill as it
// opens. It starts looking into the gap the two halves of the shell part around (explode-plan.ts VIEW_DEG), backs off
// and lifts its centre as the amount grows, and keeps whatever zoom the visitor chose on top. Plain math, no DOM.

import { Vector3 } from "three";
import { MOVES, VIEW_DEG } from "../render/explode-plan.ts";
import type { Vec3 } from "../render/explode-plan.ts";
import { OverviewCamera, fitOverview, makeOverviewMode, overviewFov } from "./overview-camera.ts";
import type { OverviewFit, SafeFrame } from "./overview-camera.ts";
import type { CameraModeHandler, CameraPose } from "./camera-controller.ts";

const DEG = Math.PI / 180;

/** Clear of the chips on top and the dock below. */
export const EXPLODE_SAFE: SafeFrame = { top: 0.09, bottom: 0.12, side: 0 };
/** The framing has backed all the way off by this amount: ahead of the cap and sails, so they stay under the chips. */
const BACKED_OFF_BY = 0.4;

/** The mill's measures the framing needs (m, the model's frame: z up). */
const HUB = { aheadM: 4.4, z: 18.2, sailM: 10.65 };
const BASE = { r: 8.4, stageZ: 7.1 };
const SHELL = { thatchR: 4.9, thatchRiseM: 9.35 };
const TAIL = { backM: 7, z: 7.2 };

/** A model-frame point in three's frame (y up, north is −z). */
const at = (x: number, y: number, z: number) => new Vector3(x, z, -y);

/** What has to be in frame, closed (a = 0) or fully open (a = 1), with the windshaft pointing along `shaft`. */
export function explodeFitPoints(shaft: Vec3, open: boolean): Vector3[] {
  const out: Vector3[] = [];
  const [ax, ay, az] = shaft;
  // (the windshaft tilts up, so the sails climb as they are drawn out along it)
  const lift = open ? MOVES.cap.up : 0, climb = open ? MOVES.sails.out * az : 0;
  const ahead = HUB.aheadM + (open ? MOVES.sails.out : 0);
  // The sails' sweep: a circle across the windshaft.
  for (let k = 0; k < 12; k++) {
    const t = (k / 12) * Math.PI * 2, side = Math.cos(t) * HUB.sailM;
    out.push(at(ax * ahead - ay * side, ay * ahead + ax * side, HUB.z + lift + climb + Math.sin(t) * HUB.sailM));
  }
  out.push(at(-ax * TAIL.backM, -ay * TAIL.backM, TAIL.z + lift));
  // The ground it stands on.
  for (let k = 0; k < 8; k++) out.push(at(Math.cos(k * 45 * DEG) * BASE.r, Math.sin(k * 45 * DEG) * BASE.r, 0));
  // The stage and the shell: round the axis when closed; in two halves, left and right of the view, when open.
  const right = (VIEW_DEG + 90) * DEG, rx = Math.cos(right), ry = Math.sin(right);
  for (const side of [-1, 1]) {
    const stage = side * (BASE.r + (open ? MOVES.wall.side + MOVES.wall.step : 0));
    out.push(at(rx * stage, ry * stage, BASE.stageZ + (open ? MOVES.wall.up : 0)));
    const shell = side * (SHELL.thatchR + (open ? MOVES.thatch.side + MOVES.thatch.step : 0));
    const z = BASE.stageZ + (open ? MOVES.thatch.up : 0);
    out.push(at(rx * shell, ry * shell, z), at(rx * shell, ry * shell, z + SHELL.thatchRiseM));
  }
  return out;
}

export interface ExplodeCameraOptions {
  /** The exploded view's amount, 0..1. */
  amount: () => number;
  /** Which way the windshaft points (out through the nose), in the model's frame. */
  windshaft: () => Vec3;
  aspect: () => number;
}

export class ExplodeCamera extends OverviewCamera {
  private readonly amount: () => number;
  private readonly shaft: () => Vec3;
  private readonly viewport: () => number;
  private fits: { closed: OverviewFit; open: OverviewFit; aspect: number } | null = null;
  /** The frame the orbit's radius and centre were last set by. */
  private framed: OverviewFit = { radius: 40, centreY: 12 };

  constructor(o: ExplodeCameraOptions) {
    super({
      aspect: o.aspect,
      heroAzimuth: Math.atan2(Math.cos(VIEW_DEG * DEG), -Math.sin(VIEW_DEG * DEG)),
      heroElevation: 5 * DEG, // low: from above, each floor would hide the one below it
      minRadius: 12,
      maxRadius: 170,
      idleSeconds: 0, // turning by itself would carry a half of the shell in front of the machinery
    });
    this.amount = o.amount;
    this.shaft = o.windshaft;
    this.viewport = o.aspect;
    this.elevation.min = -4 * DEG;
  }

  override heroFrame(): OverviewFit {
    const aspect = this.viewport();
    if (!(aspect > 0)) return this.framed;
    if (!this.fits || Math.abs(this.fits.aspect - aspect) > 0.005) {
      const fit = (open: boolean) => fitOverview(explodeFitPoints(this.shaft(), open), {
        aspect, fovDeg: overviewFov(this.fov, aspect), elevation: this.heroElevation, centreX: 0, centreZ: 0, safe: EXPLODE_SAFE,
      })!;
      this.fits = { closed: fit(false), open: fit(true), aspect };
    }
    const t = Math.min(1, Math.max(0, this.amount() / BACKED_OFF_BY)), k = t * t * (3 - 2 * t);
    const { closed, open } = this.fits;
    return { radius: closed.radius + (open.radius - closed.radius) * k, centreY: closed.centreY + (open.centreY - closed.centreY) * k };
  }

  override enter(from: CameraPose | null, instant = false): void {
    this.fits = null; // the wind may have turned the cap since last time
    super.enter(from, instant);
    this.azimuth.set(this.heroAzimuth); // into the gap, wherever the visitor came from
    this.framed = this.heroFrame();
  }

  override update(dt: number): void {
    this.follow();
    super.update(dt);
  }

  /** Back off (or close in) with the amount, keeping the visitor's own zoom as a ratio on top. */
  follow(): void {
    const next = this.heroFrame();
    if (next.radius === this.framed.radius && next.centreY === this.framed.centreY) return;
    this.radius.max = Math.max(170, next.radius * 1.4);
    this.radius.set(this.radius.value * (next.radius / this.framed.radius));
    this.centre.y += next.centreY - this.framed.centreY;
    this.framed = next;
  }
}

export function makeExplodeMode(camera: ExplodeCamera): CameraModeHandler {
  return { ...makeOverviewMode(camera), id: "explode" };
}

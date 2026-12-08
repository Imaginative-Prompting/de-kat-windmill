// The eye's adaptation (release 12, design note 4 Dec). The whole-mill
// bake is one physical exposure everywhere, so nothing in the light swaps as the camera moves. What a phone did in each
// room (exposed and balanced the shot for it: the ground floor ~3x the outdoors) is the eye's: the room the eye is in sets
// a target, its exposure_scale times its calibration_rgb (the bake's room_exposures, fitted to the footage), and the eye
// eases to it like an eye adjusting, in log light, ~1 s to settle; never a cut. The target splits in two (the review,
// 5 Dec): its brightness (exposure_scale times the calibration's luminance) multiplies the light the bake gives the
// building; its colour (the calibration at unit luminance) is the white balance, ONE gain on everything drawn, the sky
// included, as a phone's was (white-balance.ts). The surroundings (LIB_OUTDOOR) keep the outdoors' own exposure; seen
// from a room they take main.ts's outdoor gain on top.

import { Box3, Vector3 } from "three";
import type { RoomExposure } from "./baked.ts";
import { libraryBakeTint, libraryBakeTintOut } from "./library.ts";
import { chromaOf, lumaOf, whiteBalance } from "./white-balance.ts";

export interface Room {
  id: string;
  outdoors: boolean;
  bounds: Box3;
  volume: number;
  /** The room's exposure: what the bake's light is multiplied by while the eye is in it. */
  exposure: number;
  /** Its colour balance (the camera's for that room), on top of the exposure. */
  rgb: [number, number, number];
}

/** The eye's time constant (s): 95% of the way in 3 of them, ~1 s, the same for brighter and darker (log light). */
export const EYE_TAU = 0.33;
/** A step back over a room's edge holds its exposure while within this much of it (m): a doorway never flickers. */
const HOLD_M = 0.25;

const box = (r: Pick<RoomExposure, "bounds_min" | "bounds_max">) => new Box3(new Vector3(...r.bounds_min), new Vector3(...r.bounds_max));
const volumeOf = (b: Box3) => { const s = b.getSize(new Vector3()); return s.x * s.y * s.z; };

/** The rooms of the whole-mill bake (manifest.room_exposures). */
export function roomsFrom(list: readonly RoomExposure[]): Room[] {
  return list.map((r) => { const b = box(r); return { id: r.id, outdoors: !!r.outdoors, bounds: b, volume: volumeOf(b), exposure: r.exposure_scale, rgb: r.calibration_rgb ?? [1, 1, 1] }; });
}

/**
 * Release 11's per-area bakes as rooms: each area's exposure is baked into its light already (1 here), its colour balance
 * is its calibration_rgb, and the largest area is the outdoors (as baked.ts lit them).
 */
export function legacyRooms(areas: readonly { id: string; bounds: Box3; volume: number; manifest: { exposure?: { calibration_rgb?: [number, number, number] } } }[]): Room[] {
  const outdoors = [...areas].sort((a, b) => b.volume - a.volume)[0];
  return areas.map((a) => ({ id: a.id, outdoors: a === outdoors, bounds: a.bounds, volume: a.volume, exposure: 1, rgb: a.manifest.exposure?.calibration_rgb ?? [1, 1, 1] }));
}

/** The room an eye at p is in: not enclosed, the outdoors; enclosed, the smallest room holding it, else the nearest room. */
export function roomAt(rooms: readonly Room[], p: Vector3, enclosed: boolean): Room | null {
  const outdoors = rooms.find((r) => r.outdoors) ?? null;
  if (!enclosed) return outdoors;
  const inside = rooms.filter((r) => !r.outdoors);
  const holding = inside.filter((r) => r.bounds.containsPoint(p)).sort((a, b) => a.volume - b.volume)[0];
  return holding ?? inside.sort((a, b) => a.bounds.distanceToPoint(p) - b.bounds.distanceToPoint(p))[0] ?? outdoors;
}

export class Adaptation {
  readonly rooms: Room[];
  readonly outdoors: Room | null;
  /** The room the eye is adapting to. */
  room: Room | null;
  /** Held where it is (a check measuring the light itself: tools/walk-light.mjs); update and tick do nothing. */
  held = false;
  /** Whether standing in an interior room's box counts as indoors (inRoom): the whole-mill bake's boxes, never release 11's. */
  readonly boxesIndoors: boolean;
  /** The target exposure (all three channels) and white balance. */
  private readonly target = new Vector3(1, 1, 1);
  private readonly targetBalance = new Vector3(1, 1, 1);

  constructor(rooms: Room[], opts: { boxesIndoors?: boolean } = {}) {
    this.rooms = rooms;
    this.boxesIndoors = !!opts.boxesIndoors;
    this.outdoors = rooms.find((r) => r.outdoors) ?? null;
    const o = this.outdoors;
    const out = o ? o.exposure * lumaOf(o.rgb) : 1;
    libraryBakeTintOut.value.set(out, out, out);
    this.room = o;
    this.aim(o);
    this.snap();
  }

  /** The room an eye at p would adapt to (roomAt; the checks' room test). */
  at(p: Vector3, enclosed: boolean): Room | null {
    return roomAt(this.rooms, p, enclosed);
  }

  /**
   * Is p inside an interior room's box? With the whole-mill bake's rooms, main.ts counts that as indoors whatever
   * enclosed() says (the review, 5 Dec: at the chopping tub's start an open door let two of enclosed()'s eight rays
   * out, and the eye would have chased the outdoors' exposure, 1.24 against 3.9). Safe only while no box reaches outside
   * its room's walls: tools/room-boxes.mjs is the gate. Release 11's area boxes did (the shed's reached over the mill).
   */
  inRoom(p: Vector3): boolean {
    return this.boxesIndoors && this.rooms.some((r) => !r.outdoors && r.bounds.containsPoint(p));
  }

  /** A room's exposure by id (null: no such room). */
  exposureOf(id: string): number | null {
    return this.rooms.find((r) => r.id === id)?.exposure ?? null;
  }

  /**
   * Every few frames: the room the eye at p is in becomes the target; stepping back over a room's edge holds it a little.
   * A cut (a track's start, the free camera placed) never holds: the hold is for a walk through a doorway, and a jump that
   * lands within HOLD_M of the last room's box kept that room's exposure (the review, 5 Dec: kapperij's start is
   * 0.10 m outside runners-n's box, so after red-room it opened at 1.84 instead of ground-floor-rest's 3.9, 2.1x too
   * dark, and brightened once the camera moved).
   */
  update(p: Vector3, enclosed: boolean, cut = false): void {
    if (this.held) return;
    const next = roomAt(this.rooms, p, enclosed), cur = this.room;
    if (next === cur) return;
    if (!cut && enclosed && cur && !cur.outdoors && cur.bounds.clone().expandByScalar(HOLD_M).containsPoint(p)) return;
    this.room = next;
    this.aim(next);
  }

  /** Every frame: the exposure and the white balance ease towards the room's, each in log light with the same time. */
  tick(dt: number): void {
    if (this.held) return;
    const k = 1 - Math.exp(-Math.max(0, dt) / EYE_TAU);
    for (const [v, t] of [[libraryBakeTint.value, this.target], [whiteBalance.value, this.targetBalance]] as const) {
      if (v.distanceToSquared(t) < 1e-10) { v.copy(t); continue; }
      v.set(ease(v.x, t.x, k), ease(v.y, t.y, k), ease(v.z, t.z, k));
    }
  }

  /** Adapted at once (a cut: the first view, a jump to another track's start). */
  snap(): void {
    if (this.held) return;
    libraryBakeTint.value.copy(this.target);
    whiteBalance.value.copy(this.targetBalance);
  }

  /** The target exposure (the same in all three channels). */
  get targetTint(): Vector3 {
    return this.target;
  }

  /** The target white balance (unit luminance). */
  get targetWhiteBalance(): Vector3 {
    return this.targetBalance;
  }

  private aim(r: Room | null): void {
    const c = r?.rgb ?? [1, 1, 1], e = (r?.exposure ?? 1) * lumaOf(c);
    this.target.set(e, e, e);
    this.targetBalance.set(...chromaOf(c));
  }
}

/** One step of an exponential ease in log light (both positive). */
export function ease(v: number, t: number, k: number): number {
  if (v <= 0 || t <= 0) return v + (t - v) * k;
  return Math.exp(Math.log(v) + (Math.log(t) - Math.log(v)) * k);
}

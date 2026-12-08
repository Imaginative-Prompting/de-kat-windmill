// The exploded view's choreography (r13): which piece of the mill each triangle belongs to, and where each piece is at
// every amount `a` (0 closed, 1 open). Pure functions of their arguments (no clock, no state), in the model's frame
// (x east, y north, z up), so the app (explode.ts), the unit tests and the clash sampler (tools/explode/sample.mjs) all
// move the same things the same way. Every distance and window here was set against stills from the film's camera, the
// view check (tools/explode/view.mjs) and the sampler; change them here and run all three again.
//
// Open, it is one column of layers up the upright shaft's line, with the shell parted to both sides of it:
//   the cap's roof, opened like a shell off the brake wheel; the windshaft and brake wheel on the cap's frame with the
//   tail, the sails drawn forward off the shaft; the curb; the wallower, off the upright shaft's top; floor-3; floor-2;
//   the stone floor with the upright shaft, its lantern, lower wallower, the stone wheels and the cam wheel all still in
//   mesh, lifted off the spindles; and the ground floor with the spindles and runners, the kapperij drawn out along its
//   camshaft (which slides out of the cam wheel).
// The thatch and the walls with the stage open as two halves of eight petals and bays, left and right of the side the
// view is watched from, the petals leaning out. The shed slides apart and fades on the way; its wrap round the tower,
// which the stage's posts stand through, opens with the stage in the same eight sectors.

import { Matrix4, Vector3 } from "three";
import dims from "../../../blender/dimensions.json" with { type: "json" };

export type Vec3 = [number, number, number];

const D = dims.dims as unknown as Record<string, { value: unknown }>;
const num = (k: string) => D[k].value as number;
const RAD = Math.PI / 180;

/** The leaning octagon's rotation: flat i faces rot + 45 (i + 1) degrees, counter-clockwise from east (shell.py). */
const ROT = num("octagon.rotation_deg");
/** Compass bearings (from north, clockwise) as unit vectors in the model's plane. */
const compass = (deg: number): Vec3 => [Math.sin(deg * RAD), Math.cos(deg * RAD), 0];
const CAMSHAFT = compass(num("camshaft.bearing_deg"));
const SHED_LONG = compass(num("shed.long_axis_bearing_deg"));
const SHED_CROSS = compass(num("shed.long_axis_bearing_deg") - 90);

/** The outward direction of flat i. */
export function flatNormal(i: number): Vec3 {
  const a = (ROT + 45 * (i + 1)) * RAD;
  return [Math.cos(a), Math.sin(a), 0];
}

/** The flat whose 45 degree sector holds the point (x, y) (shell.py flat_of). */
export function flatOf(x: number, y: number): number {
  const a = Math.atan2(y, x) / RAD - ROT;
  return ((Math.floor(a / 45 - 0.5) % 8) + 8) % 8;
}

/**
 * The side the opened mill is watched from, degrees counter-clockwise from east (compass bearing 215): the film's camera
 * over the Zaan, which drifts from bearing 222 to 208. The shell's two halves part to this view's left and right, so
 * nothing of them stands before the machinery.
 */
export const VIEW_DEG = 235;
const VIEW_RIGHT: Vec3 = [Math.cos((VIEW_DEG + 90) * RAD), Math.sin((VIEW_DEG + 90) * RAD), 0];

/** Which half flat i goes with: 1 to the view's right, -1 to its left. */
export function sideOf(i: number): 1 | -1 {
  const n = flatNormal(i);
  return n[0] * VIEW_RIGHT[0] + n[1] * VIEW_RIGHT[1] > 0 ? 1 : -1;
}

/** The floor strip that leaves with the camshaft: between floor-1's two joists beside it, beyond the cam wheel. */
export const DRAWER = { fromM: 0.75, halfM: 1.2 };

export function inDrawer(x: number, y: number, halfM = DRAWER.halfM): boolean {
  const u = x * CAMSHAFT[0] + y * CAMSHAFT[1], v = -x * CAMSHAFT[1] + y * CAMSHAFT[0];
  return u > DRAWER.fromM && Math.abs(v) < halfM;
}

/**
 * The shed within this of the axis (a ring of eight flats, m) is pierced by the stage's posts and braces, so it can only
 * move as they do: with the stage's bays ("ring:i" goes where "wall:i" goes).
 */
export const SHED_INNER_M = 9;
const inShedRing = (x: number, y: number) => Array.from({ length: 8 }, (_, i) => flatNormal(i)).every((n) => x * n[0] + y * n[1] < SHED_INNER_M);

/** The kapperij: the camshaft and everything it works, drawn out of the mill as one. */
const KAPPERIJ = /^(camshaft|chisel-\d+|pestle-\d+|kapperij-frame|kapperij-ropes|stamperpotten|tub|tub-ratchet)$/;
/** What rides up with the stone floor: the wheels in mesh round the upright shaft, and what the floor carries. */
const ON_STONE_FLOOR = /^(upright-shaft|lantern|lower-wallower|cam-wheel|spoorbalk|stair-1-2|stone-wheel-[ns]|spindle-wrap-[ns])$/;
/** The cap's frame and what it carries: the windshaft with the brake wheel and its brake, the tail. */
const CAP_FRAME = /^(windshaft|brake-wheel|brake-blocks|brake-lever|cap-frame|tail|winding-wheel)$/;

/**
 * The roof opens from here to its front (m along the windshaft from the axis) and above its skirt (z), so the brake wheel
 * shows from the front. The back gable and the skirt, which the tail's braces pass, stay on the frame, and so does the
 * strip of the front under the windshaft's neck (no wider than halfM each side, below topZ).
 */
export const ROOF = { backM: -1.7, skirtZ: 17, neck: { fromM: 2.0, halfM: 1.0, topZ: 18.6 } };

/**
 * The cap turns, so its pieces are told apart in its own frame: positions of a piece of the cap (model metres, flat
 * x y z), turned about the axis from where the windshaft points now (`headingRad`, counter-clockwise from east) back to
 * rest, east.
 */
export function intoCapFrame(position: number[] | Float64Array, headingRad: number): void {
  const c = Math.cos(headingRad), s = Math.sin(headingRad);
  for (let i = 0; i < position.length; i += 3) {
    const x = position[i], y = position[i + 1];
    position[i] = c * x + s * y;
    position[i + 1] = c * y - s * x;
  }
}
const WALLS = /^(base|weeg|stage|stage-gate|stage-gate-se)$/;

/** The floors' standing height (the planks' tops), for what stands on them. */
const FLOORS = D["floors.z"].value as Record<string, number>;
const byHeight = (z: number) => (z < FLOORS["floor-1"] - 0.4 ? "stay" : z < FLOORS["floor-2"] - 0.45 ? "drive"
  : z < FLOORS["floor-3"] - 0.45 ? "floor-2" : "floor-3");

/** The yard's third millstone and the north stoop's tiles lie where stage posts pass: they fade first, where they lie. */
const IN_A_POSTS_WAY = [[-7.2, 1.7], [1.7, 6.3]];

/** Beyond this from the axis, under floor-2's planks, a thing is let into the tower's skin (m). */
const RIM_M = 3.9;

/** Which of the shed's four pieces: whichever of its own axes the point is furthest along. */
function shedPiece(x: number, y: number): string {
  const s = x * SHED_LONG[0] + y * SHED_LONG[1], w = x * SHED_CROSS[0] + y * SHED_CROSS[1];
  return Math.abs(s) >= Math.abs(w) ? (s > 0 ? "shed:s" : "shed:n") : w > 0 ? "shed:e" : "shed:w";
}

/**
 * The group a piece belongs to. `parts`: its part ids, its own first, then its ancestors'. `c`: where it is (an island's
 * centre, or a triangle's in a cut piece), model metres. "stay" never moves.
 */
export function assign(parts: readonly string[], c: Vec3): string {
  const [x, y, z] = c;
  const r = Math.hypot(x, y);
  const has = (id: string) => parts.includes(id);
  if (parts.some((p) => p === "sails" || /^sail-\d$/.test(p))) return "sails";
  // The frame's middle ribs carry the roof's boards: they open with them.
  if (has("cap-frame") && Math.abs(x) < 0.1 && Math.abs(y) > 0.8 && z > ROOF.skirtZ) return y > 0 ? "roof:l" : "roof:r";
  if (parts.some((p) => CAP_FRAME.test(p))) return "cap";
  // The roof: its two halves either side of the windshaft (x, y here are in the cap's own frame, intoCapFrame).
  if (has("cap")) {
    const neck = x > ROOF.neck.fromM && Math.abs(y) < ROOF.neck.halfM && z < ROOF.neck.topZ;
    return x > ROOF.backM && z > ROOF.skirtZ && !neck ? (y > 0 ? "roof:l" : "roof:r") : "cap";
  }
  if (has("curb")) return "curb";
  if (has("wallower")) return "wallower";
  // (the upper stair's end at the stage door, in a corner of the wall that no bay could pass, goes with the shed)
  if (has("stair-1-2") && r > RIM_M - 0.05 && z < FLOORS["floor-1"] + 0.9) return "shed:in";
  // The stone wheels, their wraps and the cam wheel go up with the floor; the shafts under them leave or stay.
  if (parts.some((p) => ON_STONE_FLOOR.test(p))) return "drive";
  if (parts.some((p) => KAPPERIJ.test(p))) return "chopper";
  // A spindle stays, but for its bearing at the floor it passes through.
  if (parts.some((p) => /^spindle-[ns]$/.test(p))) return z > FLOORS["floor-1"] - 0.07 && z < FLOORS["floor-1"] + 0.8 ? "drive" : "stay";
  if (has("floor-1")) return inDrawer(x, y) ? "chopper" : "drive";
  // What stands against the walls inside leaves with them.
  // (a barrel lid leaning on the next sector's boards goes with them)
  if (has("kapperij-barrels") && Math.hypot(x + 5.15, y + 0.3) < 0.35 && z > 1.8) return "wall:2";
  if ((has("ground-displays") || has("kapperij-barrels") || has("runner-plaque") || has("runner-rear-fence")) && r > RIM_M) return `wall:${flatOf(x, y)}`;
  if (has("drive-barrels") && r > 4 && z < FLOORS["floor-2"] - 0.1) return `wall:${flatOf(x, y)}`;
  // (what stands in the kapperij's way as it draws out dissolves with the Red Room's walls)
  if (has("ground-displays") && z > 0.7 && inDrawer(x, y)) return "red-room";
  // What stands on or hangs under the strip of floor by the camshaft leaves with it.
  if (has("runner-lamps")) return inDrawer(x, y, DRAWER.halfM + 0.25) ? "chopper" : "drive";
  if (has("drive-fence") || has("drive-barrels")) return z < FLOORS["floor-2"] - 0.45 && inDrawer(x, y) ? "chopper" : byHeight(z);
  // The rails at the head of the lower stair stand on the stone floor.
  // (the hatch rail on the stone floor ends in a corner of the wall: that end goes with the shed)
  if (has("stair-0-1")) return z <= FLOORS["floor-1"] ? "stay" : r > RIM_M ? "shed:in" : "drive";
  // floor-2's node also holds the stage door: its landing, hanging low among the stair's rails, rides with the stair; the
  // ends that reach out through the boarding and the wall, which no bay could pass, go with the shed.
  if (has("floor-2") && z < FLOORS["floor-2"] - 0.05) {
    if (r > RIM_M) return "shed:in";
    const at = Math.atan2(y, x) / RAD;
    if (z < FLOORS["floor-2"] - 0.6 || (r > 2.6 && at > 135 && at < 190 && z < FLOORS["floor-2"] - 0.4)) return "drive";
  }
  if (parts.some((p) => p === "floor-2" || /^wervelbalk-[ns]$/.test(p) || p === "ladder-2-3")) return "floor-2";
  if (parts.some((p) => p === "floor-3" || p === "ladder-3-cap")) return "floor-3";
  if (has("red-room")) return "red-room";
  if (has("thatch")) return `thatch:${flatOf(x, y)}`;
  if (parts.some((p) => WALLS.test(p))) {
    // The weeg's node also carries the yard and the shed's own fittings (ext-*: gutters, lamps, the stovepipe, the
    // finial); what lies on the ground stays, what is fixed to the shed leaves with it, and the tower's own boarding and
    // doors, under the thatch's hem, go with their petal.
    // The yard's own things by the shed: the drying shed's racks leave with it; the kiosk by the east door and the yard
    // fence beyond it stay.
    if (has("weeg") && x > -3 && x < 1.5 && y < -21 && z < 3) return "shed:dry";
    if (has("weeg") && z < 1.8 && ((x > 12.9 && y < -3 && y > -9) || x > 17)) return "stay";
    if (has("weeg") && r > SHED_INNER_M && z > 0.45) return shedPiece(x, y);
    if (has("weeg") && z < 6.2 && r > 5.4) return z > 0.8 ? `ring:${flatOf(x, y)}` : IN_A_POSTS_WAY.some(([u, v]) => Math.hypot(x - u, y - v) < 1.2) ? "shed:in" : "stay";
    // (what is on the stage, further out than the boarding, stays with the stage)
    if (has("weeg") && z > 6.9 && r < 5.2) return `thatch:${flatOf(x, y)}`;
    // Things hung in the middle of the tower (a lamp) go with the floor they are at.
    if (has("base") && r < 3.2) return byHeight(z);
    return `wall:${flatOf(x, y)}`;
  }
  if (has("shed")) return inShedRing(x, y) ? `ring:${flatOf(x, y)}` : shedPiece(x, y);
  // The drying shed stands before the ground floor from the water: it slides off with the shed's south end.
  if (has("drying-shed")) return "shed:dry";
  // Signs on the walls go with the wall; those inside, with the floor they are on.
  if (has("mill-signage")) return r > 3.9 ? (z > FLOORS["floor-2"] + 0.2 ? `thatch:${flatOf(x, y)}` : `wall:${flatOf(x, y)}`) : byHeight(z);
  return "stay";
}

/** A cut plane: the points p with p·n = d, in the model's frame. */
export interface Cut { n: Vec3; d: number }

const SECTOR_CUTS: Cut[] = [0, 1, 2, 3].map((k) => { const a = (ROT + 22.5 + 45 * k) * RAD; return { n: [-Math.sin(a), Math.cos(a), 0], d: 0 }; });
const ACROSS: Vec3 = [-CAMSHAFT[1], CAMSHAFT[0], 0];
const DRAWER_CUTS: Cut[] = [{ n: CAMSHAFT, d: DRAWER.fromM }, { n: ACROSS, d: DRAWER.halfM }, { n: ACROSS, d: -DRAWER.halfM }];
const diag = (sign: number): Cut => ({ n: [(SHED_LONG[0] + sign * SHED_CROSS[0]) * Math.SQRT1_2, (SHED_LONG[1] + sign * SHED_CROSS[1]) * Math.SQRT1_2, 0], d: 0 });
const SHED_CUTS: Cut[] = [diag(1), diag(-1), ...Array.from({ length: 8 }, (_, i) => ({ n: flatNormal(i), d: SHED_INNER_M }))];

/**
 * The shed's quarters and sectors part along planes: a small piece left whole across one would be driven into its
 * neighbour, so every piece of the shed, and of what hangs on its partitions, is cut, not only the big ones.
 */
export const cutsSmallPieces = (parts: readonly string[]): boolean => parts.includes("shed") || parts.includes("ground-displays");

/**
 * Where a part's big connected pieces (a thatch skin, a floorboard, the stage's ring) are cut before they are shared out
 * among groups. None: the part's pieces go whole.
 */
export function cutsFor(parts: readonly string[]): Cut[] {
  if (parts[0] === "cap") {
    const { fromM, halfM, topZ } = ROOF.neck;
    return [
      { n: [0, 1, 0], d: 0 }, { n: [0, 1, 0], d: halfM }, { n: [0, 1, 0], d: -halfM },
      { n: [1, 0, 0], d: ROOF.backM }, { n: [1, 0, 0], d: fromM },
      { n: [0, 0, 1], d: ROOF.skirtZ }, { n: [0, 0, 1], d: topZ },
    ];
  }
  if (parts.includes("floor-1")) return DRAWER_CUTS;
  if (parts.includes("shed")) return [...SHED_CUTS, ...SECTOR_CUTS];
  if (parts.includes("floor-2") || parts.includes("stair-0-1")) return Array.from({ length: 8 }, (_, i) => ({ n: flatNormal(i), d: RIM_M }));
  // What hangs on the shed's partitions parts where they do.
  if (parts.includes("ground-displays")) return SECTOR_CUTS;
  // The weeg's node carries the shed's gutters too: cut where the shed is.
  if (parts.includes("weeg")) return [...SECTOR_CUTS, ...SHED_CUTS.slice(0, 2)];
  if (parts.some((p) => p === "thatch" || WALLS.test(p))) return SECTOR_CUTS;
  return [];
}

// ── Where each group is ────────────────────────────────────────────────────────────────────────

const clamp01 = (t: number) => (t < 0 ? 0 : t > 1 ? 1 : t);
/** Smooth start and stop (quintic: no kink in speed or acceleration at either end). */
export const smooth = (t: number) => { const x = clamp01(t); return x * x * x * (x * (x * 6 - 15) + 10); };
/** Arrives a little past and settles back: the cap and the sails land at the top with a small give. */
export const settle = (t: number, over = 0.9) => { const x = clamp01(t) - 1; return 1 + (over + 1) * x * x * x + over * x * x; };
/** Progress through the window [from, to] of `a`. */
export const through = (a: number, from: number, to: number) => clamp01((a - from) / (to - from));

/** What the choreography needs to know of the machine's pose: where the windshaft points (out through the nose). */
export interface Pose { windshaft: Vec3 }

const add = (a: Vec3, b: Vec3, k: number): Vec3 => [a[0] + b[0] * k, a[1] + b[1] * k, a[2] + b[2] * k];
const UP: Vec3 = [0, 0, 1];
/** Level, square to the heading: to its left. */
const leftOf = (v: Vec3): Vec3 => { const n = Math.hypot(v[0], v[1]) || 1; return [-v[1] / n, v[0] / n, 0]; };

/** The distances (m), tilts (degrees) and windows (of `a`) of every move. */
export const MOVES = {
  // The column, top down. Each layer leaves before and goes further than the one under it, so none meets another.
  roof: { up: 0.22, open: 62, from: 0.3, to: 0.66, hingeM: 2.96, hingeZ: ROOF.skirtZ }, // each half swings out on its lower edge
  cap: { up: 12.4, from: 0, to: 0.5 },
  sails: { out: 5, from: 0, to: 0.38 },
  curb: { up: 9.5 }, // with the cap's window
  wallower: { up: 7.5, from: 0.06, to: 0.6 },
  floor3: { up: 8.5, from: 0.2, to: 0.85 },
  floor2: { up: 5.5, from: 0.24, to: 0.92 },
  // The shell: up off the stage, out clear of the floors, then aside, the thatch petals leaning out like a flower's.
  thatch: { step: 0.9, stepFrom: 0.07, stepTo: 0.2, up: 3.02, upFrom: 0.11, upTo: 0.32, side: 8, from: 0.34, to: 0.72, tilt: 25, tiltFrom: 0.32, tiltTo: 0.66 },
  wall: { step: 0.9, stepFrom: 0.07, stepTo: 0.2, up: 1.9, upFrom: 0.18, upTo: 0.36, side: 8, from: 0.34, to: 0.72 },
  // Then the kapperij draws out, and the stone floor rises: the camshaft has slid out of the cam wheel's hub.
  chopper: { out: 2.8, from: 0.5, to: 0.72 },
  drive: { up: 2.5, from: 0.68, to: 1 },
  // The film's shot list: the shed slides about 6 m along its long side and is gone by 0.35, solid while it sets off.
  shed: { out: 6, from: 0, to: 0.35, up: 3.6, upFrom: 0, upTo: 0.18, fadeFrom: 0.17, fadeTo: 0.35 },
  // The few ends that reach into the wall's corners (no bay could pass them): gone before the walls step out (0.07).
  shedInner: { fadeFrom: 0, fadeTo: 0.068 },
  // (gone as the shed starts to fade: both see-through at once would be over the phone's draws)
  redRoom: { fadeFrom: 0, fadeTo: 0.17 },
  light: { from: 0, to: 0.4 },
};

/** Where a group is at amount `a`: its shift from rest, in the model's frame. */
export function offsetOf(group: string, a: number, pose: Pose): Vec3 {
  const M = MOVES;
  if (a <= 0 || group === "stay" || group === "red-room" || group === "shed:in") return [0, 0, 0];
  const [kind, tag] = group.split(":");
  const ease = (from: number, to: number) => smooth(through(a, from, to));
  const rise = (m: { up: number; from: number; to: number }): Vec3 => [0, 0, m.up * ease(m.from, m.to)];
  // The cap leaves gently, arrives a little past and settles back.
  const lift = () => { const t = through(a, M.cap.from, M.cap.to); return settle(t * t * (3 - 2 * t), 0.25); };
  /** A thatch petal or a wall bay: out along its own face, aside with its half, and up. */
  const half = (i: number, m: { step: number; stepFrom: number; stepTo: number; up: number; upFrom: number; upTo: number; side: number; from: number; to: number }): Vec3 => {
    const out = add([0, 0, 0], flatNormal(i), m.step * ease(m.stepFrom, m.stepTo));
    return add(add(out, VIEW_RIGHT, sideOf(i) * m.side * ease(m.from, m.to)), UP, m.up * ease(m.upFrom, m.upTo));
  };
  switch (kind) {
    case "roof": // up off the skirt a little, then its two halves swing open (placeOf)
      return [0, 0, M.cap.up * lift() + M.roof.up * ease(M.roof.from - 0.06, M.roof.from + 0.06)];
    case "cap": return [0, 0, M.cap.up * lift()];
    case "sails": return add(offsetOf("cap", a, pose), pose.windshaft, M.sails.out * ease(M.sails.from, M.sails.to));
    case "curb": return [0, 0, M.curb.up * ease(M.cap.from, M.cap.to)];
    case "wallower": return rise(M.wallower);
    case "floor-3": return rise(M.floor3);
    case "floor-2": return rise(M.floor2);
    case "drive": return rise(M.drive);
    case "chopper": return add([0, 0, 0], CAMSHAFT, M.chopper.out * ease(M.chopper.from, M.chopper.to));
    case "thatch": return half(Number(tag), M.thatch);
    case "wall": case "ring": return half(Number(tag), M.wall);
    case "shed": {
      const dir: Vec3 = tag === "s" || tag === "dry" ? SHED_LONG : tag === "n" ? [-SHED_LONG[0], -SHED_LONG[1], 0]
        : tag === "e" ? SHED_CROSS : [-SHED_CROSS[0], -SHED_CROSS[1], 0];
      return add(add([0, 0, 0], dir, M.shed.out * ease(M.shed.from, M.shed.to)), UP, M.shed.up * ease(M.shed.upFrom, M.shed.upTo));
    }
    default: throw new Error(`explode: no such group "${group}"`);
  }
}

/** The foot of flat i's thatch, where its petal hinges. */
const THATCH_FOOT = { r: 4.9, z: 7.1 };

const hinge = new Vector3(), axis = new Vector3(), turn = new Matrix4(), step = new Matrix4();

/** `out` with a turn of `angle` about the line through `hinge` along `axis` (three's frame) before it. */
const swing = (out: Matrix4, angle: number) => out
  .multiply(step.makeTranslation(hinge.x, hinge.y, hinge.z))
  .multiply(turn.makeRotationAxis(axis, angle))
  .multiply(step.makeTranslation(-hinge.x, -hinge.y, -hinge.z));

/**
 * Where a group is at amount `a`, as a matrix in three's frame (y up: the model's (x, y, z) is (x, z, -y)): its shift,
 * and its swing: a thatch petal leaning out from its foot, half the cap's roof opening on its lower edge.
 */
export function placeOf(group: string, a: number, pose: Pose, out = new Matrix4()): Matrix4 {
  const [x, y, z] = offsetOf(group, a, pose);
  out.makeTranslation(x, z, -y);
  if (a <= 0) return out;
  if (group.startsWith("thatch:")) {
    const n = flatNormal(Number(group.slice(7)));
    hinge.set(n[0] * THATCH_FOOT.r, THATCH_FOOT.z, -n[1] * THATCH_FOOT.r);
    axis.set(-n[1], 0, -n[0]); // the flat's tangent: turning about it takes the top outward
    swing(out, MOVES.thatch.tilt * RAD * smooth(through(a, MOVES.thatch.tiltFrom, MOVES.thatch.tiltTo)));
  } else if (group.startsWith("roof:")) {
    const m = MOVES.roof, side = group === "roof:l" ? 1 : -1, left = leftOf(pose.windshaft), ahead = leftOf(left);
    hinge.set(left[0] * side * m.hingeM, m.hingeZ, -left[1] * side * m.hingeM);
    axis.set(-ahead[0], 0, ahead[1]); // along the windshaft, forward
    swing(out, -side * m.open * RAD * smooth(through(a, m.from, m.to)));
  }
  return out;
}

/** The key a group fades under ("" for one that stays solid): pieces that fade are drawn apart from those that don't. */
export function fadeKey(group: string): "" | "shed" | "shed-inner" | "red-room" {
  return group === "shed:in" ? "shed-inner" : /^(shed|ring):/.test(group) ? "shed" : group === "red-room" ? "red-room" : "";
}

/** What can fade, the last to go first ("" never does): what is still there stays one stretch of a piece's triangles. */
export const FADES = ["", "shed", "red-room", "shed-inner"] as const;

/** A stretch of a piece's triangles shown and faded together; `slot`: its fade's see-through material (0, none). */
export interface Run { fade: string; slot: number; start: number; count: number }
export interface Draw { start: number; count: number; materialIndex: number }

/**
 * A piece's draws at `a`, neighbouring stretches that look the same drawn as one (a phone has 150 draws). What is still
 * wholly there is drawn solid with the rest (material 0), unless it is see-through of itself (glass), which wears its
 * fading copy from the first. What has gone, or isn't shown, isn't drawn.
 */
export function drawsOf(runs: readonly Run[], a: number, glass: boolean, shown: (index: number) => boolean = () => true): Draw[] {
  const draws: Draw[] = [];
  runs.forEach((run, i) => {
    const solid = run.fade ? opacityOf(run.fade, a) : 1;
    if (solid <= 0.004 || !shown(i)) return;
    const materialIndex = solid >= 1 && !glass ? 0 : run.slot;
    const last = draws[draws.length - 1];
    if (last && last.materialIndex === materialIndex && last.start + last.count === run.start) last.count += run.count;
    else draws.push({ start: run.start, count: run.count, materialIndex });
  });
  return draws;
}

/** How solid a fading group is at `a` (1 solid, 0 gone). */
export function opacityOf(key: string, a: number): number {
  const m = key === "shed" ? MOVES.shed : key === "shed-inner" ? MOVES.shedInner : key === "red-room" ? MOVES.redRoom : null;
  return m ? 1 - smooth(through(a, m.fadeFrom, m.fadeTo)) : 1;
}

/** How far the baked light has given way to the live sky and sun at `a` (library-shader.ts uExplodeLight). */
export function lightFade(a: number): number {
  return smooth(through(a, MOVES.light.from, MOVES.light.to));
}

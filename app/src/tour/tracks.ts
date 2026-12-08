// The designated camera tracks (design note, 30 Nov; docs/contract.md), built on the model's anchors and parts
// in world coordinates at rest, so the same code fits the stand-in and every export of the GLB. Tracks marked
// `frame: "cap"` turn with the cap (the stage arc keeps behind the sails, the tail, the cap's interior).
//
// Where a track runs among the machinery, a fitter places each control point: it searches radius and height for the
// nearest spot with room round it (a body's width on the floors, less in the special tracks), turns a ring that can't
// close into its longest clear arc, smooths it, and checks it again. `node src/tour/trackmap.ts` draws the result on a
// clearance map; tools/check.mjs measures it in the browser.

import { Box3, CatmullRomCurve3, Quaternion, Raycaster, Vector3 } from "three";
import type { Mesh, Object3D } from "three";
import { runnerRooms, type Mill } from "../model/mill.ts";
export { runnerRooms } from "../model/mill.ts";
import type { Track, V3 } from "./types.ts";
import { nearReach } from "./tour-camera.ts";

const DEG = Math.PI / 180;
const EYE = 1.65;
/**
 * The tracks that thread the gears: a 3 cm near plane (not the usual 5 cm), and room for its box at their widest view
 * (about 8 cm) plus a margin, so nothing ever cuts the near plane. The clash gate checks it (tools/clash).
 */
const GEAR_NEAR = 0.03;
const NEAR_BOX = 0.11;
/** shaft-up's field of view (its widest sets the room its spiral is fitted with). */
const SHAFT_FOV: [number, number] = [50, 86];

export interface TrackBuildOptions {
  /** Is there at least `need` metres of room round p? (the probe; without it the designed points are used as they are) */
  room?: (p: Vector3, need: number) => boolean;
  /** Can an eye at `eye` see `at` (with the subject's radius)? Used to start a track where its subject is in view. */
  sees?: (eye: Vector3, at: Vector3, subjectRadius: number) => boolean;
  /** The first surface the eye meets along dir (through glass), or Infinity: how much of a start frame is close by. */
  hit?: (p: Vector3, dir: Vector3, far: number) => number;
}

/**
 * How far a runner pair reaches from a point on its spindle's axis over a whole turn: the farthest any of its runners'
 * vertices gets (the runners roll round the axis, so a vertex sweeps a circle about it). A shot of the pair counts the
 * runners themselves as the subject: a rolling runner in front of the target is the subject, not something in the way
 * (30 Nov: with a fixed 1.4 m, the near runner's face, 1.38 m out at some phases, read as hiding it).
 */
export function pairReach(mill: Mill, pair: "n" | "s", at: Vector3): number {
  let reach = 0;
  const v = new Vector3();
  for (const id of [`runner-${pair}-1`, `runner-${pair}-2`]) {
    mill.parts.get(id)?.traverse((o) => {
      const m = o as Mesh;
      if (!m.isMesh) return;
      const pos = m.geometry.attributes.position;
      m.updateWorldMatrix(true, false);
      for (let i = 0; i < pos.count; i++) {
        v.fromBufferAttribute(pos, i).applyMatrix4(m.matrixWorld);
        reach = Math.max(reach, Math.hypot(Math.hypot(v.x - at.x, v.z - at.z), v.y - at.y));
      }
    });
  }
  return reach > 0 ? +(reach + 0.05).toFixed(3) : 1.4;
}

export function buildTracks(mill: Mill, opts: TrackBuildOptions = {}): Track[] {
  mill.root.updateMatrixWorld(true);
  const A = (name: string, fallback: V3): Vector3 => {
    const a = mill.anchors.get(name);
    return a ? a.getWorldPosition(new Vector3()) : new Vector3(...fallback);
  };
  const rooms = runnerRooms(mill);
  const ground = A("ground-floor", [0, 0, 0]);
  const drive = A("drive-floor", [0, 3.4, 0]);
  const stage = A("stage-floor", [0, 7.1, 0]);
  const door = A("stage-door", [-1.9, 7.1, 5.1]);
  const capC = A("cap-centre", [0, 18, 0]);
  const open = A(`runners-${rooms.open}`, [0, 0.25, -1.9]);
  const red = A(`runners-${rooms.red}`, [0, 0.25, 1.9]);
  const kap = A("kapperij", [-4, 0.85, -0.3]);
  const ww = A("winding-wheel", [-8.8, 8.1, 0]);
  const meshTop = A("mesh-brake-wallower", [0.71, 17.15, 0]);
  const meshStone = A("mesh-lantern-stone", [0, 5.75, -0.3]);
  const water = A("view-water", [-29, 1.7, 22]);
  const dyke = A("view-dyke", [33, 1.7, -8]);
  const axis = new Vector3(0, 0, 0); // the octagon's axis (origin, contract)
  // Floor tops above the drive floor (the shaft passes up through their openings).
  const floorTops = [...mill.parts].filter(([id]) => /^floor-\d+$/.test(id)).map(([, n]) => new Box3().setFromObject(n).max.y).filter((y) => y > drive.y + 1);
  const fit = new Fitter(opts.room);
  // Inside the base's walls: within the octagon's inscribed circle (from its bounds), less a wall and a body's room.
  const baseBox = mill.parts.get("base") ? new Box3().setFromObject(mill.parts.get("base")!) : null;
  const baseInR = baseBox ? Math.cos(Math.PI / 8) * Math.min(baseBox.max.x - baseBox.min.x, baseBox.max.z - baseBox.min.z) / 2 - 0.45 : Infinity;
  const inBase = (p: Vector3) => horiz(p, axis) < baseInR;
  // The Red Room's bed top, 32 points: what its outside track must see through the windows, and where it starts.
  const redBed: Vector3[] = [];
  for (let i = 0; i < 8; i++) for (const r of [0.45, 0.7, 0.95, 1.15]) redBed.push(at(red, r, (i / 8) * 2 * Math.PI, ground.y + 0.82));
  // Outside the Red Room, at its viewing windows (the review, 1 Dec): where visitors stand and it was filmed (rr_t11.5:
  // 0.5 m off the hall wall, eye 1.79 m). Every spot is inside the base with 0.3 m of room; it starts and ends seeing at
  // least 6 of the bed's 32 points through a window, and walks at most 1.2 m blind (round the corner post).
  // Release 9 (the review, 1 Dec): the Red Room's south face and the open pair close a narrow machinery gap (two barrels
  // stand in it) that nobody walks: none of the 1,877 IMG_2053 cameras enter it. So no spot on that side; the path starts
  // at the gap's east mouth, where the camera looked in (gf-2053-rr-corridor, the frame 596: Blender (1.870, 0.077, 1.564), yaw
  // 259.05°, pitch -7.86°; anchor:view-red-room-mouth when the model carries it), and goes on round to the green window.
  const mouthAt = mill.anchors.get("view-red-room-mouth")?.getWorldPosition(new Vector3()) ?? new Vector3(1.8695, ground.y + 1.5639, -0.0766);
  const MOUTH_YAW = 259.05 * DEG, MOUTH_PITCH = -7.86 * DEG;
  const mouthLook = mouthAt.clone().add(new Vector3(Math.sin(MOUTH_YAW) * Math.cos(MOUTH_PITCH), Math.sin(MOUTH_PITCH), -Math.cos(MOUTH_YAW) * Math.cos(MOUTH_PITCH)).multiplyScalar(3));
  const redOutside = fit.outsideTrack({
    room: mill.parts.get("red-room"), centre: red, facing: red.clone().sub(axis), measureY: ground.y + 0.7,
    standOff: [0.35, 0.55, 0.9], y: [ground.y + 1.6, ground.y + 1.75, ground.y + 1.9], need: 0.3, inside: inBase,
    sees: opts.sees ? (eye) => redBed.filter((p) => opts.sees!(eye, p, 0.05)).length : undefined, minSeen: 6, maxBlind: 1.2, step: 0.25,
    away: open.clone().sub(red).setY(0).normalize(), lead: { at: mouthAt, look: mouthLook },
  });
  const redPairLook: V3 = [red.x, red.y + 0.45, red.z];
  // The look-in alone (release 9's freeze candidate, e0733238): when the stance can't join the outside path (the material library's
  // east displays fill the strip along the green window at eye height), a short dolly up to the stance at the gap's mouth,
  // looking where the camera did; each step keeps a visitor's room. The outside path comes back by itself when it can join.
  const MOUTH_FWD = new Vector3(Math.sin(MOUTH_YAW), 0, -Math.cos(MOUTH_YAW));
  const mouthDolly = redOutside.lead === undefined && fit.roomAt(mouthAt) >= 0.3
    ? [0.6, 0.3, 0].map((k) => mouthAt.clone().addScaledVector(MOUTH_FWD, -k)).filter((p) => fit.roomAt(p) >= 0.3).map(v3)
    : null;
  const redLookIn = mouthDolly && mouthDolly.length >= 2 ? mouthDolly : null;
  const redLook = redOutside.lead === undefined || redOutside.points.length < 3
    ? { mode: "target" as const, target: redPairLook }
    : (() => {
      // The look down the gap at the mouth, turning to the pair by the next point (u by arc length, as the tour runs).
      const pts = redOutside.points.map((p) => new Vector3(...p));
      const lens = pts.slice(1).map((p, i) => p.distanceTo(pts[i])), L = lens.reduce((a, x) => a + x, 0);
      const uNext = redOutside.lead === 0 ? lens[0] / L : 1 - lens[lens.length - 1] / L;
      const mouthU = redOutside.lead === 0 ? 0 : 1;
      const ts = [{ u: mouthU, p: v3(mouthLook) }, { u: uNext, p: redPairLook }].sort((a, b) => a.u - b.u);
      return { mode: "target" as const, target: redPairLook, targets: ts };
    })();
  const openRing = fit.ringTrack({ centre: open, n: 28, start: -90 * DEG, r: [1.85, 2.5, 3.2], y: [ground.y + 1.8, ground.y + 2.05, ground.y + 2.3], room: 0.4, inRoom: inBase });
  const barrier = mill.parts.get("runner-barrier") ? new Box3().setFromObject(mill.parts.get("runner-barrier")!).getCenter(new Vector3()) : null;
  // A path's start stays off its ends (a drag must be able to travel both ways).
  const openStart = barrier ? (openRing.kind === "path" ? Math.min(0.8, Math.max(0.2, nearestU(openRing.points, openRing.kind, barrier))) : nearestU(openRing.points, openRing.kind, barrier)) : 0.5;
  const underSide = (deg: number) => fit.arcTrack({
    centre: meshStone, from: angleOf(axis, meshStone) + deg * DEG - 50 * DEG, to: angleOf(axis, meshStone) + deg * DEG + 50 * DEG, n: 11,
    r: [0.3, 0.6, 1.1], y: [meshStone.y - 0.7, meshStone.y - 0.35, meshStone.y - 0.15], room: 0.08,
  });
  // The original side when it fits as well; the other when it fits more of the arc.
  const underStone = (() => { const a = underSide(90), b = underSide(-90); return b.points.length > a.points.length ? b : a; })();

  // The sails' bearing at rest (cap frame): the stage arc and the tail track are laid out from it.
  const sails = mill.parts.get("sails")?.getWorldPosition(new Vector3());
  const sailsAt = sails ? Math.atan2(-sails.z, sails.x) : 0;
  // Body (thatch) radius at eye height on the stage, measured if we can (looking in from outside, side-on to the sails).
  const stageEye = stage.y + EYE;
  const bodyR = fit.surfaceFrom(axis.clone().setY(stageEye), sailsAt + Math.PI / 2, 12) ?? horiz(door, axis);
  const deckR = Math.min(bodyR + 3.0, Math.max(bodyR + 1.4, horiz(ww, axis)));
  const ringR = (bodyR + deckR) / 2;

  // The chisels stand in a row along the camshaft: look at the row side-on, from whichever side has more room.
  const cam = mill.parts.get("camshaft");
  const camAxis = cam ? new Vector3(0, 1, 0).applyQuaternion(cam.getWorldQuaternion(new Quaternion())).setY(0).normalize() : new Vector3(1, 0, 0);
  const side = new Vector3(-camAxis.z, 0, camAxis.x).normalize();
  const sideRoom = (s: Vector3) => fit.roomAt(kap.clone().addScaledVector(s, 1.9).setY(ground.y + EYE));
  const kapSide = sideRoom(side.clone().negate()) > sideRoom(side) ? side.clone().negate() : side;
  const kapAt = angleOf(kap.clone().add(kapSide), kap);

  // Reworked ground-floor tracks (release 13, camera-rules.md shot cards in review/ux/ground-floor-shot-cards.md;
  // verified on release 11's Datum-A heights: ground.y=+0.50, floor 1=5.29, shed ceilings ~3.16; floor 1 is 5.22 since
  // 7 Dec, far above these paths). Each custom path is
  // anchored to ground.y and validated along its full spline against opts.room before use, falling back cleanly to the
  // procedural fitter if run on a synthetic stand-in geometry.
  const splineClear = (pts: V3[], need: number): boolean => {
    if (!opts.room) return true;
    const curve = new CatmullRomCurve3(pts.map((p) => new Vector3(...p)), false, "centripetal");
    for (let i = 0; i <= 32; i++) if (!opts.room(curve.getPointAt(i / 32), need)) return false;
    return true;
  };
  const openDesigned: V3[] = [
    [-1.68, ground.y + 1.28, 2.25], // WP1: low-angle west aisle hero shot
    [-1.62, ground.y + 1.46, 3.05], // foreground barrier-post parallax arc
    [-1.55, ground.y + 1.56, 3.62], // WP2 (START): eye-level SW visitor-hall wide (3.0 m back, both stones breathe)
    [-0.35, ground.y + 1.72, 3.70], // south aisle: truck east, rising, the pair turning past the lens
    [0.85, ground.y + 1.88, 3.70],
    [1.95, ground.y + 2.02, 3.70],
    // WP3 (release 13 re-fit on 6fc20559): elevated SE corner, 3/4 onto the pair with the chalk bed open beneath both
    // stones and the curb in the lower third, −20.5° (≤ 25°), 3.0 m from the bed, phased clearance 0.51 m. The R11 WP3
    // at (0.65, 3.60) looked square into the resting south runner's face at −26° (review/release-r13/integrate/shots-wp3*).
    [2.90, ground.y + 2.15, 3.62],
  ];
  const openUseDesigned = rooms.open === "s" && splineClear(openDesigned, 0.34);
  const redDesigned: V3[] = [
    [2.80, ground.y + 1.50, -1.25], // WP1: wide hall glow & green-circles window
    [2.45, ground.y + 1.66, -1.60], // WP2 (START): clean twin-pane framing of ochre pair
    [1.92, ground.y + 1.88, -2.02], // WP3: close glass push-in onto ochre bed & sweeps
  ];
  const redUseDesigned = rooms.red === "n" && splineClear(redDesigned, 0.38);
  const kapDesigned: V3[] = [
    [-3.45, ground.y + 1.15, 2.10], // WP1: low-angle vertical chisel & hoist-rope rise
    [-2.85, ground.y + 1.38, 2.40], // smooth rising arc
    [-2.35, ground.y + 1.54, 2.45], // WP2 (START): 3/4 full machine + chipping mortars
    [-1.82, ground.y + 1.90, 2.08], // WP3: elevated reveal into tub mouth, blades & ratchet
  ];
  const kapUseDesigned = splineClear(kapDesigned, 0.38);

  // Top Air Orbit (release 13 must-have; shot card review/views/top-air-orbit-shot-card.md):
  // Elliptical 360° aerial loop in cap frame around the thatched cap, 21.8 m sweeping sails and tail, combining a 6 m
  // vertical altitude wave (low bow hero rise -> high rear cap/Zaan panorama) with >= 3.5 m clearance to sails & tail.
  const sailsBox = mill.parts.get("sails") ? new Box3().setFromObject(mill.parts.get("sails")!) : null;
  const sailSpanHalf = sailsBox ? Math.max((sailsBox.max.y - sailsBox.min.y) / 2, (sailsBox.max.z - sailsBox.min.z) / 2, 10.9) : 10.9;
  const airR0 = Math.max(sailSpanHalf + 3.6, 14.5);
  const airStartPhi = sailsAt - 0.45; // WP1 starboard bow low-rise
  const airPts: V3[] = Array.from({ length: 24 }, (_, i) => {
    const t = (i / 24) * 2 * Math.PI;
    const phi = airStartPhi + t;
    const r = airR0 + 1.6 * Math.cos(phi - sailsAt);
    const y = capC.y + 1.2 - 3.0 * Math.cos(t);
    return v3(at(axis, r, phi, y));
  });
  const airBowAim: V3 = [round(axis.x + 1.6 * Math.cos(sailsAt)), round(capC.y + 0.35), round(axis.z - 1.6 * Math.sin(sailsAt))];
  const airMidAim: V3 = [round(axis.x + 1.0 * Math.cos(sailsAt)), round(capC.y - 0.25), round(axis.z - 1.0 * Math.sin(sailsAt))];
  const airRearAim: V3 = [round(axis.x + 0.5 * Math.cos(sailsAt)), round(capC.y - 1.1), round(axis.z - 0.5 * Math.sin(sailsAt))];

  const tracks: Track[] = [
    {
      id: "water", section: "outside", label: "Across the water", kind: "path",
      blurb: "The whole mill from across the Zaan, as in the photo",
      points: arc(axis, 75, angleOf(water, axis), 10, 9, water.y),
      look: { mode: "target", target: [axis.x, capC.y * 0.6, axis.z] },
      yawLimit: 40, pitchLimit: 22, fov: [14, 46], fovDefault: 30, driftSpeed: 0.7, start: 0.5, portrait: "height",
      hotspot: v3(water),
    },
    {
      id: "dyke", section: "outside", label: "From the dyke", kind: "path",
      blurb: "The land side: the stage on its posts, the tail, the sheds",
      points: arc(axis, 48, angleOf(dyke, axis), 12, 9, dyke.y),
      look: { mode: "target", target: [axis.x, capC.y * 0.6, axis.z] },
      yawLimit: 40, pitchLimit: 22, fov: [16, 52], fovDefault: 36, driftSpeed: 0.6, start: 0.5, portrait: "height",
      hotspot: v3(dyke),
    },
    {
      id: "stage-ring", section: "stage", label: "Round the stage", kind: "path", frame: "cap",
      blurb: "Walk the stage behind the sails: the thatch, the tail, the view",
      ...fit.arcTrack({
        centre: axis, from: sailsAt + 62 * DEG, to: sailsAt + 298 * DEG, n: 22,
        r: [bodyR + 0.6, ringR, deckR - 0.3], y: [stageEye - 0.15, stageEye, stageEye + 0.2], room: 0.45,
      }),
      look: { mode: "orbit-centre", centre: [axis.x, 0, axis.z], pitch: 8, yaw: -56 },
      yawLimit: 160, pitchLimit: 55, fov: [35, 74], fovDefault: 66, driftSpeed: 0.35, start: 0.5,
      hotspot: v3(door),
    },
    {
      id: "tail", section: "stage", label: "Under the tail", kind: "path", frame: "cap",
      blurb: "The winding wheel, the tail and its struts, up to the cap",
      // Beside the tail, not under it: the winding wheel side-on, the tail and struts rising behind it to the cap.
      ...fit.arcTrack({
        centre: axis, from: angleOf(ww, axis) - 36 * DEG, to: angleOf(ww, axis) - 10 * DEG, n: 8,
        r: [bodyR + 0.6, horiz(ww, axis) - 0.6, deckR - 0.2], y: [stageEye - 0.15, stageEye, stageEye + 0.2], room: 0.4,
      }),
      look: { mode: "target", target: v3(ww.clone().lerp(capC, 0.08)) }, subjectRadius: 1.3,
      yawLimit: 70, pitchLimit: 35, fov: [38, 76], fovDefault: 68, driftSpeed: 0.3, start: 0.5,
      hotspot: v3(ww),
    },
    {
      id: "runners-open", section: "ground-floor", label: "Round the chalk runners",
      blurb: "The open pair of edge runners, rolling round their bed",
      // Reworked ground-floor track (release 13, camera-rules.md): low-angle west aisle → balanced eye-level SW
      // visitor-hall wide (START) → elevated SE bed & sweeps reveal; capped portrait FOV (78°) eliminates 100° fisheye.
      ...(openUseDesigned ? { kind: "path" as const, points: openDesigned } : openRing),
      start: openUseDesigned ? uAtPoint(openDesigned, "path", 2) : openStart,
      look: openUseDesigned
        ? {
          mode: "target",
          target: [open.x - 0.04, ground.y + 1.38, open.z],
          targets: [
            { u: 0, p: [open.x - 0.05, ground.y + 1.52, open.z] },
            { u: uAtPoint(openDesigned, "path", 2), p: [open.x - 0.04, ground.y + 1.38, open.z] },
            { u: 1, p: [open.x + 0.16, ground.y + 1.10, open.z + 0.04] },
          ],
        }
        : { mode: "target", target: [open.x, open.y + 0.45, open.z] },
      subjectRadius: pairReach(mill, rooms.open, new Vector3(open.x, open.y + 0.45, open.z)),
      yawLimit: 85, pitchLimit: 42, fov: [36, 74], fovDefault: 64, portraitFovMax: 84, driftSpeed: 0.22,
    },
    {
      id: "red-room", section: "ground-floor", label: "The Red Room",
      blurb: "Along its windows, looking in at the closed room's pair",
      // Reworked ground-floor track (release 13, camera-rules.md): eliminates the blind corner-wall start; wide hall
      // glow → framed twin-pane START → intimate close glass push-in with crisp 68° max portrait FOV.
      kind: "path",
      points: redUseDesigned ? redDesigned : (redLookIn ?? redOutside.points),
      start: redUseDesigned ? uAtPoint(redDesigned, "path", 1) : (redLookIn ? 1 : redOutside.lead !== undefined ? redOutside.lead / (redOutside.points.length - 1) : 0.5),
      throughGlass: true,
      look: redUseDesigned
        ? {
          mode: "target",
          target: [red.x + 0.05, ground.y + 1.32, red.z],
          targets: [
            { u: 0, p: [red.x + 0.25, ground.y + 1.35, red.z] },
            { u: uAtPoint(redDesigned, "path", 1), p: [red.x + 0.05, ground.y + 1.32, red.z] },
            { u: 1, p: [red.x, ground.y + 1.24, red.z] },
          ],
        }
        : (redLookIn ? { mode: "target", target: v3(mouthLook) } : redLook),
      subjectRadius: pairReach(mill, rooms.red, new Vector3(red.x, red.y + 0.45, red.z)),
      yawLimit: 85, pitchLimit: 40, fov: [34, 72], fovDefault: 58, portraitFovMax: 68, driftSpeed: 0.18,
    },
    {
      id: "kapperij", section: "ground-floor", label: "The chopping tub", kind: "path",
      blurb: "The chisels rising on their cams and dropping into the tub",
      // Reworked ground-floor track (release 13, camera-rules.md): low vertical chisel rise → balanced 3/4 full
      // machine + mortars (START) → elevated close reveal into tub mouth, blades & ratchet gear (72° max portrait FOV).
      ...(kapUseDesigned
        ? { points: kapDesigned }
        : fit.arcTrack({ centre: kap, from: kapAt - 48 * DEG, to: kapAt + 48 * DEG, n: 9, r: [1.5, 2.3, 3.0], y: [ground.y + 1.5, ground.y + EYE, ground.y + 1.9], room: 0.4 })),
      look: kapUseDesigned
        ? {
          mode: "target",
          target: [kap.x + 0.22, ground.y + 1.26, kap.z + 0.02],
          targets: [
            { u: 0, p: [kap.x + 0.08, ground.y + 1.40, kap.z + 0.04] },
            { u: uAtPoint(kapDesigned, "path", 2), p: [kap.x + 0.22, ground.y + 1.26, kap.z + 0.02] },
            { u: 1, p: [kap.x + 0.04, ground.y + 1.00, kap.z + 0.02] },
          ],
        }
        : { mode: "target", target: [kap.x, kap.y + 0.8, kap.z] },
      subjectRadius: 0.9,
      yawLimit: 70, pitchLimit: 55, fov: [34, 72], fovDefault: 58, portraitFovMax: 72, driftSpeed: 0.2,
      start: kapUseDesigned ? uAtPoint(kapDesigned, "path", 2) : 0.5,
    },
    {
      id: "drive-loop", section: "drive-floor", label: "Round the upright shaft",
      blurb: "The lantern driving both stone wheels, and the cam wheel below",
      ...fit.ringTrack({ centre: axis, n: 28, start: 0, r: [1.4, 2.7, 3.5], y: [drive.y + 1.45, drive.y + EYE, drive.y + 1.75], room: 0.35 }),
      look: { mode: "target", target: [axis.x, meshStone.y, axis.z] }, subjectRadius: 1.0,
      yawLimit: 120, pitchLimit: 50, fov: [35, 78], fovDefault: 70, driftSpeed: 0.3, start: 0,
    },
    {
      id: "shaft-up", section: "special", label: "Up the shaft to the cap", kind: "path",
      blurb: "Spiral up the upright shaft through the floors, to the wallower",
      // Wide between the floors, tucked in close to the shaft only to pass up through each floor's opening.
      // Its room: at least the clash gate's near-plane reach at its own widest view (12.85 cm at 86°), never less.
      points: fit.spiral(axis, meshStone.y + 0.7, meshTop.y - 0.65, 2.5, (y) => (floorTops.some((t) => y > t - 0.95 && y < t + 0.55) ? [0.36, 0.43, 0.55] : [0.5, 1.15, 1.5]), Math.max(0.12, nearReach({ fov: SHAFT_FOV }))),
      // Looking up the shaft: it rises up the middle of the frame through each floor's opening towards the wallower
      // (30 Nov: turned 34° off it and 66° up, the start was a cluster of floorboards with the shaft at the edge).
      look: { mode: "orbit-centre", centre: [axis.x, 0, axis.z], pitch: 55, yaw: 0 }, subjectPart: "upright-shaft",
      // 66°: at 80 the shaft was a thin column in a desktop frame of ceiling boards (9% of it).
      yawLimit: 100, pitchLimit: 30, fov: SHAFT_FOV, fovDefault: 66, driftSpeed: 0.3, start: 0.12,
      hotspot: [axis.x, drive.y + 2.6, axis.z],
    },
    {
      id: "cap-air-orbit", section: "air", label: "Top air orbit", kind: "loop", frame: "cap",
      blurb: "360° in the air around the thatched cap, sweeping sails and tail",
      points: fit.check(airPts, 2.0),
      look: {
        mode: "target",
        target: airMidAim,
        targets: [
          { u: 0.0, p: airBowAim },
          { u: 0.25, p: airMidAim },
          { u: 0.5, p: airRearAim },
          { u: 0.75, p: airMidAim },
          { u: 1.0, p: airBowAim },
        ],
      },
      subjectRadius: 4.5,
      yawLimit: 180, pitchLimit: 84, fov: [28, 68], fovDefault: 52, driftSpeed: 0.9, start: 0.0, portrait: "height",
      hotspot: [round(axis.x), round(capC.y + 2.5), round(axis.z)],
    },
    {
      id: "cap-orbit", section: "special", label: "In the cap", frame: "cap",
      blurb: "Round the brake wheel and the wallower, under the thatch",
      ...fit.ringTrack({ centre: axis, n: 28, start: 90 * DEG, r: [1.3, 2.2, 2.8], y: [meshTop.y + 0.3, meshTop.y + 1.4, meshTop.y + 2.3], room: 0.22 }),
      look: { mode: "target", target: [meshTop.x, meshTop.y + 0.45, meshTop.z] }, subjectRadius: 1.6,
      yawLimit: 120, pitchLimit: 45, fov: [40, 84], fovDefault: 78, driftSpeed: 0.25, start: 0.5,
      hotspot: v3(meshTop),
    },
    {
      id: "between-cogs", section: "special", label: "Between the cogs", kind: "path", frame: "cap",
      blurb: "Threading past the brake wheel's cogs as they meet the wallower",
      // An arc close round the mesh, off to the side where the teeth run past (tangent to both wheels): you see them
      // interleave end-on, as near as there's room for.
      ...fit.arcTrack({
        centre: meshTop, from: angleOf(axis, meshTop) + 90 * DEG - 55 * DEG, to: angleOf(axis, meshTop) + 90 * DEG + 55 * DEG, n: 13,
        r: [0.35, 0.65, 1.1], y: [meshTop.y - 0.25, meshTop.y + 0.05, meshTop.y + 0.4], room: NEAR_BOX,
      }),
      look: { mode: "target", target: [meshTop.x, meshTop.y, meshTop.z] }, subjectRadius: 0.6, near: GEAR_NEAR,
      yawLimit: 60, pitchLimit: 35, fov: [55, 90], fovDefault: 82, driftSpeed: 0.1, start: 0.5,
    },
    {
      id: "under-stone-wheel", section: "special", label: "Under the stone wheel", kind: "path",
      blurb: "Beneath a stone wheel, where the lantern's iron staves meet its cogs",
      // Close round the point where the lantern's staves meet the stone wheel's cogs, from below and to the side where
      // they run past each other: whichever side has the room (30 Nov: with the kapperij and the camshaft turned to the
      // west, handedness-fix.md, the cam wheel stands on the side this track used to take).
      ...underStone,
      subjectRadius: 0.6, near: GEAR_NEAR,
      look: { mode: "target", target: [meshStone.x, meshStone.y, meshStone.z] },
      yawLimit: 65, pitchLimit: 40, fov: [50, 86], fovDefault: 78, driftSpeed: 0.15, start: 0,
    },
  ];
  // The Red Room starts where the pair and the bed read together: of its points, the one that sees most of the bed's 32
  // sample points at its worst over four positions of the turning stones, the farther from them on a tie (30 Nov: it
  // started in the doorway almost touching runner-s's face, a blurry ochre wall; since 1 Dec it looks in from outside).
  const redTrack = tracks.find((t) => t.id === "red-room");
  const redSpindle = mill.parts.get(`spindle-${rooms.red}`);
  // (With the look-in stance at the gap's mouth, the track starts there, as the walk did: no choosing.)
  if (opts.sees && redTrack && redTrack.points.length > 1 && !redUseDesigned && redOutside.lead === undefined && !redLookIn) {
    const turns = redSpindle ? [0, 45, 90, 135] : [0];
    const q0 = redSpindle?.quaternion.clone();
    let best = { i: -1, score: -1, r: 0 };
    // Clear of the stones as they swing round: 1.7 m out at least (the outer stone's face reaches ~0.9 m), when the
    // room allows it.
    const far = redTrack.points.some((q) => horiz(new Vector3(...q), red) >= 1.7);
    // Nor pressed against the wall or the board over a window: of the app check's 12 x 24 rays through the designed start
    // frame (looking at the pair; the track's own vertical fov at a phone's and a desktop's aspect, the worse of the two),
    // at most 35% land nearer than 1 m (the check allows 40%. 1 Dec, the resized room: the most-bed start, right under the
    // Verfwaren board, had 56%). A start that passes beats one that sees more bed; if none does, the least close.
    const look = new Vector3(red.x, red.y + 0.45, red.z), fovT = Math.tan((((redTrack.fovDefault ?? redTrack.fov[1]) * DEG) / 2));
    const closeShare = (eye: Vector3): number => {
      if (!opts.hit) return 0;
      const f = look.clone().sub(eye).normalize(), rt = new Vector3().crossVectors(f, new Vector3(0, 1, 0)).normalize(), up = new Vector3().crossVectors(rt, f);
      let worst = 0;
      for (const aspect of [390 / 844, 16 / 10]) {
        let close = 0;
        for (let j = 0; j < 24; j++) for (let i = 0; i < 12; i++) {
          const d = f.clone().addScaledVector(rt, (-1 + (2 * (i + 0.5)) / 12) * fovT * aspect).addScaledVector(up, (-1 + (2 * (j + 0.5)) / 24) * fovT).normalize();
          if (opts.hit(eye, d, 1) < 1) close++;
        }
        worst = Math.max(worst, close / 288);
      }
      return worst;
    };
    let bestKey: number[] | null = null;
    const better = (a: number[], b: number[]) => { for (let k = 0; k < a.length; k++) if (a[k] !== b[k]) return a[k] > b[k]; return false; };
    redTrack.points.forEach((q, i) => {
      const eye = new Vector3(...q);
      if (far && horiz(eye, red) < 1.7) return;
      let worst = Infinity;
      for (const deg of turns) {
        if (redSpindle && q0) { redSpindle.quaternion.copy(q0); redSpindle.rotateY((deg * Math.PI) / 180); redSpindle.updateMatrixWorld(true); }
        worst = Math.min(worst, redBed.filter((p) => opts.sees!(eye, p, 0.05)).length);
      }
      const r = horiz(eye, red), close = closeShare(eye);
      // Bed seen and distance in 5 cm steps, as before (the farther on a tie).
      const key = close <= 0.35 ? [1, worst, Math.round(r / 0.05)] : [0, -close, worst];
      if (!bestKey || better(key, bestKey)) { bestKey = key; best = { i, score: worst, r }; }
    });
    if (redSpindle && q0) { redSpindle.quaternion.copy(q0); redSpindle.updateMatrixWorld(true); }
    if (best.i >= 0) redTrack.start = uAtPoint(redTrack.points, redTrack.kind, best.i);
  }
  // shaft-up starts out in the first room above an opening where the eye sees furthest up the shaft, through the
  // openings above it: sampled every 1% along the spiral, 0.8 m or more from the axis (not threaded through an opening)
  // with a body's room; the lowest such spot on a tie.
  const shaftTrack = tracks.find((t) => t.id === "shaft-up");
  if (opts.sees && shaftTrack && shaftTrack.points.length > 1) {
    const curve = new CatmullRomCurve3(shaftTrack.points.map((p) => new Vector3(...p)), false, "centripetal");
    let best = { u: -1, score: -1 };
    for (let k = 0; k <= 100; k++) {
      const u = k / 100, eye = curve.getPointAt(u);
      if (horiz(eye, axis) < 0.8 || (opts.room && !opts.room(eye, 0.25))) continue;
      let score = 0;
      for (let y = eye.y + 1; y <= meshTop.y; y += 0.25) if (opts.sees(eye, new Vector3(axis.x, y, axis.z), 0.3)) score++;
      if (score > best.score) best = { u, score };
    }
    if (best.u >= 0) shaftTrack.start = best.u;
  }
  // A target track starts where its subject is in view: the designed start if it is, else the nearest spot that is.
  if (opts.sees) {
    for (const t of tracks) {
      if (t.look.mode !== "target" || !t.look.target || t.points.length < 2) continue;
      const curve = new CatmullRomCurve3(t.points.map((p) => new Vector3(...p)), t.kind === "loop", "centripetal");
      const target = new Vector3(...t.look.target);
      const seen = (u: number) => opts.sees!(curve.getPointAt(t.kind === "loop" ? ((u % 1) + 1) % 1 : Math.min(1, Math.max(0, u))), target, t.subjectRadius ?? 0);
      if (seen(t.start)) continue;
      for (let d = 0.04; d <= 0.5; d += 0.04) {
        const cands = [t.start + d, t.start - d].filter((u) => t.kind === "loop" || (u >= 0 && u <= 1));
        const hit = cands.find(seen);
        if (hit !== undefined) { t.start = t.kind === "loop" ? ((hit % 1) + 1) % 1 : hit; break; }
      }
    }
  }
  // A track the fitter couldn't place (fewer than 2 points) is left out rather than shown broken.
  for (const t of tracks) if (t.points.length < 2) console.warn(`[tracks] ${t.id}: no room found for it in this model; left out`);
  return tracks.filter((t) => t.points.length >= 2);
}

// ── The fitter ────────────────────────────────────────────────────────────────────────────────────

interface RingSpec {
  centre: Vector3;
  /** Radius and height ranges, [min, wanted, max]. */
  r: [number, number, number];
  y: [number, number, number];
  /** Metres of room every point needs. */
  room: number;
  /** The subject's room: a point outside it (through a wall or a window) is never placed. */
  inRoom?: (p: Vector3) => boolean;
}

export class Fitter {
  private room?: (p: Vector3, need: number) => boolean;
  constructor(room?: (p: Vector3, need: number) => boolean) {
    this.room = room;
  }

  /** How much room at p, to 0.1 m (up to 2 m). */
  roomAt(p: Vector3): number {
    if (!this.room) return 2;
    let r = 0;
    while (r < 2 && this.room(p, r + 0.1)) r += 0.1;
    return r;
  }

  /** Coming in from `far` towards c (horizontally, at bearing phi): the radius of the first surface met. */
  surfaceFrom(c: Vector3, phi: number, far: number): number | null {
    if (!this.room) return null;
    for (let r = far; r > 0.5; r -= 0.05) if (!this.room(at(c, r, phi, c.y), 0.05)) return r;
    return null;
  }

  /** The nearest spot to the wanted radius/height at bearing phi that has room, or null. */
  private place(s: RingSpec, phi: number): Vector3 | null {
    const want = at(s.centre, s.r[1], phi, s.y[1]);
    const inside = (p: Vector3) => !s.inRoom || s.inRoom(p);
    if ((!this.room || this.room(want, s.room)) && inside(want)) return want;
    if (!this.room) return inside(want) ? want : null;
    const cands: { r: number; y: number; cost: number }[] = [];
    for (let r = s.r[0]; r <= s.r[2] + 1e-6; r += 0.1) for (let y = s.y[0]; y <= s.y[2] + 1e-6; y += 0.1) cands.push({ r, y, cost: Math.abs(r - s.r[1]) + 1.5 * Math.abs(y - s.y[1]) });
    cands.sort((a, b) => a.cost - b.cost);
    for (const c of cands) {
      const p = at(s.centre, c.r, phi, c.y);
      if (this.room(p, s.room) && inside(p)) return p;
    }
    return null;
  }

  /** A full ring round `centre`; if it can't close, its longest clear arc as a path. */
  ringTrack(s: RingSpec & { n: number; start: number }): { kind: "loop" | "path"; points: V3[] } {
    const phis = Array.from({ length: s.n }, (_, i) => s.start + (i / s.n) * Math.PI * 2);
    const pts = phis.map((phi) => this.place(s, phi));
    if (pts.every(Boolean)) {
      const r = this.refine(this.smooth(pts as Vector3[], s, true), s, true);
      if (r.closed) return { kind: "loop", points: r.points };
      return { kind: "path", points: r.points };
    }
    // Longest circular run of placed points.
    let best: Vector3[] = [], run: Vector3[] = [];
    for (let i = 0; i < 2 * s.n; i++) {
      const p = pts[i % s.n];
      if (p) { run.push(p); if (run.length > best.length && run.length <= s.n) best = [...run]; } else run = [];
    }
    if (best.length < 2) return { kind: "loop", points: phis.map((phi) => v3(at(s.centre, s.r[1], phi, s.y[1]))) };
    return { kind: "path", points: this.refine(this.smooth(best, s, false), s, false).points };
  }

  /** An arc from bearing `from` to `to` (radians, counter-clockwise from above): its longest clear run. */
  arcTrack(s: RingSpec & { from: number; to: number; n: number }): { points: V3[] } {
    const phiAt = (i: number) => s.from + ((s.to - s.from) * i) / (s.n - 1);
    const pts = Array.from({ length: s.n }, (_, i) => this.place(s, phiAt(i)));
    let best: Vector3[] = [], run: Vector3[] = [];
    for (const p of pts) {
      if (p) { run.push(p); if (run.length > best.length) best = [...run]; } else run = [];
    }
    // Never unchecked points: a track that can't be fitted is left out by buildTracks (fewer than 2 points).
    if (best.length < 2) return { points: best.map(v3) };
    return { points: this.refine(this.smooth(best, s, false), s, false).points };
  }

  /** A spiral round `c` from y0 to y1; each point at the radius (within r(y)) that has room, then refined. */
  spiral(c: Vector3, y0: number, y1: number, turns: number, r: (y: number) => [number, number, number], room: number): V3[] {
    const n = Math.max(8, Math.round(turns * 12));
    const pts: V3[] = [];
    for (let i = 0; i <= n; i++) {
      const phi = (i / n) * turns * Math.PI * 2, y = y0 + ((y1 - y0) * i) / n;
      pts.push(v3(this.place({ centre: c, r: r(y), y: [y, y, y], room }, phi) ?? at(c, r(y)[1], phi, y)));
    }
    return this.refine(pts, { centre: c, r: [0.36, 0.43, 1.5], y: [y0, (y0 + y1) / 2, y1], room }, false).points;
  }

  /**
   * The spline between fitted points can still cut a corner. Sample it; where a stretch grazes something, fit a point
   * halfway (by bearing) between its ends. If no such point has room, a loop opens there into a path, and a path keeps
   * its longer side.
   */
  refine(pts0: V3[], s: RingSpec, loop: boolean): { points: V3[]; closed: boolean } {
    if (!this.room) return { points: pts0, closed: loop };
    let pts = pts0.map((p) => new Vector3(...p));
    let closed = loop;
    // The spline keeps a walking track's 0.25 m (or a special track's own, smaller, room), its control points and ends
    // included (30 Nov: runners-open's end, never checked, came within 0.21 m of the runner frame's sweep).
    const need = Math.max(0.12, Math.min(s.room, 0.25));
    const ITER = 6;
    for (let iter = 0; iter < ITER; iter++) {
      if (pts.length < 2) break;
      const curve = new CatmullRomCurve3(pts, closed, "centripetal");
      const segs = closed ? pts.length : pts.length - 1;
      const bad: number[] = [];
      for (let i = 0; i < segs; i++) {
        for (let k = 0; k <= 16; k++) {
          if (!this.room(curve.getPoint((i + k / 16) / segs), need)) { bad.push(i); break; }
        }
      }
      if (!bad.length) break;
      let cut: number | null = null;
      for (const i of bad.reverse()) {
        const a = pts[i], b = pts[(i + 1) % pts.length];
        let pa = angleOf(a, s.centre), pb = angleOf(b, s.centre);
        if (pb - pa > Math.PI) pb -= 2 * Math.PI;
        if (pa - pb > Math.PI) pb += 2 * Math.PI;
        const mid = iter < ITER - 1 ? this.place(s, (pa + pb) / 2) : null;
        if (mid && mid.distanceTo(a) > 0.05 && mid.distanceTo(b) > 0.05) pts.splice(i + 1, 0, mid);
        else if (cut === null) cut = i;
      }
      if (cut !== null) {
        if (closed) {
          // Open the ring at the gap: start just after it, end just before it.
          pts = [...pts.slice(cut + 1), ...pts.slice(0, cut + 1)];
          closed = false;
        } else {
          const left = pts.slice(0, cut + 1), right = pts.slice(cut + 1);
          pts = left.length >= right.length ? left : right;
        }
      }
    }
    // Whatever still grazes after that: split at every bad stretch and keep the longest clean piece.
    if (pts.length >= 2) {
      const curve = new CatmullRomCurve3(pts, closed, "centripetal");
      const segs = closed ? pts.length : pts.length - 1;
      const bad = new Set<number>();
      for (let i = 0; i < segs; i++) for (let k = 0; k <= 16; k++) if (!this.room(curve.getPoint((i + k / 16) / segs), need)) { bad.add(i); break; }
      if (bad.size) {
        const order = closed ? [...pts.slice([...bad][0] + 1), ...pts.slice(0, [...bad][0] + 1)] : pts;
        const shift = closed ? [...bad][0] + 1 : 0;
        const badIdx = new Set([...bad].map((i) => (i - shift + pts.length) % pts.length));
        let best: Vector3[] = [], run: Vector3[] = [];
        order.forEach((p, i) => {
          run.push(p);
          if (badIdx.has(i) || i === order.length - 1) { if (run.length > best.length) best = run; run = []; }
        });
        pts = best;
        closed = false;
      }
    }
    return { points: pts.map(v3), closed };
  }

  /** Radii and heights eased with their neighbours; a point keeps its eased spot only if it still has room. */
  private smooth(pts: Vector3[], s: RingSpec, loop: boolean): V3[] {
    const n = pts.length;
    if (n < 3) return pts.map(v3);
    const phis = pts.map((p) => angleOf(p, s.centre));
    let r = pts.map((p) => horiz(p, s.centre)), y = pts.map((p) => p.y);
    const ease = (a: number[]) => a.map((v, i) => (!loop && (i === 0 || i === n - 1) ? v : (a[(i - 1 + n) % n] + 2 * v + a[(i + 1) % n]) / 4));
    for (let pass = 0; pass < 2; pass++) { r = ease(r); y = ease(y); }
    return pts.map((p, i) => {
      const q = at(s.centre, r[i], phis[i], y[i]);
      return v3(!this.room || this.room(q, s.room) ? q : p);
    });
  }

  /** Points as given; any without room is reported in the console. */
  check(points: V3[], room: number): V3[] {
    if (this.room) for (const p of points) if (!this.room(new Vector3(...p), room)) console.warn(`[tracks] point ${p} has less than ${room} m of room`);
    return points;
  }

  /**
   * A path round the OUTSIDE of a closed room, looking in (the Red Room; the review, 1 Dec: visitors stand outside it at
   * its viewing windows, where it was filmed, IMG_2042 t8-14 and t34, and the design keeps visitor tracks where people
   * really go). The room's walls are measured from the model: a ray from the subject's centre out to each wall of the
   * room's frame (`facing` and across it), and back in from outside for the wall's outer face. The path follows those
   * faces at a visitor's stand-off, round the corners. Every spot has a visitor's room and `inside` holds (the base); the
   * path starts and ends where the eye sees at least `minSeen` of the subject's points (through an opening) and walks
   * through no blind stretch longer than `maxBlind`; its stand-off and height are eased along it, and its spline is clear.
   */
  outsideTrack(s: OutsideSpec): { kind: "path"; points: V3[]; lead?: number } {
    const meshes: Mesh[] = [];
    s.room?.traverse((o) => { if ((o as Mesh).isMesh) meshes.push(o as Mesh); });
    if (!meshes.length) return { kind: "path", points: [] };
    const A = s.facing.clone().setY(0).normalize(), B = new Vector3(0, 1, 0).cross(A).normalize();
    const ray = new Raycaster();
    const outerFace = (dir: Vector3): number | null => {
      const o = s.centre.clone().setY(s.measureY);
      ray.set(o, dir); ray.near = 0; ray.far = 6;
      const inner = ray.intersectObjects(meshes, false)[0]?.distance;
      if (inner === undefined) return null;
      ray.set(o.clone().addScaledVector(dir, inner + 1), dir.clone().negate()); ray.far = 1.2;
      const back = ray.intersectObjects(meshes, false)[0]?.distance;
      return back === undefined ? inner : inner + 1 - back;
    };
    // The room's outline in its own frame (a along A, b along B): a side with no wall of the room's own (it closes
    // against the base) takes the largest measured extent; spots out there fall outside the base and aren't kept.
    const ext = [outerFace(A), outerFace(B), outerFace(A.clone().negate()), outerFace(B.clone().negate())];
    const known = ext.filter((e): e is number => e !== null);
    if (!known.length) return { kind: "path", points: [] };
    const [aP, bP, aN, bN] = ext.map((e) => e ?? Math.max(...known));
    // Corners counter-clockwise from above (A x B is up), each with the outward normal of the side that leaves it.
    const corners: [number, number][] = [[-aN, -bN], [aP, -bN], [aP, bP], [-aN, bP]];
    const normals: [number, number][] = [[0, -1], [1, 0], [0, 1], [-1, 0]];
    const spots: { base: [number, number]; n: [number, number] }[] = [];
    for (let i = 0; i < 4; i++) {
      const c0 = corners[i], c1 = corners[(i + 1) % 4], n = normals[i], n1 = normals[(i + 1) % 4];
      const len = Math.hypot(c1[0] - c0[0], c1[1] - c0[1]), k = Math.max(1, Math.ceil(len / s.step));
      for (let j = 0; j < k; j++) spots.push({ base: [c0[0] + ((c1[0] - c0[0]) * j) / k, c0[1] + ((c1[1] - c0[1]) * j) / k], n });
      // Round the corner: the normal turns from this side's to the next's.
      const t0 = Math.atan2(n[1], n[0]);
      let t1 = Math.atan2(n1[1], n1[0]);
      if (t1 < t0) t1 += 2 * Math.PI;
      for (const f of [0.25, 0.5, 0.75]) { const t = t0 + (t1 - t0) * f; spots.push({ base: c1, n: [Math.cos(t), Math.sin(t)] }); }
    }
    const world = (sp: { base: [number, number]; n: [number, number] }, d: number, y: number) =>
      s.centre.clone().addScaledVector(A, sp.base[0] + sp.n[0] * d).addScaledVector(B, sp.base[1] + sp.n[1] * d).setY(y);
    const ok = (p: Vector3) => (!this.room || this.room(p, s.need)) && s.inside(p);
    const cands: { d: number; y: number; cost: number }[] = [];
    for (let d = s.standOff[0]; d <= s.standOff[2] + 1e-6; d += 0.05) for (let y = s.y[0]; y <= s.y[2] + 1e-6; y += 0.05) cands.push({ d, y, cost: Math.abs(d - s.standOff[1]) + 1.5 * Math.abs(y - s.y[1]) });
    cands.sort((a, b) => a.cost - b.cost);
    // Every spot needs room; what it sees is measured where it stands.
    const facing = (sp: { n: [number, number] }) => !!s.away && A.clone().multiplyScalar(sp.n[0]).addScaledVector(B, sp.n[1]).dot(s.away) > Math.SQRT1_2;
    const picked = spots.map((sp) => {
      if (facing(sp)) return null;
      const c = cands.find((c) => ok(world(sp, c.d, c.y)));
      return c ? { sp, d: c.d, y: c.y, seen: s.sees ? s.sees(world(sp, c.d, c.y)) : s.minSeen } : null;
    });
    // The circular runs of spots with room (each between two spots without; the whole ring when none is missing).
    const n = spots.length;
    const runs: number[][] = [];
    const gap = picked.findIndex((p) => !p);
    if (gap < 0) runs.push(spots.map((_, i) => i));
    else {
      let run: number[] = [];
      for (let k = 1; k <= n; k++) {
        const i = (gap + k) % n;
        if (picked[i]) run.push(i);
        else { if (run.length) runs.push(run); run = []; }
      }
      if (run.length) runs.push(run);
    }
    // A visitor walks past a corner post or the wall between two windows: inside a run, a blind stretch (fewer than
    // minSeen points in view) of up to maxBlind metres is walked through; a longer one splits it. Each piece starts and
    // ends where the eye sees in; the longest piece of all the runs is the path (release 9: with the gap side left out,
    // the longest run was the solid wall's, blind, and the path came out empty).
    let best: { run: number[]; at: [number, number]; L: number } | null = null;
    for (const r of runs) {
      const where = r.map((i) => world(spots[i], picked[i]!.d, picked[i]!.y));
      const sees = r.map((i) => picked[i]!.seen >= s.minSeen);
      const pieces: [number, number][] = [];
      let first = -1, last = -1, blind = 0;
      for (let k = 0; k < r.length; k++) {
        if (sees[k]) {
          if (first < 0) first = k;
          last = k; blind = 0;
        } else if (first >= 0) {
          blind += where[k].distanceTo(where[k - 1]);
          if (blind > s.maxBlind) { pieces.push([first, last]); first = -1; blind = 0; }
        }
      }
      if (first >= 0) pieces.push([first, last]);
      for (const pc of pieces) {
        let L = 0;
        for (let k = pc[0]; k < pc[1]; k++) L += where[k].distanceTo(where[k + 1]);
        if (pc[1] > pc[0] && (!best || L > best.L)) best = { run: r, at: pc, L };
      }
    }
    if (!best) return { kind: "path", points: [] };
    const run0 = best.run, piece = best.at;
    const kept = run0.slice(piece[0], piece[1] + 1).map((i) => picked[i]!);
    // Stand-off and height eased with their neighbours (ends held); a spot keeps its eased place only if it still has room.
    let d = kept.map((k) => k.d), y = kept.map((k) => k.y);
    const ease = (v: number[]) => v.map((x, i) => (i === 0 || i === v.length - 1 ? x : (v[i - 1] + 2 * x + v[i + 1]) / 4));
    for (let pass = 0; pass < 2; pass++) { d = ease(d); y = ease(y); }
    const pts = kept.map((k, i) => { const q = world(k.sp, d[i], y[i]); return ok(q) ? q : world(k.sp, k.d, k.y); });
    const clear = this.longestClear(pts, Math.max(0.12, Math.min(s.need, 0.25)));
    // The stance, if it has a visitor's room and its spline to the nearer end stays clear: the path starts (or ends) there.
    if (s.lead && clear.length >= 2 && (!this.room || this.room(s.lead.at, s.need))) {
      const atStart = s.lead.at.distanceTo(clear[0]) <= s.lead.at.distanceTo(clear[clear.length - 1]);
      const joined = atStart ? [s.lead.at.clone(), ...clear] : [...clear, s.lead.at.clone()];
      if (this.longestClear(joined, Math.max(0.12, Math.min(s.need, 0.25))).length === joined.length) return { kind: "path", points: joined.map(v3), lead: atStart ? 0 : joined.length - 1 };
    }
    return { kind: "path", points: clear.map(v3) };
  }

  /** The longest piece of a path whose spline keeps `need` metres of room everywhere (16 samples a stretch). */
  private longestClear(pts: Vector3[], need: number): Vector3[] {
    if (!this.room || pts.length < 2) return pts;
    const curve = new CatmullRomCurve3(pts, false, "centripetal");
    const segs = pts.length - 1;
    let best: Vector3[] = [], run: Vector3[] = [pts[0]];
    for (let i = 0; i < segs; i++) {
      let clear = true;
      for (let k = 0; k <= 16 && clear; k++) clear = this.room(curve.getPoint((i + k / 16) / segs), need);
      if (clear) run.push(pts[i + 1]);
      else { if (run.length > best.length) best = run; run = [pts[i + 1]]; }
    }
    if (run.length > best.length) best = run;
    return best;
  }
}

interface OutsideSpec {
  /** The closed room (its meshes are its walls, windows and door). */
  room: Object3D | undefined;
  /** The subject's centre (the room's frame is centred on it). */
  centre: Vector3;
  /** One axis of the room's frame (horizontal; the other is across it). */
  facing: Vector3;
  /** Height the walls are measured at: under the window sills, over a bench. */
  measureY: number;
  /** Stand-off from a wall's outer face and eye height, [min, wanted, max] metres. */
  standOff: [number, number, number];
  y: [number, number, number];
  /** Metres of room every spot needs. */
  need: number;
  /** Where a visitor can be at all (inside the base). */
  inside: (p: Vector3) => boolean;
  /** How many of the subject's points an eye there sees (without it, every spot with room is kept). */
  sees?: (eye: Vector3) => number;
  minSeen: number;
  /** The longest stretch walked without seeing in (a corner post, the wall between two windows), metres. */
  maxBlind: number;
  /** Spacing of the spots along a wall, metres. */
  step: number;
  /** Never stand on the side whose outward normal points this way (within 45°): a gap nobody walks. */
  away?: Vector3;
  /** A stance from the footage to start from (looking `look`), joined to the nearer end of the path. */
  lead?: { at: Vector3; look: Vector3 };
}

// ── Shapes ─────────────────────────────────────────────────────────────────────────────────────────

const v3 = (p: Vector3): V3 => [round(p.x), round(p.y), round(p.z)];
/** The track position (0..1) of its point nearest p (horizontally). */
function nearestU(points: V3[], kind: "loop" | "path", p: Vector3): number {
  let best = 0, bestD = Infinity;
  points.forEach((q, i) => { const d = Math.hypot(q[0] - p.x, q[2] - p.z); if (d < bestD) { bestD = d; best = i; } });
  return uAtPoint(points, kind, best);
}
/** Where control point i sits along its track as the tour measures it (0..1 of the arc length, getPointAt), not i / n. */
export function uAtPoint(points: V3[], kind: "loop" | "path", i: number): number {
  if (points.length < 2) return 0;
  const curve = new CatmullRomCurve3(points.map((p) => new Vector3(...p)), kind === "loop", "centripetal");
  const div = 400, lengths = curve.getLengths(div);
  const k = (i / (kind === "loop" ? points.length : points.length - 1)) * div, k0 = Math.min(div, Math.floor(k)), k1 = Math.min(div, k0 + 1);
  return (lengths[k0] + (lengths[k1] - lengths[k0]) * (k - k0)) / lengths[div];
}
const round = (x: number) => Math.round(x * 1000) / 1000;
const horiz = (p: Vector3, c: Vector3) => Math.hypot(p.x - c.x, p.z - c.z);
/** Angle of p about c, counter-clockwise from +X seen from above. */
const angleOf = (p: Vector3, c: Vector3) => Math.atan2(-(p.z - c.z), p.x - c.x);
const at = (c: Vector3, r: number, phi: number, y: number) => new Vector3(c.x + r * Math.cos(phi), y, c.z - r * Math.sin(phi));

/** n points on an arc of radius r round c, centred on bearing phi, ± half degrees, at height y. */
function arc(c: Vector3, r: number, phi: number, half: number, n: number, y: number): V3[] {
  return Array.from({ length: n }, (_, i) => v3(at(c, r, phi + (-half + (2 * half * i) / (n - 1)) * DEG, y)));
}

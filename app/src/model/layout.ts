// The stand-in mill's numbers. ALL ESTIMATED except where marked "record": a placeholder layout so the app can be built
// before the model build's first export (blender/out/mill-grey.glb). None of this is a measurement; the real model's
// dimensions (blender/dimensions.json) replace it on load.
//
// Frame (docs/contract.md, glTF side): metres, +Y up, +X east, −Z north; origin at the octagon's centre at ground-floor
// level. Cap yaw 0: the sails face east.

const TAU = Math.PI * 2;

export const L = {
  // Building
  stageY: 7.1, // record (Molendatabase)
  driveFloorY: 3.4,
  upperFloorY: 11.6,
  octBaseR: 6.2, // circumradius of the base octagon
  octTopR: 3.7, // circumradius at the curb
  curbY: 16.6,
  stageR: 9.2,
  capH: 3.4,

  // Windshaft and sails
  windshaftTiltDeg: 8, // typical for Dutch mills; to measure
  sailRadius: 10.9, // record: span 21.76–21.80 m
  sailPlaneX: 5.1, // the sails' plane, east of the cap axis
  // Brake wheel 65 / wallower 32 (record) at one cog pitch.
  pitchTop: 0.14,
  // Lantern 15 / stone wheels 80 (record).
  pitchStone: 0.125,
  // Lower wallower 21 / cam wheel 47 (record).
  pitchCam: 0.12,

  // Ground floor
  bedR: 1.23, // record: south bed Ø 2.46 m
  bedH: 0.67, // record (south bed thickness); set into the floor, top 0.25 above it
  bedTopY: 0.25,
  runnerR: 0.9,
  runnerW: 0.42,
  runnerTrack: [0.48, 0.74] as const,
  spindleLen: 7.5, // record
  tubX: -4.0,
  redRoomWallZ: 0.55,
};

export const teeth = { brake: 65, wallower: 32, lantern: 15, stone: 80, lowerWallower: 21, cam: 47 }; // record

/** Pitch radius for `n` cogs at pitch `p`. */
export const pitchR = (n: number, p: number) => (n * p) / TAU;

export const derived = (() => {
  const rBrake = pitchR(teeth.brake, L.pitchTop);
  const rWallower = pitchR(teeth.wallower, L.pitchTop);
  const rLantern = pitchR(teeth.lantern, L.pitchStone);
  const rStone = pitchR(teeth.stone, L.pitchStone);
  const rLower = pitchR(teeth.lowerWallower, L.pitchCam);
  const rCam = pitchR(teeth.cam, L.pitchCam);
  const tilt = (L.windshaftTiltDeg * Math.PI) / 180;
  // The wallower's cogs mesh with the brake wheel's face cogs at the bottom of the brake wheel, at the wallower's east
  // rim: the windshaft passes above the wallower by the brake wheel's pitch radius.
  const wallowerY = L.curbY + 0.55;
  const meshX = rWallower; // the mesh band's centre, east of the axis
  // Windshaft axis through the brake wheel's centre: the brake wheel's bottom cog sits at (meshX, wallowerY).
  // With the tilt, the wheel's plane leans back; its lowest cog is at centre − rBrake·(sin tilt, cos tilt).
  const brakeFaceX = meshX + 0.11; // the wheel's face is just east of the mesh band; cogs reach back west
  // The wheel's lowest point is centre + rBrake·(sin tilt, −cos tilt, 0): the plane leans back at the top.
  const brakeCentre: [number, number, number] = [brakeFaceX - rBrake * Math.sin(tilt), wallowerY + rBrake * Math.cos(tilt), 0];
  const stoneCentreDist = rLantern + rStone;
  const lanternY = 5.75;
  const lowerY = 4.95;
  // The cam wheel's face cogs mesh at its top with the lower wallower's west rim.
  const camAxisY = lowerY - rCam;
  const camWheelX = -(rLower + 0.1);
  return { rBrake, rWallower, rLantern, rStone, rLower, rCam, tilt, wallowerY, meshX, brakeCentre, brakeFaceX, stoneCentreDist, lanternY, lowerY, camAxisY, camWheelX };
})();

/** Chisels in the stand-in: count, cams per turn and lift are unknowns in spec/drive.json (estimated here). */
export const chiselLayout = { count: 4, camsPerRev: 2, liftM: 0.45, liftShare: 0.55, spacing: 0.3, firstX: -3.55, offsetZ: -0.32, camR: 0.3, camStartDeg: -50 };

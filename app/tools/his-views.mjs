// The frames as cameras of the app (solved against the model): two photographs from the ground and three frames of the walk
// round the stage, the machine as it stood. Solved in blender/out/match_cameras.json (photographs) and
// local/bake/cameras_coverage.json (stage frames). Used by the probes that read the app against the footage (thatch-light.mjs, surface-light.mjs).
export const VIEWS = {
  2065: { pos: [18.521, -73.654, 2.3], ypr: [349.241, 7.081, -1.8], f_mm: 48, capYawDeg: -93.746, sailDeg: 30.114, track: "water", size: [800, 600] },
  2058: { pos: [20.234, 44.205, 2.076], ypr: [203.666, 11.495, -0.384], f_mm: 48, capYawDeg: -103.003, sailDeg: -15.129, track: "dyke", size: [800, 600] },
  2046: { pos: [-2.6066, 5.9432, 8.6513], ypr: [141.66, -7.343, -1.39], f_mm: 15.774, capYawDeg: -102, sailDeg: 30, track: "stage-ring", size: [960, 540] },
  2042: { pos: [4.0909, 5.5305, 8.6863], ypr: [272.432, -14.824, 1.058], f_mm: 15.795, capYawDeg: -102, sailDeg: 30, track: "stage-ring", size: [960, 540] },
  2051: { pos: [-7.0982, -0.0625, 8.6601], ypr: [132.486, -7.373, -4.222], f_mm: 15.7, capYawDeg: -102, sailDeg: 30, track: "stage-ring", size: [960, 540] },
};

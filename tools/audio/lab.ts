// Loaded solely by the silent browser harness. It constructs only OfflineAudioContexts.
import { createMillAudio, loadMillBuffers } from "../../app/src/audio/index.ts";
import { contacts, millParameters } from "../../app/src/audio/parameters.ts";
import { MillSimulation } from "../../app/src/sim/sim.ts";
import { createWind } from "../../app/src/sim/wind.ts";

type Point = [number, number, number];
const cameras: Record<string, Point> = {
  river: [7, 8.65, 3], bed: [1.25, 1.55, 2.30], tub: [2.9, 1.55, .1],
  drive: [1.1, 5.45, 1], cap: [.9, 16.85, .5], far: [23, 2.7, 3],
};
const cases = {
  idle: { wind: 6.2, rpm: 0, camera: "river" },
  bft4: { wind: 6.2, rpm: 5.8, camera: "bed" },
  bft5: { wind: 9, rpm: 8.5, camera: "bed" },
  brake: { wind: 6.2, rpm: 6.2, camera: "cap" },
  chisels: { wind: 9, rpm: 7, camera: "tub" },
} as const;
export type Scene = keyof typeof cases;
export type Stem = "mix" | "stone" | "sails" | "cap" | "lantern" | "lower" | "impacts" | "brake";

export async function render(scene: Scene, stem: Stem, cameraOverride?: string, duration = 20, volume?: number) {
  const scenario = cases[scene], camera = cameraOverride ?? scenario.camera;
  const hz = 44100, fps = 60, rate = 1 / fps;
  const ctx = new OfflineAudioContext(2, Math.round(duration * hz), hz);
  const wind = createWind({ speed10: scenario.wind, fromDeg: 90, seed: 37,
    turbulence: .35, meanderDeg: 2, gusts: [{ start: 4, duration: 6, deltaMps: 1.2 }] });
  const sim = new MillSimulation({ wind, initialRpm: scenario.rpm, brakeRope: scene === "idle" ? 0 : 1,
    cloth: scene === "bft4" ? ["halve", "halve", "halve", "halve"] : ["vol", "vol", "vol", "vol"],
    engaged: { n: scene === "bft5" || scene === "chisels", s: scene !== "idle" },
    chopping: scene === "chisels", grindingNm: { n: 4200, s: 4200 } });
  const buffers = await loadMillBuffers(ctx);
  const selected = { mix: [], stone: ["runner"], sails: ["sail", "creak", "rope"], cap: ["tooth"],
    lantern: ["tooth"], lower: ["tooth"], impacts: ["thump"], brake: ["rope"] }[stem];
  if (stem !== "mix") {
    for (const key of Object.keys(buffers) as (keyof typeof buffers)[]) {
      if (!(selected as string[]).includes(key)) buffers[key] = ctx.createBuffer(1, buffers[key].length, ctx.sampleRate);
    }
  }
  // For the three diagnostic gear solos only, mask other contact angles in the snapshot sent to the graph.
  // The selected mesh always receives the actual simulation trajectory, with no metronome or substitute DSP.
  function snapshot() {
    const t = sim.snapshot();
    if (stem === "cap" || stem === "lower" || stem === "lantern") {
      if (stem !== "cap") t.angles.windshaft = 0;
      if (stem !== "lower") t.angles["upright-shaft"] = 0;
      t.angles["spindle-n"] = 0;
      if (stem !== "lantern") t.angles["spindle-s"] = 0;
    }
    if (stem === "brake") t.angles.windshaft = 0; // suppress the short sail rope creak
    return t;
  }
  const [x, y, z] = cameras[camera];
  const pose = { position: { x, y, z }, quaternion: { x: 0, y: 0, z: 0, w: 1 } };
  let old = snapshot();
  const engine = createMillAudio(ctx, old, ctx.listener, { buffers });
  if (volume !== undefined) engine.setVolume(volume);
  await engine.ready;
  const events: Record<string, number[]> = {};
  const trace = [];
  try {
    for (let i = 0; i < duration * fps; i++) {
      const at = i / fps;
      if (scene === "brake" && i === 2 * fps) sim.setControls({ brakeRope: 0 });
      sim.advance(rate);
      const t = snapshot();
      engine.update(rate, t, pose, at);
      const p = millParameters(old, t);
      for (const hit of contacts(old, t)) (events[hit.machine] ??= []).push(at + hit.fraction * rate);
      if (i % 6 === 0) trace.push({ t: at, rpm: t.rpm, wind: t.hubWind.speed, brakeW: p.brakeW });
      old = t;
    }
    const pcm = await ctx.startRendering();
    const left = pcm.getChannelData(0), right = pcm.getChannelData(1);
    let peak = 0;
    const bytes = new Uint8Array(pcm.length * 4), view = new DataView(bytes.buffer);
    for (let i = 0; i < pcm.length; i++) {
      for (const [j, sample] of [left[i], right[i]].entries()) {
        if (!Number.isFinite(sample)) throw new Error("non-finite output");
        peak = Math.max(peak, Math.abs(sample));
        view.setInt16(i * 4 + j * 2, Math.round(Math.min(1, Math.max(-1, sample)) * 32767), true);
      }
    }
    if (!(peak > .0001 && peak < .9999)) throw new Error(`${scene}/${stem} peak ${peak}`);
    let binary = "";
    for (let i = 0; i < bytes.length; i += 16384) binary += String.fromCharCode(...bytes.subarray(i, i + 16384));
    return { hz, pcm: btoa(binary), trace, events, peak, camera, stem, scene, duration, volume: volume ?? null };
  } finally { engine.dispose(); }
}

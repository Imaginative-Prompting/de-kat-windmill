// Call from the app's sound control. The simulation and the tour own the two clocks and poses.
import model from "../../../blender/dimensions.json" with { type: "json" };
import spec from "../../../spec/drive.json" with { type: "json" };
import { contacts, millParameters } from "./parameters.ts";
import type { Telemetry } from "./parameters.ts";

const samples = ["wind", "runner", "sail", "creak", "rope", "tooth", "thump"] as const;
type Sample = (typeof samples)[number];
export const DEFAULT_MILL_VOLUME = .39;
export type MillBuffers = Record<Sample, AudioBuffer>;
export interface CameraPose {
  position: { x: number; y: number; z: number };
  quaternion: { x: number; y: number; z: number; w: number };
}

export async function loadMillBuffers(ctx: BaseAudioContext, base = "./audio/", signal?: AbortSignal): Promise<MillBuffers> {
  const entries = await Promise.all(samples.map(async id => {
    const response = await fetch(new URL(id + ".wav", new URL(base, document.baseURI)), { signal });
    if (!response.ok) throw new Error(`Mill audio: ${id}.wav returned HTTP ${response.status}`);
    return [id, await ctx.decodeAudioData(await response.arrayBuffer())] as const;
  }));
  return Object.fromEntries(entries) as MillBuffers;
}

/** Register before the first tap if the context was created in advance. A touch click / key synchronously calls
 * resume within the user gesture. Keep the handler armed for interruptions (e.g. a phone call) until disposal. */
export function resumeMillAudioOnGesture(ctx: AudioContext, target: EventTarget = document) {
  const resume = () => {
    if (ctx.state !== "running" && ctx.state !== "closed") void ctx.resume().catch(() => {});
  };
  const events = ["click", "touchend", "keydown"];
  events.forEach(event => target.addEventListener(event, resume, { passive: true }));
  return () => events.forEach(event => target.removeEventListener(event, resume));
}

type Point = [number, number, number];
const d = model.dims;
const rad = Math.PI / 180;
const pitchR = (teeth: number, pitch: number) => teeth * pitch / (2 * Math.PI);
const wheels = spec.wheels;
const lanternR = pitchR(wheels.lantern.teeth, d["gears.pitch_stone"].value);
const bedR = lanternR + pitchR(wheels["stone-wheel-n"].teeth, d["gears.pitch_stone"].value);
const camR = pitchR(wheels["lower-wallower"].teeth, d["gears.pitch_kap"].value);
const camHeight = d["floors.z"].value["floor-1"] + d["camshaft.axis_above_floor"].value
  + pitchR(wheels["cam-wheel"].teeth, d["gears.pitch_kap"].value);
const bedZ = d["beds.top_z"].value;
const lanternZ = d["lantern.z"].value;
const hubX = d["windshaft.hub_x"].value, tilt = d["windshaft.tilt_deg"].value * rad;
const hubY = d["windshaft.z_at_axis"].value + hubX * Math.tan(tilt);
const passR = d["sails.span"].value * .46;
const capY = d["windshaft.z_at_axis"].value - pitchR(wheels["brake-wheel"].teeth, d["gears.pitch_cap"].value);
const fromBearing = (deg: number, r: number, y: number): Point => [r * Math.sin(deg * rad), y, -r * Math.cos(deg * rad)];
const sideBearing = d["spindles.bearing_deg"].value;
const camBearing = d["camshaft.bearing_deg"].value;
const chiselRadii = d["kapperij.chisel_radial"].value;
const tub = fromBearing(camBearing, (chiselRadii[0] + chiselRadii.at(-1)!) / 2, d["kapperij.tub"].value[2]);
const tubOffset = fromBearing(camBearing + 90, d["kapperij.stamper_offset"].value, 0);
tub[0] += tubOffset[0]; tub[2] += tubOffset[2];

function position(node: PannerNode | AudioListener, p: Point, at: number) {
  if (node.positionX) {
    node.positionX.setValueAtTime(p[0], at);
    node.positionY.setValueAtTime(p[1], at);
    node.positionZ.setValueAtTime(p[2], at);
  } else node.setPosition(...p);
}

function orient(listener: AudioListener, pose: CameraPose, at: number) {
  const p = pose.position, { x, y, z, w } = pose.quaternion;
  position(listener, [p.x, p.y, p.z], at);
  // A glTF camera looks down -Z with +Y up. Rotate these basis vectors by its world quaternion.
  const forward: Point = [-2 * (x*z + w*y), 2 * (w*x - y*z), 2 * (x*x + y*y) - 1];
  const up: Point = [2 * (x*y - w*z), 1 - 2 * (x*x + z*z), 2 * (y*z + w*x)];
  if (listener.forwardX) {
    const params = [listener.forwardX, listener.forwardY, listener.forwardZ, listener.upX, listener.upY, listener.upZ];
    [...forward, ...up].forEach((value, i) => params[i].setValueAtTime(value, at));
  } else listener.setOrientation(...forward, ...up);
}

export function createMillAudio(ctx: BaseAudioContext, initial: Telemetry, listener = ctx.listener,
  options: { base?: string; buffers?: MillBuffers } = {}) {
  const master = ctx.createGain();
  // Linked, look-ahead dynamics catch the stroke before the ceiling. The final oversampled soft
  // limiter stays linear below its knee and asymptotically approaches -4.8 dBFS at either rail.
  const compression = ctx.createDynamicsCompressor();
  compression.threshold.value = -21.5;
  compression.knee.value = 5.5;
  compression.ratio.value = 9;
  compression.attack.value = .001;
  compression.release.value = .15;
  const limiter = ctx.createWaveShaper(), ceiling = .575, knee = .32;
  const curve = new Float32Array(8193);
  for (let i = 0; i < curve.length; i++) {
    const x = 2 * i / (curve.length - 1) - 1, a = Math.abs(x);
    curve[i] = a <= knee ? x : Math.sign(x) * (knee + (ceiling-knee) * Math.tanh((a-knee)/(ceiling-knee)));
  }
  limiter.curve = curve;
  limiter.oversample = "4x";
  const trim = ctx.createGain();
  trim.gain.value = 0;
  let volume = DEFAULT_MILL_VOLUME, muted = false, started = false;
  master.connect(compression); compression.connect(trim); trim.connect(limiter); limiter.connect(ctx.destination);
  const owned: AudioNode[] = [master, compression, trim, limiter];
  const voices = new Set<AudioBufferSourceNode>();
  const controller = new AbortController();
  let disposed = false, previous = initial;
  let buffers: MillBuffers | undefined;
  let lastYaw = NaN;

  function emitter(point: Point, refDistance = 1.25) {
    const node = ctx.createPanner();
    node.panningModel = "HRTF";
    node.distanceModel = "inverse";
    node.refDistance = refDistance;
    node.maxDistance = 180;
    node.rolloffFactor = .85;
    position(node, point, ctx.currentTime);
    node.connect(master);
    owned.push(node);
    return node;
  }
  function filter(input: AudioNode, type: BiquadFilterType, hz: number, gain = 0, q = .7) {
    const f = ctx.createBiquadFilter();
    f.type = type; f.frequency.value = hz; f.Q.value = q; f.gain.value = gain;
    f.connect(input); owned.push(f);
    return f;
  }
  const wind = filter(master, "lowpass", 2000);
  const cap = emitter([0, capY, 0]), sail = emitter([hubX, hubY - passR, 0], 1.65);
  const capGear = filter(cap, "peaking", 290, 5, 2.2);
  const gear = (side: "n" | "s") => filter(emitter(fromBearing(sideBearing[side], lanternR, lanternZ)),
    "peaking", side === "n" ? 430 : 390, 4, 2);
  const gearN = gear("n"), gearS = gear("s");
  const cam = filter(emitter(fromBearing(camBearing, camR, camHeight)), "peaking", 245, 5, 2.1);
  const chisel = filter(emitter(tub), "peaking", 82, 5, 1.3);
  const bedN = emitter(fromBearing(sideBearing.n, bedR, bedZ + .16));
  const bedS = emitter(fromBearing(sideBearing.s, bedR, bedZ + .16));
  const brake = filter(cap, "peaking", 178, 4, 2);

  function voice(sample: Sample, target: AudioNode, at: number, rate: number, gain: number,
    loop = false, offset = 0, length?: number) {
    const source = ctx.createBufferSource(), volume = ctx.createGain();
    source.buffer = buffers![sample]; source.loop = loop;
    source.playbackRate.value = rate;
    volume.gain.value = gain;
    source.connect(volume); volume.connect(target);
    voices.add(source);
    source.onended = () => { source.disconnect(); volume.disconnect(); voices.delete(source); };
    source.start(at, offset);
    if (length !== undefined) {
      volume.gain.setValueAtTime(gain, at + length * .55);
      volume.gain.linearRampToValueAtTime(0, at + length);
      source.stop(at + length);
    }
    return { source, volume };
  }
  function startLoops() {
    const at = ctx.currentTime;
    return {
      wind: voice("wind", wind, at, 1, 0, true),
      n: voice("runner", bedN, at, 1, 0, true),
      s: voice("runner", bedS, at, 1, 0, true, 1.31),
      brake: voice("rope", brake, at, 1, 0, true, .62),
    };
  }
  let loops: ReturnType<typeof startLoops> | undefined;
  const ready = (options.buffers ? Promise.resolve(options.buffers) : loadMillBuffers(ctx, options.base, controller.signal))
    .then(bank => { if (!disposed) { buffers = bank; loops = startLoops(); } })
    .catch(error => { if (!disposed) { dispose(); throw error; } });

  /** at is the audio-clock start of this display frame; the offline lab supplies it explicitly. */
  function update(dt: number, t: Telemetry, camera: CameraPose, at = ctx.currentTime) {
    const old = previous;
    previous = t;
    if (!loops || disposed) return;
    if (!started) {
      trim.gain.setTargetAtTime(muted ? 0 : volume, at, .13);
      started = true;
    }
    orient(listener, camera, at);
    const yaw = t.angles.cap;
    if (yaw !== lastYaw) {
      const passX = hubX + passR * Math.sin(tilt);
      position(sail, [Math.cos(yaw) * passX, hubY - passR * Math.cos(tilt), -Math.sin(yaw) * passX], at);
      const r = pitchR(wheels.wallower.teeth, d["gears.pitch_cap"].value);
      position(cap, [Math.cos(yaw) * r, capY, -Math.sin(yaw) * r], at);
      lastYaw = yaw;
    }
    const p = millParameters(old, t);
    const camPos = camera.position;
    // The structure shelters the lower floors. Keep a diffuse wind bed so it extends across the river view.
    // Its wall: the ground floor's octagon, and from floor-1 up the boards of the leaning shell at the eye's height.
    const face = d["octagon.board_face"].value;
    const wallR = camPos.y < d["floors.z"].value["floor-1"] ? d["octagon.base_flat_r"].value
      : face.flat_r - face.in_per_m * (camPos.y - face.z);
    const inside = Math.max(0, Math.min(1, (wallR - Math.hypot(camPos.x, camPos.z)) / 1.6))
      * Math.max(0, Math.min(1, (d["octagon.stage_z"].value + .6 - camPos.y) / 1.8));
    const smooth = (param: AudioParam, value: number) => param.setTargetAtTime(value, at, .045);
    smooth(wind.frequency, p.windCutoff * (1 - .63 * inside));
    smooth(loops.wind.volume.gain, p.windGain * 4.55 * (1 - .94 * inside));
    for (const side of ["n", "s"] as const) {
      smooth(loops[side].volume.gain, p[side].gain);
      smooth(loops[side].source.playbackRate, p[side].rate);
    }
    smooth(loops.brake.volume.gain, p.brakeGain * .61);
    smooth(loops.brake.source.playbackRate, p.brakeRate);
    const span = Math.max(0, Math.min(.30, dt));
    for (const event of contacts(old, t)) {
      const when = at + span * event.fraction;
      const variation = Math.sin(17.1 * event.index) * .05;
      switch (event.machine) {
        case "sail":
          voice("sail", sail, when, p.sailRate, p.sailGain);
          voice("creak", sail, when + .10, .82 + variation, .19 * p.sailGain);
          voice("rope", sail, when + .14, .96 + variation, .15 * p.sailGain, false, .53, .20);
          break;
        case "chisel": voice("thump", chisel, when, .70 + variation, .30); break;
        case "cap": voice("tooth", capGear, when, .90 + variation, p.capGain); break;
        case "cam": voice("tooth", cam, when, .80 + variation, p.camGain); break;
        case "gearN": voice("tooth", gearN, when, 1.10 + variation, .12 + .56 * p.n.gain); break;
        case "gearS": voice("tooth", gearS, when, 1.05 + variation, .12 + .56 * p.s.gain); break;
      }
    }
  }
  function dispose() {
    if (disposed) return;
    disposed = true;
    controller.abort();
    for (const source of voices) { source.stop(); source.disconnect(); }
    voices.clear();
    owned.forEach(n => n.disconnect());
  }
  function applyVolume() {
    if (started && !disposed) trim.gain.setTargetAtTime(muted ? 0 : volume, ctx.currentTime, .07);
  }
  return { ready, update, dispose,
    setVolume(value: number) { if (Number.isFinite(value)) volume = Math.max(0, Math.min(1, value)); applyVolume(); },
    setMuted(mute: boolean) { muted = mute; applyVolume(); } };
}
